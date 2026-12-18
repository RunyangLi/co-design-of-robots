"""Random scaling of a body's continuous attributes, applied to its MuJoCo XML.

Used when training the critic surrogate (cfg.CRITIC.ATTRIBUTE_JITTER): every reset
loads a slightly different variant of the body, so the critic cannot recognise a
training body by the exact values of its attributes. Scaled: limb length, limb and
torso density, joint range, motor gear. Topology, limb directions and radii stay
as they are, and mirrored limbs get the same factors. The geometry follows
derl.envs.morphology.SymmetricUnimal._construct_limb.
"""
import numpy as np

from metamorph.utils import xml as xu

HEAD = "torso/0"


def _numbers(text):
    return np.array([float(item) for item in text.split()])


def _text(values):
    return " ".join("{:.5f}".format(value + 0.0) for value in values)


def _lowest(head):
    """Lowest btm_pos site relative to the torso, in the pose written in the XML."""
    lowest = [0.0]

    def walk(body, origin):
        for site in body.findall("site"):
            if site.get("class") == "btm_pos_site":
                lowest[0] = min(lowest[0], origin[2] + _numbers(site.get("pos"))[2])
        for child in body.findall("body"):
            walk(child, origin + _numbers(child.get("pos")))

    walk(head, np.zeros(3))
    return lowest[0]


def scale_attributes(xml_str, factor):
    """Return xml_str with each attribute multiplied by factor(kind, key).

    kind is "length", "density", "range" or "gear". key identifies a limb (or a
    joint of a limb) up to mirroring, so both limbs of a mirrored pair are asked
    for the same key.
    """
    root, _ = xu.etree_from_xml(xml_str, ispath=False)
    head = root.find(".//body[@name='{}']".format(HEAD))
    lowest_before = _lowest(head)
    joint_keys = {}

    def scale_limb(body, parent_key, attached_to):
        geom = body.find("geom")
        fromto = _numbers(geom.get("fromto"))
        end, radius = fromto[3:], float(geom.get("size"))
        # Mirrored limbs differ only in the sign of y.
        key = (parent_key, attached_to, round(end[0], 3), round(abs(end[1]), 3), round(end[2], 3))
        reach = np.linalg.norm(end)  # radius + limb height
        growth = (factor("length", key) - 1.0) * (reach - radius) * end / reach  # movement of the far end

        sites = {site.get("name").rsplit("/", 1)[0]: site for site in body.findall("site")}
        mid, btm = _numbers(sites["limb/mid"].get("pos")), _numbers(sites["limb/btm"].get("pos"))
        for child in body.findall("body"):
            position = _numbers(child.get("pos"))
            # A child sits one parent radius away from the site it grew from.
            at_mid = np.linalg.norm(position - mid) < np.linalg.norm(position - btm)
            child.set("pos", _text(position + (growth / 2 if at_mid else growth)))
            scale_limb(child, key, "mid" if at_mid else "btm")
        for name, shift in (("limb/mid", growth / 2), ("limb/btm", growth), ("limb/btm_pos", growth)):
            sites[name].set("pos", _text(_numbers(sites[name].get("pos")) + shift))
        fromto[3:] = end + growth
        geom.set("fromto", _text(fromto))
        sites["limb/touch"].set("fromto", _text(fromto))
        geom.set("density", _text([float(geom.get("density")) * factor("density", key)]))
        for joint in body.findall("joint"):
            joint_key = (key, joint.get("name").split("/")[0])  # limbx or limby
            joint_keys[joint.get("name")] = joint_key
            joint.set("range", _text(_numbers(joint.get("range")) * factor("range", joint_key)))

    head_geom = head.find("geom")
    head_geom.set("density", _text([float(head_geom.get("density")) * factor("density", "torso")]))
    for limb in head.findall("body"):
        scale_limb(limb, "torso", "torso")
    for motor in root.iter("motor"):
        if motor.get("joint") in joint_keys:
            motor.set("gear", _text([float(motor.get("gear")) * factor("gear", joint_keys[motor.get("joint")])]))

    # Keep the lowest point of the body where it was above the floor.
    position = _numbers(head.get("pos"))
    position[2] += lowest_before - _lowest(head)
    head.set("pos", _text(position))
    return xu.etree_to_str(root)


def jitter_xml(xml_str, scale, rng):
    """scale_attributes with independent factors drawn uniformly from [1 - scale, 1 + scale]."""
    if scale <= 0:
        return xml_str
    drawn = {}

    def factor(kind, key):
        if (kind, key) not in drawn:
            drawn[(kind, key)] = rng.uniform(1.0 - scale, 1.0 + scale)
        return drawn[(kind, key)]

    return scale_attributes(xml_str, factor)


def main(argv):
    """Check that every body of a walker directory still loads after scaling: WALKER_DIR SCALE."""
    import glob
    import os

    import mujoco_py

    from metamorph.envs.modules.agent import create_agent_xml

    walker_dir, scale = argv[0], float(argv[1])
    rng = np.random.RandomState(0)
    paths = sorted(glob.glob(os.path.join(walker_dir, "xml", "*.xml")))
    for path in paths:
        xml = create_agent_xml(path)
        before = mujoco_py.load_model_from_xml(xml)
        after = mujoco_py.load_model_from_xml(jitter_xml(xml, scale, rng))
        if before.nbody != after.nbody or before.nu != after.nu or not np.isfinite(after.body_mass).all():
            raise SystemExit("scaling changed the structure of " + path)
    print("{} bodies load with attributes scaled by up to {:.0%}".format(len(paths), scale))


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
