"""From LOKI's VAE latent back to a UNIMAL body that DERL and MetaMorph can load.

A body's token sequence (tools/pkl_2_vec_new.py) lists the torso and then each limb in
depth-first order; per token: limb height, x/y gear, density (normalised), orientation
theta and phi classes, x/y joint-range classes, x/y joint bits, torso mode, attach site
(bottom or middle of the parent limb), end-of-sequence bit and depth. Limb radius (0.05)
and torso radius (0.10) are fixed in this design space, so the sequence holds everything
needed to rebuild the body:

    latent (11 x 32) --VAE decoder--> tokens --tokens_to_spec--> spec --build_body--> xml + pkl

The parent of a limb is the closest earlier limb one level shallower. Mirror pairs are not
stored in the sequence; they are recovered here (twins have the same parameters; on the torso
their theta is mirrored, 2*pi - theta, on a mirrored parent it is the same). The body is then
built with DERL's own limb construction and checked as DERL checks a grown limb: bilateral
symmetry of the centre of mass and no contacts other than parent-child (and twins sharing a
torso site). A body that fails raises BodyError with the reason.
"""
import math
import os
import pickle
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

HEIGHT = (0.2, 0.4)       # tools/config.py LIMB_HEIGHT_MIN/MAX
GEAR = (150.0, 300.0)     # JOINT_GEAR_MIN/MAX
DENSITY = (500.0, 1000.0) # LIMB_DENSITY and HEAD_DENSITY ranges
THETAS = [math.radians(45 * i) for i in range(8)]
PHIS = [math.radians(90 + 45 * i) for i in range(3)]
TWO_PI = 2 * math.pi


class BodyError(Exception):
    """The tokens do not describe a valid symmetric UNIMAL body."""


def _denorm(value, bounds):
    low, high = bounds
    return float(np.clip(value, 0.0, 1.0)) * (high - low) + low


# ----------------------------------------------------------------------------- tokens

def tokens_from_vec(vec):
    """Token dicts from a pkl_to_vec vector (11 x 14, absent fields -1 or 0)."""
    vec = np.asarray(vec, dtype=np.float64)
    tokens = []
    for row in vec:
        tokens.append({
            "height": row[0], "gear_x": row[1], "gear_y": row[2], "density": row[3],
            "theta": int(round(row[4])), "phi": int(round(row[5])),
            "range_x": int(round(row[6])), "range_y": int(round(row[7])),
            "bit_x": int(round(row[8])) == 1, "bit_y": int(round(row[9])) == 1,
            "torso_vertical": int(round(row[10])) == 1, "attach_mid": int(round(row[11])) == 1,
            "eos": int(round(row[12])) == 1, "depth": int(round(row[13]))})
        if tokens[-1]["eos"]:
            break
    return tokens


def tokens_from_decoder(cont, cat, depth):
    """Token dicts from one body's decoder outputs: cont (11, 4) after the sigmoid,
    cat (11, 42) logits (theta 8, phi 3, x range 13, y range 13, then 5 binary logits),
    depth (11, 11) logits."""
    cont, cat, depth = (np.asarray(a, dtype=np.float64) for a in (cont, cat, depth))
    edges = np.cumsum([0, 8, 3, 13, 13])
    tokens = []
    for t in range(cont.shape[0]):
        classes = [int(np.argmax(cat[t, edges[i]:edges[i + 1]])) for i in range(4)]
        bits = cat[t, edges[-1]:edges[-1] + 5] > 0
        tokens.append({
            "height": cont[t, 0], "gear_x": cont[t, 1], "gear_y": cont[t, 2], "density": cont[t, 3],
            "theta": classes[0], "phi": classes[1], "range_x": classes[2], "range_y": classes[3],
            "bit_x": bool(bits[0]), "bit_y": bool(bits[1]), "torso_vertical": bool(bits[2]),
            "attach_mid": bool(bits[3]), "eos": bool(bits[4]), "depth": int(np.argmax(depth[t]))})
        if tokens[-1]["eos"]:
            break
    return tokens


# ----------------------------------------------------------------------------- spec

def tokens_to_spec(tokens, joint_angles):
    """Parse token dicts into a body spec. joint_angles: DERL cfg.BODY.JOINT_ANGLE_LIST."""
    if len(tokens) < 3:
        raise BodyError("fewer than 2 limbs")
    torso = tokens[0]
    spec = {"torso_mode": "vertical" if torso["torso_vertical"] else "horizontal_y",
            "torso_density": int(round(_denorm(torso["density"], DENSITY))), "limbs": []}
    stack = []  # stack[d - 1] = index of the latest limb at depth d
    for position, token in enumerate(tokens[1:]):
        depth = token["depth"]
        if depth < 1 or depth > len(stack) + 1:
            raise BodyError("limb {} has depth {} after depth {}".format(position, depth, len(stack)))
        del stack[depth - 1:]
        parent = stack[-1] if stack else None
        stack.append(position)
        axes = ("x" if token["bit_x"] else "") + ("y" if token["bit_y"] else "")
        if not axes:
            raise BodyError("limb {} has no joint".format(position))
        ranges, gears = [], []
        for axis in axes:
            index = token["range_" + axis]
            if not 0 <= index < len(joint_angles):
                raise BodyError("limb {} joint range class {}".format(position, index))
            ranges.append(list(joint_angles[index]))
            gears.append(int(round(_denorm(token["gear_" + axis], GEAR))))
        if not (0 <= token["theta"] < len(THETAS) and 0 <= token["phi"] < len(PHIS)):
            raise BodyError("limb {} orientation class".format(position))
        spec["limbs"].append({
            "parent": parent, "depth": depth,
            "site": "torso" if parent is None else ("mid" if token["attach_mid"] else "btm"),
            "height": round(_denorm(token["height"], HEIGHT), 2),
            "theta": token["theta"], "phi": token["phi"],
            "joint_axis": axes, "joint_range": ranges, "gear": gears,
            "density": int(round(_denorm(token["density"], DENSITY)))})
    return spec


def _same_params(a, b, tolerance):
    return (a["joint_axis"] == b["joint_axis"] and a["joint_range"] == b["joint_range"]
            and a["phi"] == b["phi"] and a["site"] == b["site"]
            and abs(a["height"] - b["height"]) <= tolerance["height"]
            and all(abs(g - h) <= tolerance["gear"] for g, h in zip(a["gear"], b["gear"]))
            and abs(a["density"] - b["density"]) <= tolerance["density"])


def pair_limbs(spec, repair=False):
    """Find mirror twins. Returns twin[i] = j or None. With repair, near-twins (parameters
    within a small tolerance) are accepted and the later twin copies the earlier one's
    parameters; without it, twins must match exactly after rounding."""
    limbs = spec["limbs"]
    tolerance = ({"height": 0.02, "gear": 10, "density": 50} if repair
                 else {"height": 1e-9, "gear": 0, "density": 0})
    twin = [None] * len(limbs)
    for i, a in enumerate(limbs):
        if twin[i] is not None:
            continue
        for j in range(i + 1, len(limbs)):
            b = limbs[j]
            if twin[j] is not None or a["depth"] != b["depth"]:
                continue
            if a["parent"] == b["parent"]:
                # grown together on one site (the torso or an unpaired limb): theta mirrored,
                # not on the symmetry plane, not straight down (DERL's _get_new_limbs)
                mirrored = (len(THETAS) - a["theta"]) % len(THETAS)
                ok = (a["site"] == b["site"] and b["theta"] == mirrored
                      and a["theta"] not in (0, 4) and a["phi"] != len(PHIS) - 1
                      and (a["parent"] is None or twin[a["parent"]] is None))
            elif a["parent"] is not None and b["parent"] is not None:
                # grown on a mirrored pair of parents: same orientation
                ok = twin[a["parent"]] == b["parent"] and a["theta"] == b["theta"]
            else:
                ok = False
            if ok and _same_params(a, b, tolerance):
                twin[i], twin[j] = j, i
                if repair:
                    for key in ("height", "gear", "density"):
                        b[key] = a[key] if not isinstance(a[key], list) else list(a[key])
                break
    return twin


# ----------------------------------------------------------------------------- build

class Builder(object):
    """Builds bodies with DERL. Import after sys.path holds ROOT/derl (and before or after
    metamorph, as the caller's environment needs)."""

    def __init__(self):
        from derl.config import cfg as derl_cfg
        from derl.envs.morphology import SymmetricUnimal, HEAD
        from derl.utils import xml as xu
        from derl.utils import mjpy as mu
        template = Path(derl_cfg.UNIMAL_TEMPLATE)
        if not template.is_file():
            candidate = ROOT / "derl" / "derl" / "envs" / "assets" / "unimal.xml"
            if not candidate.is_file():
                raise SystemExit("DERL's unimal.xml template not found")
            derl_cfg.UNIMAL_TEMPLATE = str(candidate)
        self.cfg, self.xu, self.mu, self.HEAD = derl_cfg, xu, mu, HEAD
        self.SymmetricUnimal = SymmetricUnimal
        self.joint_angles = [list(a) for a in derl_cfg.BODY.JOINT_ANGLE_LIST]
        self.scratch = Path(tempfile.mkdtemp(prefix="latent_bodies_"))

    def _new_unimal(self, name, spec):
        """A SymmetricUnimal with just its head, with the spec's body parameters."""
        unimal = self.SymmetricUnimal.__new__(self.SymmetricUnimal)
        unimal.id = name
        unimal.init_state = None
        unimal.root, unimal.tree = self.xu.etree_from_xml(self.cfg.UNIMAL_TEMPLATE)
        unimal.worldbody = unimal.root.findall("./worldbody")[0]
        unimal.actuator = unimal.root.findall("./actuator")[0]
        unimal.contact = unimal.root.findall("./contact")[0]
        unimal.contact_pairs = set()
        unimal.num_limbs, unimal.limb_idx, unimal.num_torso = 0, 0, 1
        unimal.limb_list, unimal.torso_list, unimal.growth_torso = [], [0], [0]
        densities = [limb["density"] for limb in spec["limbs"]]
        unimal.body_params = {"torso_mode": spec["torso_mode"], "torso_density": spec["torso_density"],
                              "limb_density": int(round(float(np.mean(densities)))),
                              "num_torso": self.cfg.TORSO.NUM_TORSO_RANGE[0]}
        unimal.limb_metadata = defaultdict(dict)
        unimal.unimal = unimal._construct_head()
        unimal.parent_id = ""
        unimal.mutation_ops = self.cfg.EVO.MUTATION_OPS
        unimal.worldbody.append(unimal.unimal)
        unimal.mirror_sites = {}
        unimal.curr_mutation = ""
        return unimal

    def build(self, spec, name, repair=False):
        """Returns {"name", "xml", "pkl", "n_limbs"}; raises BodyError."""
        xu = self.xu
        limbs = spec["limbs"]
        if len(limbs) > self.cfg.LIMB.MAX_LIMBS:
            raise BodyError("{} limbs".format(len(limbs)))
        twin = pair_limbs(spec, repair=repair)
        for i, limb in enumerate(limbs):
            if twin[i] is None and limb["parent"] is not None and twin[limb["parent"]] is not None:
                raise BodyError("limb {} on a mirrored parent has no twin".format(i))
        unimal = self._new_unimal(name, spec)
        allowed = set()
        for i, limb in enumerate(limbs):
            if limb["parent"] is None:
                site_name, parent_body = "torso/0", "torso/0"
            else:
                site_name = "limb/{}/{}".format(limb["site"], limb["parent"])
                parent_body = "limb/{}".format(limb["parent"])
                if limb["site"] == "mid":
                    parent_limb = limbs[limb["parent"]]
                    if (parent_limb["theta"], parent_limb["phi"]) == (limb["theta"], limb["phi"]):
                        raise BodyError("limb {} continues its parent from the middle".format(i))
            site = xu.find_elem(unimal.unimal, "site", "name", site_name)[0]
            params = {"limb_radius": self.cfg.LIMB.RADIUS_RANGE[0], "limb_height": limb["height"],
                      "joint_axis": limb["joint_axis"], "joint_range": limb["joint_range"],
                      "gear": limb["gear"], "limb_density": limb["density"]}
            site_type = "mirror_growth_site" if twin[i] is not None else "growth_site"
            orient = (limb["height"], THETAS[limb["theta"]], PHIS[limb["phi"]])
            body, orient = unimal._construct_limb(i, site, site_type, params, orient=orient)
            parent = unimal._attach(site, body)
            unimal._add_actuator("limb", i, params)
            meta = unimal.limb_metadata[i]
            meta["depth"] = limb["depth"]
            meta["limb_radius"], meta["limb_height"] = params["limb_radius"], limb["height"]
            meta["joint_range"] = {a: tuple(r) for a, r in zip(limb["joint_axis"], limb["joint_range"])}
            meta["limb_density"] = limb["density"]
            meta["joint_axis"] = limb["joint_axis"]
            meta["orient"] = orient
            meta["parent_name"] = parent.get("name")
            meta["site"] = site_name
            meta["gear"] = {a: g for a, g in zip(limb["joint_axis"], limb["gear"])}
            allowed.add(tuple(sorted((parent_body, "limb/{}".format(i)))))
            j = twin[i]
            if j is not None and j < i:
                if limb["parent"] == limbs[j]["parent"]:  # twins grown together on one site
                    allowed.add(tuple(sorted(("limb/{}".format(j), "limb/{}".format(i)))))
                for kind in ("mid", "btm"):
                    a, b = "limb/{}/{}".format(kind, j), "limb/{}/{}".format(kind, i)
                    unimal.mirror_sites[a], unimal.mirror_sites[b] = b, a
        unimal.limb_list = []
        for i in range(len(limbs)):
            if twin[i] is None:
                unimal.limb_list.append([i])
            elif twin[i] > i:
                unimal.limb_list.append([i, twin[i]])
        unimal.num_limbs = unimal.limb_idx = len(limbs)

        # DERL's checks for a grown limb, on the whole body at once
        sim = self.mu.mjsim_from_etree(unimal.root)
        sim.step()
        head = sim.model.body_name2id(self.HEAD)
        normal_axis = tuple(self.cfg.BODY.SYMMETRY_PLANE).index(0)
        if abs(sim.data.subtree_com[head, normal_axis]) > 1e-6:
            raise BodyError("not symmetric")
        for contact in sim.data.contact[:sim.data.ncon]:
            pair = tuple(sorted((sim.model.geom_id2name(contact.geom1), sim.model.geom_id2name(contact.geom2))))
            if pair not in allowed:
                raise BodyError("self-intersection {}".format(pair))
        unimal.contact_pairs = set(allowed)
        unimal.set_head_pos()
        xml_dir, pkl_dir = self.scratch / "xml", self.scratch / "pkl"
        xml_dir.mkdir(exist_ok=True), pkl_dir.mkdir(exist_ok=True)
        unimal.save_random(str(xml_dir), str(pkl_dir))
        xml_path, pkl_path = xml_dir / (name + ".xml"), pkl_dir / (name + ".pkl")
        body = {"name": name, "xml": xml_path.read_bytes(), "pkl": pkl_path.read_bytes(), "n_limbs": len(limbs)}
        xml_path.unlink(), pkl_path.unlink()
        return body


# ----------------------------------------------------------------------------- VAE

class LatentCodec(object):
    """Encode bodies to the VAE posterior mean and decode latents to token dicts."""

    def __init__(self, checkpoint, device="cpu"):
        import torch
        from tools.util import (D_TOKEN, N_TOKENS, CONTINUOUS_TOKEN, CATEGORY_TOKEN, BINARY_TOKEN,
                                THETA_CLASS, PHI_CLASS, JOINTX_CLASS, JOINTY_CLASS)
        from tools.pkl_2_vec_new import pkl_to_vec
        from vae.model import Model_VAE
        self.torch, self.pkl_to_vec = torch, pkl_to_vec
        self.split = [CONTINUOUS_TOKEN, CATEGORY_TOKEN, BINARY_TOKEN, 1]
        self.classes = [THETA_CLASS, PHI_CLASS, JOINTX_CLASS, JOINTY_CLASS]
        self.n_tokens = N_TOKENS
        self.device = torch.device(device)
        model = Model_VAE(4, N_TOKENS, D_TOKEN, 32, 32, n_head=4, factor=8)  # as cluster_epoch191.py
        model.load_state_dict(torch.load(str(checkpoint), map_location="cpu", weights_only=True))
        self.model = model.to(self.device).eval()
        self.dim = N_TOKENS * 32

    def vector(self, pkl_bytes):
        """(vec with -1 for absent fields, masked vec) or None outside 3 to 11 tokens."""
        try:
            vec, mask = self.pkl_to_vec(pickle.loads(pkl_bytes))
        except (ValueError, KeyError, IndexError):
            return None
        return vec.float(), vec.float().masked_fill(mask == 0, 0)

    def encode(self, masked_vectors):
        torch = self.torch
        from torch.nn.functional import one_hot
        if not masked_vectors:
            return np.zeros((0, self.dim), dtype=np.float32)
        x = torch.stack(masked_vectors).to(self.device)
        x_con, x_cat, x_binary, x_depth = x.split(self.split, dim=-1)
        categorical = torch.cat([one_hot(x_cat[:, :, i].long(), num_classes=self.classes[i])
                                 for i in range(len(self.classes))], dim=-1)
        x_num = torch.cat([x_con, categorical.float(), x_binary], dim=-1)
        with torch.no_grad():
            _, _, _, mu_z, _ = self.model(x_num, x_depth)
        return mu_z.reshape(len(masked_vectors), -1).cpu().numpy().astype(np.float32)

    def decode(self, codes):
        """Token dict lists for an (n, 352) array of latents."""
        torch = self.torch
        z = torch.as_tensor(np.asarray(codes, dtype=np.float32)).reshape(-1, self.n_tokens, 32).to(self.device)
        with torch.no_grad():
            h = self.model.VAE.decoder(z)
            cont, cat, depth = self.model.Reconstructor(h)
        cont, cat, depth = (a.cpu().numpy() for a in (cont, cat, depth))
        return [tokens_from_decoder(cont[i], cat[i], depth[i]) for i in range(len(cont))]


def compare_bodies(vec_a, vec_b):
    """True when two pkl_to_vec vectors describe the same body (same tokens, same rounded values)."""
    a, b = tokens_from_vec(vec_a), tokens_from_vec(vec_b)
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        for key in ("theta", "phi", "bit_x", "bit_y", "eos", "depth"):
            if x[key] != y[key]:
                return False
        if x["depth"] > 0:
            for axis in ("x", "y"):
                if x["bit_" + axis] and (x["range_" + axis] != y["range_" + axis]
                                         or round(_denorm(x["gear_" + axis], GEAR)) != round(_denorm(y["gear_" + axis], GEAR))):
                    return False
            if round(_denorm(x["height"], HEIGHT), 2) != round(_denorm(y["height"], HEIGHT), 2):
                return False
            if x["depth"] > 1 and x["attach_mid"] != y["attach_mid"]:
                return False
        elif x["torso_vertical"] != y["torso_vertical"]:
            return False
        if round(_denorm(x["density"], DENSITY)) != round(_denorm(y["density"], DENSITY)):
            return False
    return True
