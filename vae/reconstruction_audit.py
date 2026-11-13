"""Reconstruct uniformly sampled official validation bodies without repairing them.

The public checkout has no vector-to-XML inverse converter. This module uses
its categorical/bit decoder and validity predicate, then constructs the exact
predicted DFS through official SymmetricUnimal XML primitives. Unencoded
parameters come from explicitly recorded official defaults, never an oracle.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import html
import io
import json
import os
from pathlib import Path
import pickle
import random
import sys
import tarfile
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for location in (ROOT / "derl", ROOT):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

VERSION = "official-validation-reconstruction-v1"
SPLIT_NOTE = "Official key%10==0 validation holdout, used for model selection; NOT an independent test set."


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as handle:
        json.dump(jsonable(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def select_holdout(data_path, num_samples=10, seed=42):
    """Header-only uniform reservoir over all complete numeric holdout keys.

    Offsets are kept only for holdout members. No archive is extracted. The
    sorted/unsorted member order cannot bias reservoir sampling.
    """
    rng = random.Random(seed)
    index = {}
    reservoir = []
    total_pt = 0
    holdout_pt = 0
    roles = {".xml": "xml", ".pkl": "pkl", ".pt": "pt"}
    with tarfile.open(str(data_path), mode="r:") as archive:
        for member in archive:
            if not member.isfile():
                continue
            path = Path(member.name)
            if path.suffix not in roles or not path.stem.isdigit():
                continue
            role = roles[path.suffix]
            if role == "pt":
                total_pt += 1
            if int(path.stem) % 10:
                continue
            row = index.setdefault(path.stem, {})
            if role in row:
                raise ValueError("Ambiguous repeated archive member for " + path.stem + "/" + role)
            row[role] = dict(name=member.name, offset=member.offset_data, size=member.size)
            if role == "pt":
                holdout_pt += 1
                if len(reservoir) < num_samples:
                    reservoir.append(path.stem)
                else:
                    slot = rng.randrange(holdout_pt)
                    if slot < num_samples:
                        reservoir[slot] = path.stem
            # tarfile otherwise retains a Python TarInfo for every member.
            archive.members.clear()
    incomplete = [key for key, row in index.items() if set(row) != {"xml", "pkl", "pt"}]
    if incomplete:
        raise ValueError("Holdout has incomplete XML/PKL/PT groups: " + repr(incomplete[:10]))
    if holdout_pt < num_samples:
        raise ValueError("Requested more samples than complete holdout bodies")
    selected = sorted(reservoir, key=int)
    return dict(population_holdout=holdout_pt, total_numeric_pt=total_pt,
                keys=selected, reservoir_slots=reservoir,
                members={key: index[key] for key in selected},
                algorithm="uniform Algorithm R reservoir over each holdout PT member exactly once; all holdout triplets checked")


def read_selected(data_path, selection):
    with Path(data_path).open("rb") as archive:
        for key in selection["keys"]:
            payload = {}
            for role, member in selection["members"][key].items():
                archive.seek(member["offset"])
                raw = archive.read(member["size"])
                if len(raw) != member["size"]:
                    raise ValueError("Archive changed/truncated while reading selected group")
                payload[role] = raw
            yield key, payload


def decode_outputs(continuous, category_binary, depth):
    """Literal argmax and >0-logit rules from official latent_cluster.py."""
    from tools.util import TOTAL_CATEGORY, BINARY_TOKEN, THETA_CLASS, PHI_CLASS, JOINTX_CLASS, JOINTY_CLASS
    categorical, binary = torch.split(category_binary, [TOTAL_CATEGORY, BINARY_TOKEN], dim=-1)
    classes = torch.split(categorical, [THETA_CLASS, PHI_CLASS, JOINTX_CLASS, JOINTY_CLASS], dim=-1)
    category = torch.cat([part.argmax(-1, keepdim=True) for part in classes], dim=-1)
    return torch.cat([continuous, category.to(continuous.dtype), (binary > 0).to(continuous.dtype),
                      depth.argmax(-1, keepdim=True).to(continuous.dtype)], dim=-1)


def dfs_parents(decoded, seq_len):
    """Validate predicted depths, without substituting input depths."""
    parents = [-1]
    stack = [0]
    for i in range(1, seq_len):
        depth = int(decoded[i, 13])
        if depth < 1 or depth > len(stack):
            raise ValueError("Predicted DFS has no parent at token " + str(i))
        parents.append(stack[depth - 1])
        stack = stack[:depth] + [i]
    return parents


def configure_official():
    from derl.config import cfg
    cfg.defrost()
    cfg.merge_from_file(str(ROOT / "derl/configs/evo/ft.yml"))
    cfg.UNIMAL_TEMPLATE = str(ROOT / "derl/derl/envs/assets/unimal.xml")
    cfg.freeze()
    return cfg


def construct_predicted_xml(decoded, seq_len, destination):
    """Explicit inverse adapter built with unchanged official XML primitives."""
    from derl.envs.morphology import SymmetricUnimal
    from derl.utils import xml as xu
    from derl.utils import mjpy as mu
    from tools.util import denormalize, validity_check
    from tools.config import (HEAD_DENSITY_MIN, HEAD_DENSITY_MAX, LIMB_HEIGHT_MIN,
                              LIMB_HEIGHT_MAX, LIMB_DENSITY_MIN, LIMB_DENSITY_MAX,
                              JOINT_GEAR_MIN, JOINT_GEAR_MAX)
    decoded = torch.as_tensor(decoded).detach().cpu()
    if not torch.isfinite(decoded).all():
        raise ValueError("Nonfinite decoded parameters; no repair is permitted")
    if int(validity_check(decoded)) != int(seq_len):
        raise ValueError("Supplied sequence length disagrees with predicted EOS")
    cfg = configure_official()
    parents = dfs_parents(decoded, seq_len)
    head_radius = float(cfg.TORSO.HEAD_RADIUS_RANGE[0])
    limb_radius = float(cfg.LIMB.RADIUS_RANGE[0])
    u = object.__new__(SymmetricUnimal)
    u.id = "reconstruction"
    u.parent_id = ""
    u.curr_mutation = ""
    u.init_state = None
    u.root, u.tree = xu.etree_from_xml(cfg.UNIMAL_TEMPLATE)
    u.worldbody = u.root.find("worldbody")
    u.actuator = u.root.find("actuator")
    u.contact = u.root.find("contact")
    u.body_params = dict(torso_mode="vertical" if int(decoded[0, 10]) else "horizontal_y",
                        torso_density=float(denormalize(float(decoded[0, 3]), HEAD_DENSITY_MIN, HEAD_DENSITY_MAX)),
                        limb_density=float(denormalize(float(decoded[1, 3]), LIMB_DENSITY_MIN, LIMB_DENSITY_MAX)),
                        num_torso=0)
    u.limb_metadata = defaultdict(dict)
    u.contact_pairs = set()
    u.mirror_sites = {}
    u.num_limbs = seq_len - 1
    u.limb_idx = seq_len - 1
    u.num_torso = 1
    u.torso_list = [0]
    u.growth_torso = [0]
    u.limb_list = []
    u.unimal = u._construct_head()
    u.worldbody.append(u.unimal)
    bodies = [u.unimal]
    theta = np.radians(np.arange(8) * 45)
    phi = np.radians(np.array([90, 135, 180]))
    for token in range(1, seq_len):
        row = decoded[token]
        parent_token = parents[token]
        parent_limb = parent_token - 1
        parent_name = "torso/0" if parent_token == 0 else "limb/" + str(parent_limb)
        site_name = "torso/0" if parent_token == 0 else "limb/{}/{}".format("mid" if int(row[11]) else "btm", parent_limb)
        sites = xu.find_elem(bodies[parent_token], "site", "name", site_name, child_only=True)
        if len(sites) != 1:
            raise ValueError("Decoded attachment site not available: " + site_name)
        axes = ("x" if int(row[8]) else "") + ("y" if int(row[9]) else "")
        if not axes:
            raise ValueError("Predicted non-root body has no joint")
        height = float(denormalize(float(row[0]), LIMB_HEIGHT_MIN, LIMB_HEIGHT_MAX))
        density = float(denormalize(float(row[3]), LIMB_DENSITY_MIN, LIMB_DENSITY_MAX))
        gears = [float(denormalize(float(row[1 if axis == "x" else 2]), JOINT_GEAR_MIN, JOINT_GEAR_MAX)) for axis in axes]
        ranges = [list(cfg.BODY.JOINT_ANGLE_LIST[int(row[6 if axis == "x" else 7])]) for axis in axes]
        params = dict(limb_radius=limb_radius, limb_height=height, limb_density=density,
                      joint_axis=axes, joint_range=ranges, gear=gears)
        orient = (height, float(theta[int(row[4])]), float(phi[int(row[5])]))
        limb, official_orient = u._construct_limb(token - 1, sites[0], "growth_site", params, orient=orient)
        bodies[parent_token].append(limb)
        bodies.append(limb)
        u._add_actuator("limb", token - 1, params)
        u.limb_list.append([token - 1])
        u.limb_metadata[token - 1] = dict(depth=int(row[13]), limb_density=density,
            limb_radius=limb_radius, limb_height=height, joint_axis=axes,
            joint_range={axis: tuple(r) for axis, r in zip(axes, ranges)}, gear=dict(zip(axes, gears)),
            orient=official_orient, parent_name=parent_name, site=site_name)
    # Same explicit canonical height/joint/sensor helpers as upstream. Do not
    # call _exclude_permanent_contacts: that would hide reconstructed contacts.
    u.set_head_pos()
    u._align_joints_actuators()
    u._add_sensors()
    u._update_joint_axis()
    destination = Path(destination)
    xu.save_etree_as_xml(u.tree, str(destination))
    state = u.get_pkl_dict()
    state["xml_path"] = str(destination)
    with destination.with_suffix(".pkl").open("wb") as handle:
        pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
    sim = mu.mjsim_from_etree(u.root)
    sim.forward()
    template_root, _ = xu.etree_from_xml(cfg.UNIMAL_TEMPLATE)
    normal_joint = template_root.find("./default/default[@class='normal_joint']/joint")
    geom_default = template_root.find("./default/geom")
    return sim, state, dict(parent_token_indices=parents, head_radius=head_radius, limb_radius=limb_radius,
        unencoded_parameters_source="official cfg/template defaults, not model predictions and not copied input topology",
        no_topology_repair=True, no_ground_truth_depth_used=True,
        no_automatic_contact_exclusions=True, mirror_symmetry_not_enforced=True,
        vertical_placement="unchanged official set_head_pos; translation only",
        official_primitives=["_construct_head", "_construct_limb", "_add_actuator", "set_head_pos", "_align_joints_actuators", "_add_sensors", "_update_joint_axis"],
        unencoded_template_parameters=dict(template_path=cfg.UNIMAL_TEMPLATE, template_sha256=sha(cfg.UNIMAL_TEMPLATE),
            normal_joint_defaults=dict(normal_joint.attrib), geom_defaults=dict(geom_default.attrib),
            head_radius=head_radius, limb_radius=limb_radius,
            note="These fixed template/default properties are not predicted by this VAE's 14-column representation."),
        body_global_limb_density_note="metadata uses first decoded limb density; each geom retains its own unmodified decoded density")


def geometry(sim):
    rows = []
    for i, name in enumerate(sim.model.geom_names):
        if name and (name.startswith("limb/") or name.startswith("torso/")):
            rows.append(dict(name=name, type=int(sim.model.geom_type[i]),
                position=sim.data.geom_xpos[i].copy().tolist(),
                rotation=sim.data.geom_xmat[i].copy().reshape(3, 3).tolist(),
                size=sim.model.geom_size[i].copy().tolist()))
    return rows


def render_official(sim, destination, extent):
    """Use MuJoCo's unchanged offscreen context at qpos0, no simulator step."""
    from mujoco_py import MjRenderContextOffscreen
    import imageio.v2 as imageio
    rows = geometry(sim)
    centers = np.asarray([r["position"] for r in rows])
    context = MjRenderContextOffscreen(sim, device_id=0)
    context.cam.lookat[:] = (centers.min(0) + centers.max(0)) / 2
    context.cam.distance = float(max(1.0, extent * 2.2))
    context.cam.azimuth = 135
    context.cam.elevation = -20
    frame = sim.render(640, 480, mode="offscreen")
    imageio.imwrite(str(destination), frame[::-1])


def draw_geometry(ax, rows, extent, title):
    """Fallback uses actual compiled MuJoCo geom transforms, not inferred feet."""
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
    all_points = []
    for i, row in enumerate(rows):
        p = np.array(row["position"])
        rot = np.array(row["rotation"])
        size = np.array(row["size"])
        all_points.append(p)
        if row["type"] == 3:  # MuJoCo capsule, local z half length.
            ends = np.stack([p - rot[:, 2] * size[1], p + rot[:, 2] * size[1]])
            ax.plot(*ends.T, color=colors[i % len(colors)], linewidth=max(3, size[0] * 80), solid_capstyle="round")
            all_points.extend(ends)
        else:
            ax.scatter(*p, s=max(30, size[0] * 1200), color=colors[i % len(colors)])
    points = np.array(all_points)
    center = (points.min(0) + points.max(0)) / 2
    radius = max(extent / 2, 0.4)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=135)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")


def draw_raw_topology(ax, decoded, reason, title="Raw decoded topology — INVALID (not repaired)"):
    depths = decoded[:, 13]
    eos = np.flatnonzero(decoded[:, 12] == 1)
    seq = int(eos[0] + 1) if len(eos) else len(decoded)
    ax.plot(np.arange(len(decoded)), -depths, color="#999999", linestyle=":", label="Raw token order")
    for i, depth in enumerate(depths):
        ax.scatter(i, -depth, c="#D55E00" if i < seq else "#aaaaaa", s=60, marker="*" if i in eos else "o")
        ax.annotate("{}\njoint:{}{}".format(i, int(decoded[i, 8]), int(decoded[i, 9])), (i, -depth), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7)
    ax.axvline(seq - .5, color="#D55E00", linestyle="--", alpha=.6)
    ax.set_xlabel("All 11 predicted token indices (star = predicted EOS)")
    ax.set_ylabel("Negative predicted DFS depth")
    ax.set_xlim(-.6, len(decoded) - .4)
    ax.set_ylim(-max(float(np.max(depths)), 1) - 1.4, 1.6)
    ax.set_title(title, fontsize=10)
    ax.text(.02, .02, str(reason)[:220], transform=ax.transAxes, va="bottom", fontsize=8, color="#a33", wrap=True)
    ax.grid(alpha=.2)


def make_figure(input_sim, output_sim, decoded, status, destination, render_backend="auto"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    left = geometry(input_sim)
    right = geometry(output_sim) if output_sim is not None else []
    points = np.array([r["position"] for r in left + right])
    extent = max(1.0, float(np.ptp(points, axis=0).max()) + .5)
    image_paths = [Path(destination).with_name("input_render.png"), Path(destination).with_name("reconstruction_render.png")]
    simulations = [input_sim, output_sim]
    rendered = []
    for sim, path in zip(simulations, image_paths):
        if sim is None:
            rendered.append(False)
            continue
        try:
            if render_backend == "matplotlib":
                raise RuntimeError("matplotlib backend explicitly selected")
            # CPU OSMesa is configured by conda activate loki. Avoid triggering
            # a fatal GLFW display error when the CLI is run outside that env.
            if not os.environ.get("DISPLAY") and os.environ.get("MUJOCO_PY_FORCE_CPU") != "1":
                raise RuntimeError("No display or configured CPU offscreen context")
            render_official(sim, path, extent)
            rendered.append(True)
        except Exception as exc:
            status.setdefault("render_notes", []).append(str(exc))
            rendered.append(False)
    fig = plt.figure(figsize=(12, 5.4))
    for i, (rows, title) in enumerate(((left, "Input XML at qpos0"), (right, "Reconstructed XML at qpos0"))):
        if i == 1 and output_sim is None:
            ax = fig.add_subplot(1, 2, 2)
            draw_raw_topology(ax, decoded, status.get("error", "Invalid decoded structure"))
        elif rendered[i]:
            ax = fig.add_subplot(1, 2, i + 1)
            ax.imshow(plt.imread(image_paths[i]))
            ax.set_title(title)
            ax.axis("off")
        else:
            ax = fig.add_subplot(1, 2, i + 1, projection="3d")
            draw_geometry(ax, rows, extent, title)
    fig.suptitle("Archive key {} | {}".format(status["key"], status["status"]))
    fig.text(.5, .01, "Validation holdout used in training/model selection, not independent test. Radii/template parameters are NOT model predictions.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, .94))
    fig.savefig(str(destination), dpi=180)
    plt.close(fig)
    # Always preserve the raw predicted topology, even for valid XMLs.
    fig, ax = plt.subplots(figsize=(10, 4.5))
    draw_raw_topology(ax, decoded, status.get("error", "No topology repair was applied"),
                      title="Raw decoded token topology (all outputs, without input-depth substitution)")
    fig.tight_layout()
    fig.savefig(str(Path(destination).with_name("decoded_topology.png")), dpi=180)
    plt.close(fig)
    return dict(input="mujoco_offscreen" if rendered[0] else "matplotlib_from_mujoco_geoms",
                output="raw_invalid_token_diagram" if output_sim is None else "mujoco_offscreen" if rendered[1] else "matplotlib_from_mujoco_geoms")


def run_audit(checkpoint_dir, data_path, output_dir, seed=42, num_samples=10, gpu=0, render_backend="auto"):
    from tools.util import (D_TOKEN, N_TOKENS, CONTINUOUS_TOKEN, CATEGORY_TOKEN, BINARY_TOKEN,
                            THETA_CLASS, PHI_CLASS, JOINTX_CLASS, JOINTY_CLASS, validity_check)
    from vae.model import Model_VAE
    from derl.utils import mjpy as mu
    from derl.utils import xml as xu
    from tools.pkl_2_vec_new import pkl_to_vec
    checkpoint_dir = Path(checkpoint_dir).resolve()
    checkpoint = checkpoint_dir / "model.pt"
    data_path = Path(data_path).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    configuration = dict(version=VERSION, checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
        data_path=str(data_path), archive_bytes=data_path.stat().st_size, archive_sha256=sha(data_path),
        seed=int(seed), num_samples=int(num_samples), model=dict(n_layer=4, n_head=4, h_dim=32, d_depth=32, factor=8),
        split_note=SPLIT_NOTE, reconstruction_action="one fixed-seed posterior sample per selected body; no best-of-N selection",
        decoder_rules="official continuous outputs; category/depth argmax; binary logit>0; validate predicted tokens without groundtruth depth")
    selection_path = output / "selection.json"
    if selection_path.exists():
        saved = json.loads(selection_path.read_text())
        if saved["configuration"] != configuration:
            raise RuntimeError("Existing reconstruction audit uses a different checkpoint/dataset/configuration")
        selection = saved["selection"]
    else:
        if any(output.iterdir()):
            raise RuntimeError("Output directory is not an existing audit or empty; refusing overwrite")
        selection = select_holdout(data_path, num_samples, seed)
        atomic_json(selection_path, dict(configuration=configuration, selection=selection))
    if (output / "manifest.json").exists():
        previous = json.loads((output / "manifest.json").read_text())
        complete_artifacts = (output / "comparison_grid.png").is_file() and (output / "index.html").is_file()
        for key in selection["keys"]:
            complete_artifacts = complete_artifacts and all((output / ("sample_" + key) / name).is_file() for name in ("comparison.png", "model_outputs.pt", "metadata.json", "input.xml", "input.pkl", "input.pt"))
        if previous.get("completed") and previous.get("configuration") == configuration and previous.get("implementation_sha256") == sha(Path(__file__)) and complete_artifacts:
            return previous
    device = torch.device("cuda:" + str(gpu) if torch.cuda.is_available() and gpu >= 0 else "cpu")
    torch.set_num_threads(4)
    model = Model_VAE(4, N_TOKENS, D_TOKEN, 32, 32, n_head=4, factor=8).to(device)
    model.load_state_dict(torch.load(str(checkpoint), map_location=device, weights_only=True), strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    records = []
    for key, payload in read_selected(data_path, selection):
        folder = output / ("sample_" + key)
        folder.mkdir(exist_ok=True)
        for role, raw in payload.items():
            (folder / ("input." + role)).write_bytes(raw)
        combined = torch.load(io.BytesIO(payload["pt"]), map_location="cpu", weights_only=True)
        assert tuple(combined.shape) == (N_TOKENS, 2 * D_TOKEN)
        x, mask = combined[:, :D_TOKEN].float(), combined[:, D_TOKEN:].float()
        masked = x.masked_fill(mask == 0, 0)
        torch.save(masked, folder / "input_masked.pt")
        con, cat, binary, depth = masked.to(device).unsqueeze(0).split([CONTINUOUS_TOKEN, CATEGORY_TOKEN, BINARY_TOKEN, 1], dim=-1)
        onehot = torch.cat([torch.nn.functional.one_hot(cat[:, :, i].long(), num_classes=n)
                            for i, n in enumerate((THETA_CLASS, PHI_CLASS, JOINTX_CLASS, JOINTY_CLASS))], dim=-1)
        numerical = torch.cat([con, onehot, binary], dim=-1)
        posterior_seed = (int(seed) + int(key) * 1000003) % (2 ** 31)
        torch.manual_seed(posterior_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(posterior_seed)
        captured = {}
        def capture_sample(module, inputs):
            captured["z"] = inputs[0].detach().cpu().clone()
        hook = model.VAE.decoder.register_forward_pre_hook(capture_sample)
        try:
            with torch.no_grad():
                c, cb, d, latent_mu, latent_logvar = model(numerical, depth)
                decoded = decode_outputs(c, cb, d)[0].cpu()
        finally:
            hook.remove()
        raw = dict(continuous=c.cpu(), category_binary_logits=cb.cpu(), depth_logits=d.cpu(),
                   latent_mu=latent_mu.cpu(), latent_logvar=latent_logvar.cpu(),
                   latent_sample_used=captured["z"],
                   decoded_vector=decoded, input_vector=x, input_mask=mask, input_masked=masked,
                   posterior_seed=posterior_seed)
        torch.save(raw, folder / "model_outputs.pt")
        np.savez_compressed(str(folder / "model_outputs.npz"), **{k: v.numpy() for k, v in raw.items() if isinstance(v, torch.Tensor)})
        torch.save(decoded, folder / "reconstruction_decoded.pt")
        input_root, _ = xu.etree_from_xml(str(folder / "input.xml"))
        input_sim = mu.mjsim_from_etree(input_root)
        input_sim.forward()
        status = dict(key=key, posterior_seed=posterior_seed, status="invalid", split_note=SPLIT_NOTE,
            input_seq_len=int(validity_check(masked)), predicted_depth=decoded[:, 13].int().tolist(),
            input_depth=masked[:, 13].int().tolist(), predicted_eos=decoded[:, 12].int().tolist(),
            input_geom_radii={r["name"]: r["size"][0] for r in geometry(input_sim)},
            no_sample_replacement=True, no_oracle_depth_or_topology_repair=True)
        output_sim = None
        try:
            if not all(torch.isfinite(tensor).all() for tensor in (c, cb, d, latent_mu, latent_logvar)):
                raise ValueError("Nonfinite model output or posterior parameter")
            seq_len = int(validity_check(decoded))
            status.update(official_validity_passed=True, predicted_seq_len=seq_len,
                          original_generation_limb_range_valid=4 <= seq_len - 1 <= 10)
            output_sim, state, construction = construct_predicted_xml(decoded, seq_len, folder / "reconstruction.xml")
            status.update(status="valid_decoded_topology_and_compilable_XML", construction=construction,
                          xml_compilation_passed=True, no_physics_stability_claim=True)
            try:
                encoded, encoded_mask = pkl_to_vec(pickle.loads(pickle.dumps(state)))
                torch.save(torch.cat([encoded, encoded_mask], dim=-1), folder / "reconstruction_reencoded.pt")
                active = encoded_mask.bool()
                status["official_roundtrip_encoded_mask_max_abs_error"] = float((encoded.float()[active] - decoded[active]).abs().max())
                status["official_roundtrip_converter_passed"] = True
            except Exception as exc:
                status.update(official_roundtrip_converter_passed=False, roundtrip_error=str(exc))
        except Exception as exc:
            status.update(error=type(exc).__name__ + ": " + str(exc), diagnostic_traceback=traceback.format_exc())
            with (folder / "reconstruction_diagnostic.pkl").open("wb") as handle:
                pickle.dump(dict(status="invalid", decoded_vector=decoded.numpy(), diagnostics=status), handle)
            from lxml import etree
            diagnostic = etree.Element("invalid_reconstruction", reason=str(exc), repaired="false")
            etree.SubElement(diagnostic, "decoded_tokens_json").text = json.dumps(decoded.tolist())
            (folder / "reconstruction.invalid.xml").write_bytes(etree.tostring(diagnostic, pretty_print=True))
        status["renderer"] = make_figure(input_sim, output_sim, decoded.numpy(), status, folder / "comparison.png", render_backend)
        status["artifacts"] = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in folder.iterdir() if p.is_file() and p.suffix != ".json"}
        atomic_json(folder / "metadata.json", status)
        records.append(status)
        atomic_json(output / "progress.json", dict(completed_samples=len(records), target=num_samples,
                                                   keys=selection["keys"], raw_invalid_results_retained=True))
        print(json.dumps(dict(key=key, status=status["status"], error=status.get("error"))), flush=True)
    # No training, normalization updates, or weight changes are permitted.
    assert sha(checkpoint) == configuration["checkpoint_sha256"]
    result = dict(completed=True, configuration=configuration, selection=selection, records=records,
        samples=len(records), valid_outputs=sum(r["status"] != "invalid" for r in records),
        invalid_outputs=sum(r["status"] == "invalid" for r in records),
        all_requested_samples_retained=len(records) == num_samples,
        no_invalid_sample_replacement=True, wall_seconds=time.monotonic() - started,
        implementation_sha256=sha(Path(__file__)), completed_utc=datetime.now(timezone.utc).isoformat())
    import matplotlib.pyplot as plt
    rows = (len(records) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(14, 4 * rows), squeeze=False)
    for ax, row in zip(axes.ravel(), records):
        ax.imshow(plt.imread(output / ("sample_" + row["key"]) / "comparison.png"))
        ax.set_title("Key {}: {}".format(row["key"], row["status"]), fontsize=9)
        ax.axis("off")
    for ax in axes.ravel()[len(records):]:
        ax.axis("off")
    fig.suptitle("Official validation holdout: input / predicted reconstruction (not an independent test)")
    fig.tight_layout(rect=(0, 0, 1, .98))
    fig.savefig(str(output / "comparison_grid.png"), dpi=180)
    plt.close(fig)
    cards = []
    for row in records:
        key = row["key"]
        cards.append('<figure><a href="sample_{0}/comparison.png"><img src="sample_{0}/comparison.png"></a><figcaption>Key {0}: {1}</figcaption><a href="sample_{0}/metadata.json">All saved data</a></figure>'.format(key, html.escape(row["status"])))
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Validation reconstruction audit</title><style>body{font:16px system-ui;margin:2rem}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(450px,1fr));gap:1rem}figure{margin:0}img{width:100%}</style><h1>Input / reconstruction structures</h1><p>' + html.escape(SPLIT_NOTE) + '</p><p>Invalid predictions are retained without topology repair. Radii and other template parameters are explicitly not model predictions.</p><main>' + ''.join(cards) + '</main>')
    result["gallery"] = str(output / "comparison_grid.png")
    result["html"] = str(output / "index.html")
    result["upstream_source_sha256"] = {str(path.relative_to(ROOT)): sha(path) for path in (
        ROOT / "vae/model.py", ROOT / "vae/latent_cluster.py", ROOT / "tools/util.py",
        ROOT / "tools/pkl_2_vec_new.py", ROOT / "derl/derl/envs/morphology.py",
        ROOT / "derl/derl/envs/assets/unimal.xml")}
    # Publish completion only after every per-body artifact and gallery exists.
    atomic_json(output / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--render-backend", choices=["auto", "mujoco", "matplotlib"], default="auto")
    args = parser.parse_args()
    if args.num_samples < 1:
        parser.error("num-samples must be positive")
    result = run_audit(args.checkpoint_dir, args.data_path, args.output_dir, args.seed, args.num_samples, args.gpu, args.render_backend)
    print(json.dumps({k: result[k] for k in ("completed", "samples", "valid_outputs", "invalid_outputs", "wall_seconds")}))


if __name__ == "__main__":
    main()
