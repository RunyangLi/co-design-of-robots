#!/usr/bin/env python3
"""Potential of a body under the generalist policy, predicted by training the policy inside the world model.

A body's potential is the return it reaches after the policy is trained on it. Measured references:
  adapt   critic_plan/adapt/<policy>/{train_*,test_*}: the generalist trained with PPO (15 iterations) on a
          batch of 80 bodies at once; then each body's 200-step window return, 2 replicates (adapted.jsonl).
  pilot   finetune_pilot/<body>: the generalist trained on one body for 60 iterations; window returns
          before and after are given on the command line (--pilot-real NAME=BEFORE:AFTER).
Imagined training (analytic policy gradient through the model, as SuperMimic trains its policy): a copy of
the policy's actor (mu_net; the action std stays fixed, as in PPO here) is updated to maximise the sum of
H imagined rewards plus the Rest head after them, back-propagated through the world model. Each update
uses one randomly chosen ensemble member, so that the actor cannot settle on one member's errors. Start
states come from the bodies' logged states (generalist rollouts in the wm_data folder), their reset
states, and the ends of earlier imagined rollouts of the current actor. The bodies of one adapt batch are
trained together, as in the real adaptation; each pilot body alone.
At checkpoints, each body's imagined window return with the current actor is recorded (all ensemble
members, the whole T-step window: Hwin; and 32 steps plus the Rest head: H32). After training, the actor is saved as a
snapshot and rolled out in the real simulator on its bodies (critic_eval.py rollout), which shows
whether what it learnt in the model holds in the simulator.

run       one adapt batch (--adapt DIR) or the pilot bodies (--pilot NAME ...); OUT/<group>.json
summary   against the measured returns after training: Spearman, partial Spearman beyond the zero-shot
          return, gain ranking, top-tenth picks; OUT/summary.json
"""
import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wm_train import (ACT, Data, World, imagine, load_policy, log, read_json, read_rows,  # noqa: E402
                      spearman)


def actor_mean(actor, obs, n, L):
    """The actor's action mean, without the value network."""
    from metamorph.config import cfg
    env = {k: obs[k] for k in cfg.ENV.KEYS_TO_KEEP}
    x = obs["proprioceptive"].reshape(n, L, -1).permute(1, 0, 2)
    mu, _ = actor.mu_net(x, obs["obs_padding_mask"].bool(), env, None, return_attention=False)
    return mu


def evaluate(world, data, actor, idx, args):
    import torch
    b = torch.as_tensor(idx, device=data.dyn.device)
    inputs = (data.fixed[b], data.dyn[b, 0], data.pad[b], data.padf[b], data.act_pad[b], data.edges[b])
    out = {}
    with torch.no_grad():
        for key, horizon in (("H32", 32), ("Hwin", data.T)):
            est, spread = imagine(world, data, actor, *inputs, horizon=min(horizon, data.T), noise=args.noise,
                                  seed=args.seed)
            out[key] = [float(x) for x in est.cpu().numpy()]
            out[key + "_spread"] = [float(x) for x in spread.cpu().numpy()]
    return out


def train_in_model(world, data, policy, idx, args, log_path, tag):
    """Imagined training of a copy of the policy's actor on the bodies idx; returns (actor, checkpoints)."""
    import torch
    dev = data.dyn.device
    actor = copy.deepcopy(policy)
    for p in actor.parameters():
        p.requires_grad_(False)
    params = list(actor.mu_net.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=args.lr)
    std = torch.exp(actor.log_std).reshape(1, -1)
    L, T, H, B = data.L, data.T, args.horizon, args.batch
    scales = world.scales
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    rand = lambda *shape: torch.rand(*shape, generator=gen).to(dev)
    randint = lambda high, shape: torch.randint(high, shape, generator=gen).to(dev)
    bodies = torch.as_tensor(idx, device=dev)
    buf_b = buf_s = buf_t = None
    checkpoints = {}
    t_start = time.time()
    for step in range(args.updates + 1):
        if step in args.checkpoints:
            checkpoints[str(step)] = evaluate(world, data, actor, idx, args)
            log(log_path, "{} update {}: imagined window return (whole window) mean {:.1f}, (H32) mean {:.1f}".format(
                tag, step, np.mean(checkpoints[str(step)]["Hwin"]), np.mean(checkpoints[str(step)]["H32"])))
        if step == args.updates:
            break
        bi = bodies[randint(len(idx), (B,))]
        t0 = randint(T, (B,))
        kind = rand(B)
        t0 = torch.where(kind < args.p_reset, torch.zeros_like(t0), t0)
        s = data.dyn[bi, t0]
        if buf_s is not None:  # states the current actor reached in earlier imagined rollouts
            use = kind > 1 - args.p_buffer
            pick = randint(len(buf_b), (B,))
            bi = torch.where(use, buf_b[pick], bi)
            t0 = torch.where(use, buf_t[pick], t0)
            s = torch.where(use.view(B, 1, 1), buf_s[pick], s)
        fixed, pad, padf = data.fixed[bi], data.pad[bi], data.padf[bi]
        act_pad, edges, s0 = data.act_pad[bi], data.edges[bi], data.dyn[bi, 0]
        member = world.members[int(randint(len(world.members), (1,))[0])]
        total = torch.zeros(B, device=dev)
        for k in range(H):
            obs = {"proprioceptive": data.assemble(s, fixed), "obs_padding_mask": padf,
                   "act_padding_mask": act_pad, "edges": edges}
            mu = actor_mean(actor, obs, B, L)
            eps = torch.randn(B, mu.shape[1], generator=gen).to(dev)
            a = (mu + std * eps).clamp(-1, 1).view(B, L, ACT)
            delta, r, fall = member(s, a, fixed, pad)
            nxt = s + scales["one"] * delta
            nxt = torch.where(pad.unsqueeze(-1), data.pad_state.expand_as(nxt), nxt)
            p = torch.sigmoid(fall).view(B, 1, 1)
            total = total + (t0 + k < T).float() * r * scales["reward"]
            s = (1 - p) * nxt + p * s0  # a fall restarts the episode inside the window
        left = (T - t0 - H).clamp(min=0).float() / T
        total = total + (left > 0).float() * world.rest(s, fixed, pad, left) * scales["rest"]
        loss = -(total / scales["rest"]).mean()
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        end_t = (t0 + H).clamp(max=T - 1)
        if buf_s is None:
            buf_b, buf_s, buf_t = bi, s.detach(), end_t
        else:
            buf_b = torch.cat([buf_b, bi])[-args.buffer:]
            buf_s = torch.cat([buf_s, s.detach()])[-args.buffer:]
            buf_t = torch.cat([buf_t, end_t])[-args.buffer:]
        if (step + 1) % args.log_every == 0:
            log(log_path, "{} update {}: objective {:.1f} (H{} rewards + rest), gradient norm {:.3g}, {:.1f} min".format(
                tag, step + 1, float(total.mean()), H, float(norm), (time.time() - t_start) / 60))
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor, checkpoints


def simulate(actor, folder, out_stem, uids, args):
    """Window returns of the trained actor in the real simulator on its bodies: {uid: [returns]}."""
    import torch
    policy = read_json(folder / "policy.json")
    _, ob_rms = torch.load(str(policy["snapshot"]), map_location="cpu", weights_only=False)
    snapshot = out_stem.with_suffix(".pt")
    torch.save((actor.cpu(), ob_rms), str(snapshot))
    names = list(uids) if len(uids) > 1 else list(uids) * 2  # critic_eval needs two names
    selection = out_stem.with_suffix(".selection.json")
    selection.write_text(json.dumps({"bodies": [{"name": u, "role": "potential", "cluster": -1} for u in names]}))
    rows_path = out_stem.with_suffix(".sim.jsonl")
    with open(str(out_stem.with_suffix(".sim.log")), "w") as stream:
        subprocess.run([sys.executable, str(HERE / "critic_eval.py"), "rollout", "--snapshot", str(snapshot),
                        "--config", str(policy["config"]), "--selection", str(selection),
                        "--walker-dir", str(folder / "walkers"), "--out", str(rows_path),
                        "--replicates", str(args.sim_replicates), "--batch-envs", str(args.batch_envs),
                        "--device", args.device, "--seed", str(args.seed + 11)],
                       check=True, stdout=stream, stderr=subprocess.STDOUT)
    got = {}
    for row in read_rows(rows_path):
        got.setdefault(row["name"], []).append(float(row["window_reward_sum"]))
    return got


def run(args):
    import torch
    folder = args.folder.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    log_path = out / "run.log"
    manifest_uids = {e["uid"] for e in read_rows(folder / "manifest.jsonl")}
    groups = []  # (tag, [uid], measured after-training rows {uid: [returns]})
    if args.adapt:
        batch = args.adapt.resolve(strict=True)
        prefix = "test" if batch.name.startswith("test") else "plan"
        measured = {}
        for row in read_rows(batch / "adapted.jsonl"):
            measured.setdefault(row["name"], []).append(float(row["window_reward_sum"]))
        uids, after = [], {}
        for name, returns in measured.items():
            for uid in ("{}__{}".format(prefix, name), "plan__" + name, "test__" + name):
                if uid in manifest_uids:
                    uids.append(uid)
                    after[uid] = returns
                    break
        log(log_path, "{}: {} of {} bodies found in {}".format(batch.name, len(uids), len(measured), folder))
        groups.append((batch.name, uids, after))
    for name in args.pilot or []:
        uid = "lat__pilot__{}__0".format(name)
        if uid not in manifest_uids:
            raise SystemExit("{} is not in {}".format(uid, folder))
        groups.append(("pilot_" + name, [uid], {}))
    world = World.load(folder / args.name / "wm.pt", dev)
    for net in world.members + [world.rest, world.body]:
        for p in net.parameters():
            p.requires_grad_(False)
    policy = load_policy(folder, dev)
    for tag, uids, after in groups:
        if (out / (tag + ".json")).exists():
            log(log_path, "{} done already".format(tag))
            continue
        data = Data(folder, dev, uids=set(uids))
        idx = np.array([data.uid.index(u) for u in uids])
        actor, checkpoints = train_in_model(world, data, policy, idx, args, log_path, tag)
        sim = simulate(actor, folder, out / tag, uids, args) if not args.no_sim else {}
        actor.to(dev)
        result = {"group": tag, "uids": uids, "zero_shot_real": [float(data.real[i]) for i in idx],
                  "zero_shot_real_n": [float(data.real_n[i]) for i in idx],
                  "after_real": [after.get(u) for u in uids], "sim_after_imagined": [sim.get(u) for u in uids],
                  "checkpoints": checkpoints,
                  "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}
        (out / (tag + ".json")).write_text(json.dumps(result) + "\n")
        log(log_path, "{}: saved; real simulator after imagined training: mean {:.1f} (zero-shot {:.1f})".format(
            tag, np.mean([np.mean(v) for v in sim.values()]) if sim else float("nan"), float(np.mean(data.real[idx]))))
        del data
        torch.cuda.empty_cache() if dev.type == "cuda" else None


def partial_spearman(x, y, z):
    """Rank correlation of x and y once the ranks of z are regressed out of both."""
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)
    rx, ry, rz = rank(x), rank(y), rank(z)
    A = np.stack([rz, np.ones_like(rz)], 1)
    res = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    ex, ey = res(rx), res(ry)
    return float(np.corrcoef(ex, ey)[0, 1]) if ex.std() > 0 and ey.std() > 0 else None


def summary(args):
    out = args.out.resolve(strict=True)
    results = [read_json(p) for p in sorted(out.glob("*.json"))
               if p.name != "summary.json" and not p.name.endswith(".selection.json")]
    pilot_real = {}
    for item in args.pilot_real or []:
        name, values = item.split("=")
        before, after = values.split(":")
        pilot_real["lat__pilot__{}__0".format(name)] = (float(before), float(after))
    report = {"adapt": {}, "pilot": []}
    rows = []
    for res in results:
        cps = sorted(res["checkpoints"], key=int)
        for k, uid in enumerate(res["uids"]):
            row = {"group": res["group"], "uid": uid, "before": res["zero_shot_real"][k],
                   "after": np.mean(res["after_real"][k]) if res["after_real"][k] else None,
                   "sim": np.mean(res["sim_after_imagined"][k]) if res["sim_after_imagined"][k] else None}
            for c in cps:
                for key in ("H32", "Hwin"):
                    if key in res["checkpoints"][c]:
                        row["{}@{}".format(key, c)] = res["checkpoints"][c][key][k]
            if uid in pilot_real:
                row["before_pilot"], row["after"] = pilot_real[uid]
            rows.append(row)
    keys = sorted({k for r in rows for k in r if "@" in k}, key=lambda k: (k.split("@")[0], int(k.split("@")[1])))
    for scope, select in (("all adapt", lambda r: not r["group"].startswith("pilot")),
                          ("adapt test batches (bodies held out from the world model)", lambda r: r["group"].startswith("test")),
                          ("adapt train batches", lambda r: r["group"].startswith("train"))):
        rs = [r for r in rows if select(r) and r["after"] is not None]
        if len(rs) < 5:
            continue
        before = np.array([r["before"] for r in rs])
        after = np.array([r["after"] for r in rs])
        gain = after - before
        k10 = max(1, int(0.1 * len(rs)))
        top = lambda score: float(after[np.argsort(-np.asarray(score))[:k10]].mean() - after.mean())
        table = {"bodies": len(rs), "before_mean": float(before.mean()), "after_mean": float(after.mean()),
                 "zero_shot": {"spearman_after": spearman(before, after), "top10_after_gain": top(before)},
                 "oracle_top10_after_gain": top(after)}
        sim = np.array([np.nan if r["sim"] is None else r["sim"] for r in rs])
        if not np.isnan(sim).all():
            table["sim_after_imagined"] = {"mean": float(np.nanmean(sim)), "spearman_after": spearman(sim, after),
                                           "partial_beyond_zero_shot": partial_spearman(np.nan_to_num(sim), after, before),
                                           "top10_after_gain": top(np.nan_to_num(sim))}
        for key in keys:
            est = np.array([r.get(key, np.nan) for r in rs])
            base = np.array([r.get(key.split("@")[0] + "@0", np.nan) for r in rs])
            table[key] = {"mean": float(np.nanmean(est)), "spearman_after": spearman(est, after),
                          "partial_beyond_zero_shot": partial_spearman(est, after, before),
                          "gain_spearman": spearman(est - base, gain), "top10_after_gain": top(est)}
        report["adapt"][scope] = table
    for r in rows:
        if r["group"].startswith("pilot"):
            report["pilot"].append({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()})
    text = json.dumps(report, indent=1)
    (out / "summary.json").write_text(text + "\n")
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--folder", type=Path, required=True, help="wm_data.py folder (data, model, policy, walkers)")
    p.add_argument("--name", default="wm2", help="the model's subfolder")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--adapt", type=Path, help="one adapt batch folder (selection.json, adapted.jsonl)")
    p.add_argument("--pilot", nargs="*", help="pilot bodies, each trained alone")
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--checkpoints", type=int, nargs="+", default=[0, 25, 50, 100, 200])
    p.add_argument("--horizon", type=int, default=16, help="imagined steps per update (back-propagated)")
    p.add_argument("--batch", type=int, default=256, help="imagined rollouts per update")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--p-reset", type=float, default=0.2, help="share of start states at reset")
    p.add_argument("--p-buffer", type=float, default=0.4, help="share of start states the current actor reached")
    p.add_argument("--buffer", type=int, default=8192)
    p.add_argument("--noise", type=int, default=8, help="action-noise draws per body when scoring")
    p.add_argument("--sim-replicates", type=int, default=4)
    p.add_argument("--batch-envs", type=int, default=48)
    p.add_argument("--no-sim", action="store_true")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("summary")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot-real", nargs="*", help="NAME=BEFORE:AFTER window returns of the real fine-tuning")
    args = parser.parse_args(argv)
    {"run": run, "summary": summary}[args.command](args)


if __name__ == "__main__":
    main()
