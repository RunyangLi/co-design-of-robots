#!/usr/bin/env python3
"""World model of the frozen generalist policy, conditioned on a body's VAE latent z (data: wm_data.py).

Every piece is a plain network, so the return a body gets under the frozen policy can be differentiated
with respect to z:
  BodyHead  z (11 tokens x 32) -> for each of the L limb slots: the observation entries the body's model
            fixes (35), the state at reset (17), and whether the slot holds a limb. Trained on (z, body).
  Dynamics  transformer over limb tokens [state 17, action 2 (clipped to the actuator range), fixed 35]
            -> change of each limb's state; from the pooled real limbs: reward and fall (logit).
            An ensemble of E members fitted on K-step windows rolled out from a logged state with the logged
            actions (SuperMimic's k-step autoregressive fit); a window stops at a reset.
  Rest      transformer over [state, fixed, steps left / T] -> reward still to come in the T-step window.
Estimators of a body's T-step window return under the frozen policy, rolling the policy (its mean plus
fixed-std noise, as in the metric) inside the ensemble's mean from the reset state; a predicted fall mixes
the state back to the reset state, as the window goes on after a reset:
  H0    the Rest head at reset (a plain critic, for comparison)
  H32   32 imagined steps, then the Rest head
  H200  T imagined steps
each with the body's true fixed entries and reset state ("true"), or BodyHead's from z ("z"; limb slots,
joints and tree taken from the true body).

train     fit BodyHead, Rest and the ensemble on the training bodies; FOLDER/wm/wm.pt
evaluate  open-loop prediction error by horizon against holding the state; estimators against the real
          window returns (Spearman) on held-out and validation bodies; FOLDER/wm/report.json
ztest     for some bases: gradient of an estimator with respect to z (BodyHead anchored at the base:
          fixed(z) = true fixed + g(z) - g(z_base)), steps along +grad / -grad / random directions in
          latent units, decoded to bodies as the CMA-ES search does, simulated REPLICATES times with
          wm_data.py collect; FOLDER/wm/ztest/summary.json
"""
import argparse
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import body_gradient as bg  # noqa: E402  (puts derl, metamorph and the repo root on sys.path)

ROOT = bg.ROOT
STATE, FIXED, ACT = 17, 35, 2
SHARD_KEYS = ("uid", "static", "dyn", "action", "reward", "done", "obs_padding_mask", "act_padding_mask", "edges")


def read_json(path):
    with open(str(path)) as stream:
        return json.load(stream)


def read_rows(path):
    with open(str(path)) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def log(path, text):
    line = "[{}] {}".format(time.strftime("%H:%M:%S"), text)
    print(line, flush=True)
    with open(str(path), "a") as stream:
        stream.write(line + "\n")


# ----------------------------------------------------------------------------- data

class Layout(object):
    """How the policy's flat observation splits into per-limb fixed and state entries (meta.json)."""

    def __init__(self, folder, device):
        import torch
        meta = read_json(Path(folder) / "meta.json")
        self.meta = meta
        self.L, self.T = int(meta["max_limbs"]), int(meta["steps"])
        self.static_index = np.array(meta["static_index"])
        self.state_index = np.array(meta["state_index"])
        mean, var = np.array(meta["ob_rms_mean"]), np.array(meta["ob_rms_var"])
        pad_value = np.clip(-mean / np.sqrt(var + 1e-8), -10, 10)  # a padded limb's normalised zeros
        t = lambda x, dtype=torch.float32: torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=device)
        self.pad_fixed = t(pad_value[self.static_index].reshape(self.L, FIXED))
        self.pad_state = t(pad_value[self.state_index].reshape(self.L, STATE))
        order = np.concatenate([self.static_index, self.state_index])
        self.unorder = t(np.argsort(order), torch.long)  # flat obs = cat(fixed, state)[:, unorder]

    def split_obs(self, prop):
        """Flat normalised observations (n, L*52) -> fixed (n, L, 35) and state (n, L, 17)."""
        n = prop.shape[0]
        return prop[:, self.static_index].reshape(n, self.L, FIXED), prop[:, self.state_index].reshape(n, self.L, STATE)

    def assemble(self, state, fixed):
        """Policy observation (flat, normalised) from per-limb state and fixed entries."""
        import torch
        n = state.shape[0]
        flat = torch.cat([fixed.reshape(n, -1), state.reshape(n, -1)], 1)
        return flat[:, self.unorder]


class Data(Layout):
    """All shards of a wm_data.py folder (and of extra folders in the same format, such as a ztest
    folder), as tensors on one device."""

    def __init__(self, folder, device, uids=None, extra=()):
        import torch
        folder = Path(folder)
        super(Data, self).__init__(folder, device)
        L, T = self.L, self.T
        for other in extra:
            m = read_json(Path(other) / "meta.json")
            if m["state_index"] != self.meta["state_index"] or m["ob_rms_mean"] != self.meta["ob_rms_mean"] \
                    or int(m["steps"]) != T:
                raise SystemExit("{} was collected differently (policy, layout or steps)".format(other))
        manifest, parts, latent_rows = {}, defaultdict(list), {}
        for source_folder in [folder] + [Path(e) for e in extra]:
            for e in read_rows(source_folder / "manifest.jsonl"):
                manifest[e["uid"]] = e
            if (source_folder / "latents.npz").exists():
                # read each array once: indexing an npz file re-reads the whole array every time
                with np.load(str(source_folder / "latents.npz")) as lat_file:
                    lat = {key: lat_file[key] for key in ("uid", "z", "has_z", "scale")}
                for u, has, row in zip(lat["uid"], lat["has_z"], lat["z"]):
                    if has:
                        latent_rows[str(u)] = row
                if source_folder == folder:
                    self.z_scale = lat["scale"].astype(np.float32)
            wanted = None if uids is None else list(uids)
            for path in sorted((source_folder / "shards").glob("shard_?????.npz")):
                with np.load(str(path)) as shard:
                    names = shard["uid"]
                    keep = np.ones(len(names), bool) if wanted is None else np.isin(names, wanted)
                    if keep.any():
                        for key in SHARD_KEYS:
                            parts[key].append(names[keep] if key == "uid" else shard[key][keep])
        if not parts:
            raise SystemExit("no shards (or none of the bodies asked for) in {}".format(folder / "shards"))
        a = {key: np.concatenate(value) for key, value in parts.items()}
        n = len(a["uid"])
        if a["dyn"].shape[1] != T + 1:
            raise SystemExit("shards hold {} steps, meta says {}".format(a["dyn"].shape[1] - 1, T))
        self.uid = [str(u) for u in a["uid"]]
        self.entries = [manifest[u] for u in self.uid]
        self.source = np.array([e["source"] for e in self.entries])
        label = np.array([np.nan if e.get("label") is None else e["label"] for e in self.entries], float)
        label_n = np.array([e.get("label_n") or 0 for e in self.entries], float)
        window = a["reward"].sum(1).astype(float)
        self.window = window
        # real return: this rollout and the earlier runs' replicates of the same body, pooled
        self.real = np.where(label_n > 0, (window + np.nan_to_num(label) * label_n) / (1 + label_n), window)
        self.real_n = 1 + label_n
        z = np.zeros((n, len(self.z_scale)), np.float32)
        has = np.zeros(n, bool)
        for i, u in enumerate(self.uid):
            if u in latent_rows:
                z[i], has[i] = latent_rows[u], True
        t = lambda x, dtype=torch.float32: torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=device)
        self.fixed = t(a["static"].reshape(n, L, FIXED))
        self.dyn = t(a["dyn"].reshape(n, T + 1, L, STATE))
        self.action = t(np.clip(a["action"], -1, 1).reshape(n, T, L, ACT))
        self.reward = t(a["reward"])
        self.done = t(a["done"], torch.bool)
        self.padf = t(a["obs_padding_mask"])
        self.pad = self.padf > 0.5
        self.act_pad = t(a["act_padding_mask"])
        self.edges = t(a["edges"])
        self.z = t(z / self.z_scale)  # in units of the reference codes' spread
        self.has_z = has
        self.n = n

    def split(self, heldout_sources, val_share, seed):
        rng = np.random.default_rng(seed)
        held = np.isin(self.source, heldout_sources)
        rest = np.flatnonzero(~held)
        val = rng.choice(rest, size=max(1, int(round(val_share * len(rest)))), replace=False) if len(rest) > 1 else rest[:0]
        train = np.setdiff1d(rest, val)
        if not held.any():  # no held-out source here (small tests): use the validation bodies
            held = np.zeros(self.n, bool)
            held[val] = True
        return train, val, np.flatnonzero(held)


def change_scales(data, train, K, max_bodies=2000, seed=0):
    """Std of one-step and K-step state changes per state entry (real limbs, no reset in between)."""
    import torch
    rng = np.random.default_rng(seed)
    pick = torch.as_tensor(rng.choice(train, size=min(max_bodies, len(train)), replace=False), device=data.dyn.device)
    dyn, done, real = data.dyn[pick], data.done[pick], ~data.pad[pick]
    out = {}
    for name, k in (("one", 1), ("k", K)):
        diff = dyn[:, k:] - dyn[:, :-k]  # (B, T+1-k, L, S)
        ok = torch.ones(diff.shape[:2], dtype=torch.bool, device=dyn.device)
        for j in range(k):
            ok &= ~done[:, j:done.shape[1] - k + 1 + j]
        mask = (ok[:, :, None] & real[:, None, :]).float()[..., None]
        m = (diff * mask).sum((0, 1, 2)) / mask.sum((0, 1, 2))
        v = (((diff - m) ** 2) * mask).sum((0, 1, 2)) / mask.sum((0, 1, 2))
        out[name] = v.sqrt().clamp(min=1e-3 if k == 1 else 1e-2)
    rewards = data.reward[pick]
    out["reward"] = rewards.std().clamp(min=1e-3)
    out["rest"] = rewards.sum(1).std().clamp(min=1.0)
    return out


# ----------------------------------------------------------------------------- networks

def build_networks(L, cfg):
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        """Pre-norm self-attention block (written out so that it runs on old torch versions)."""

        def __init__(self, d, heads, cross=False):
            super().__init__()
            self.heads = heads
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.proj = nn.Linear(d, d)
            self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
            self.cross = cross
            if cross:
                self.nc, self.nm = nn.LayerNorm(d), nn.LayerNorm(d)
                self.q, self.kv, self.cproj = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

        def attend(self, q, k, v, pad):
            b, lq, d = q.shape
            h = self.heads
            q = q.view(b, lq, h, d // h).transpose(1, 2)
            k = k.view(b, k.shape[1], h, d // h).transpose(1, 2)
            v = v.view(b, v.shape[1], h, d // h).transpose(1, 2)
            att = q @ k.transpose(-1, -2) / math.sqrt(d // h)
            if pad is not None:
                att = att.masked_fill(pad[:, None, None, :], -1e9)
            return (att.softmax(-1) @ v).transpose(1, 2).reshape(b, lq, d)

        def forward(self, x, pad=None, memory=None):
            q, k, v = self.qkv(self.n1(x)).chunk(3, -1)
            x = x + self.proj(self.attend(q, k, v, pad))
            if self.cross:
                m = self.nm(memory)
                k, v = self.kv(m).chunk(2, -1)
                x = x + self.cproj(self.attend(self.q(self.nc(x)), k, v, None))
            return x + self.ff(self.n2(x))

    def pool(h, pad):
        w = (~pad).float().unsqueeze(-1)
        return (h * w).sum(1) / w.sum(1).clamp(min=1.0)

    class Dynamics(nn.Module):
        def __init__(self, d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"]):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(STATE + ACT + FIXED, d), nn.GELU(), nn.Linear(d, d))
            self.pos = nn.Parameter(torch.randn(L, d) * 0.02)
            self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
            self.norm = nn.LayerNorm(d)
            self.delta = nn.Linear(d, STATE)
            nn.init.zeros_(self.delta.weight)
            nn.init.zeros_(self.delta.bias)
            self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

        def forward(self, s, a, fixed, pad):
            x = self.inp(torch.cat([s, a, fixed], -1)) + self.pos
            for block in self.blocks:
                x = block(x, pad)
            h = self.norm(x)
            o = self.out(pool(h, pad))
            return self.delta(h), o[:, 0], o[:, 1]

    class Rest(nn.Module):
        def __init__(self, d=cfg["d"], layers=max(2, cfg["layers"] - 1), heads=cfg["heads"]):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(STATE + FIXED + 1, d), nn.GELU(), nn.Linear(d, d))
            self.pos = nn.Parameter(torch.randn(L, d) * 0.02)
            self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
            self.norm = nn.LayerNorm(d)
            self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

        def forward(self, s, fixed, pad, left):
            tau = left.view(-1, 1, 1).expand(s.shape[0], s.shape[1], 1)
            x = self.inp(torch.cat([s, fixed, tau], -1)) + self.pos
            for block in self.blocks:
                x = block(x, pad)
            return self.out(pool(self.norm(x), pad))[:, 0]

    class BodyHead(nn.Module):
        def __init__(self, n_tokens=11, zdim=32, d=cfg["body_d"], layers=3, heads=cfg["heads"]):
            super().__init__()
            self.n_tokens, self.zdim = n_tokens, zdim
            self.zin = nn.Linear(zdim, d)
            self.zpos = nn.Parameter(torch.randn(n_tokens, d) * 0.02)
            self.zblocks = nn.ModuleList([Block(d, heads) for _ in range(2)])
            self.query = nn.Parameter(torch.randn(L, d) * 0.02)
            self.blocks = nn.ModuleList([Block(d, heads, cross=True) for _ in range(layers)])
            self.norm = nn.LayerNorm(d)
            self.out = nn.Linear(d, FIXED + STATE + 1)

        def forward(self, z):
            t = self.zin(z.view(-1, self.n_tokens, self.zdim)) + self.zpos
            for block in self.zblocks:
                t = block(t)
            q = self.query.unsqueeze(0).expand(z.shape[0], -1, -1)
            for block in self.blocks:
                q = block(q, None, t)
            o = self.out(self.norm(q))
            return o[..., :FIXED], o[..., FIXED:FIXED + STATE], o[..., -1]

    return Dynamics, Rest, BodyHead


# ----------------------------------------------------------------------------- model bundle

class World(object):
    def __init__(self, L, cfg, device):
        Dynamics, Rest, BodyHead = build_networks(L, cfg)
        self.cfg, self.L, self.device = cfg, L, device
        self.members = [Dynamics().to(device) for _ in range(cfg["ensemble"])]
        self.rest = Rest().to(device)
        self.body = BodyHead().to(device)
        self.scales = None

    def state_dict(self):
        return {"cfg": self.cfg, "L": self.L, "members": [m.state_dict() for m in self.members],
                "rest": self.rest.state_dict(), "body": self.body.state_dict(),
                "scales": {k: v.detach().cpu() for k, v in self.scales.items()}}

    @classmethod
    def load(cls, path, device):
        import torch
        saved = torch.load(str(path), map_location=device)
        world = cls(saved["L"], saved["cfg"], device)
        for m, sd in zip(world.members, saved["members"]):
            m.load_state_dict(sd)
        world.rest.load_state_dict(saved["rest"])
        world.body.load_state_dict(saved["body"])
        world.scales = {k: v.to(device) for k, v in saved["scales"].items()}
        for net in world.members + [world.rest, world.body]:
            net.eval()
        return world

    def step(self, s, a, fixed, pad, pad_state, members=None):
        """Ensemble-mean next state, reward, fall probability, and the spread of predicted rewards."""
        import torch
        members = members or self.members
        deltas, rewards, falls = [], [], []
        for m in members:
            d, r, f = m(s, a, fixed, pad)
            deltas.append(d)
            rewards.append(r)
            falls.append(f)
        delta = torch.stack(deltas).mean(0)
        r = torch.stack(rewards) * self.scales["reward"]
        nxt = s + self.scales["one"] * delta
        nxt = torch.where(pad.unsqueeze(-1), pad_state.expand_as(nxt), nxt)
        p = torch.sigmoid(torch.stack(falls).mean(0))
        return nxt, r.mean(0), p, r.std(0) if len(members) > 1 else torch.zeros_like(r[0])


# ----------------------------------------------------------------------------- policy

def load_policy(folder, device):
    import torch
    policy = read_json(Path(folder) / "policy.json")
    from metamorph.config import cfg
    cfg.merge_from_file(str(policy["config"]))
    cfg.DEVICE = str(device)
    ac, _ = torch.load(str(policy["snapshot"]), map_location=device, weights_only=False)
    ac.to(device)
    ac.eval()
    for p in ac.parameters():
        p.requires_grad_(False)
    return ac


def imagine(world, data, policy, fixed, s0, pad, padf, act_pad, edges, horizon, noise, seed, grad=False):
    """Estimated T-step window return for each body (mean over `noise` action-noise draws)."""
    import torch
    n0 = fixed.shape[0]
    rep = lambda x: x.repeat_interleave(noise, 0)
    fixed, s0, pad, padf, act_pad, edges = map(rep, (fixed, s0, pad, padf, act_pad, edges))
    n, L = fixed.shape[0], data.L
    gen = torch.Generator(device="cpu").manual_seed(seed)
    std = torch.exp(policy.log_std).reshape(1, -1)
    s, total, spread = s0, torch.zeros(n, device=fixed.device), torch.zeros(n, device=fixed.device)
    context = torch.enable_grad() if grad else torch.no_grad()
    with context:
        for t in range(horizon):
            obs = {"proprioceptive": data.assemble(s, fixed), "obs_padding_mask": padf,
                   "act_padding_mask": act_pad, "edges": edges}
            _, pi, _, _ = policy(obs, num_samples=n)
            eps = torch.randn(n, pi.loc.shape[1], generator=gen).to(fixed.device)
            a = (pi.loc + std * eps).clamp(-1, 1).view(n, L, ACT)
            nxt, r, p, sd = world.step(s, a, fixed, pad, data.pad_state)
            total = total + r
            spread = spread + sd
            p = p.view(n, 1, 1)
            s = (1 - p) * nxt + p * s0  # a fall restarts the episode inside the window
        if horizon < data.T:
            left = torch.full((n,), (data.T - horizon) / data.T, device=fixed.device)
            total = total + world.rest(s, fixed, pad, left) * world.scales["rest"]
    return total.view(n0, noise).mean(1), spread.view(n0, noise).mean(1)


def in_chunks(n, size):
    for start in range(0, n, size):
        yield slice(start, min(n, start + size))


# ----------------------------------------------------------------------------- train

def window_loss(member, data, idx, K, B, scales, gen_device):
    import torch
    import torch.nn.functional as F
    dev = data.dyn.device
    b = torch.as_tensor(idx, device=dev)[torch.randint(len(idx), (B,), device=dev)]
    t0 = torch.randint(0, data.T - K + 1, (B,), device=dev)
    tt = t0[:, None] + torch.arange(K + 1, device=dev)[None]
    S = data.dyn[b[:, None], tt]
    A = data.action[b[:, None], tt[:, :K]]
    R = data.reward[b[:, None], tt[:, :K]]
    D = data.done[b[:, None], tt[:, :K]]
    fixed, pad = data.fixed[b], data.pad[b]
    real = (~pad).float().unsqueeze(-1)
    alive = torch.cumprod(torch.cat([torch.ones(B, 1, device=dev), (~D[:, :-1]).float()], 1), 1)
    s = S[:, 0]
    ls = lr = ld = 0.0
    ns = nr = 0.0
    for j in range(K):
        delta, r, f = member(s, A[:, j], fixed, pad)
        nxt = s + scales["one"] * delta
        nxt = torch.where(pad.unsqueeze(-1), data.pad_state.expand_as(nxt), nxt)
        ok = (alive[:, j] * (~D[:, j]).float()).view(B, 1, 1)
        err = (((nxt - S[:, j + 1]) / scales["k"]) ** 2 * real * ok).sum()
        ls = ls + err
        ns = ns + (real * ok).sum() * STATE
        lr = lr + (((r - R[:, j] / scales["reward"]) ** 2) * alive[:, j]).sum()
        ld = ld + (F.binary_cross_entropy_with_logits(f, D[:, j].float(), reduction="none") * alive[:, j]).sum()
        nr = nr + alive[:, j].sum()
        s = nxt
    return ls / ns.clamp(min=1.0), lr / max(float(nr), 1.0), ld / max(float(nr), 1.0)


def body_loss(body, data, idx, B, dev):
    import torch
    import torch.nn.functional as F
    b = torch.as_tensor(idx, device=dev)[torch.randint(len(idx), (B,), device=dev)]
    fixed, s0, real = body(data.z[b])
    mask = (~data.pad[b]).float().unsqueeze(-1)
    lf = (((fixed - data.fixed[b]) ** 2) * mask).sum() / (mask.sum() * FIXED)
    l0 = (((s0 - data.dyn[b, 0]) ** 2) * mask).sum() / (mask.sum() * STATE)
    lp = F.binary_cross_entropy_with_logits(real, (~data.pad[b]).float())
    return lf, l0, lp


def rest_loss(rest, data, idx, B, scales):
    import torch
    dev = data.dyn.device
    b = torch.as_tensor(idx, device=dev)[torch.randint(len(idx), (B,), device=dev)]
    t = torch.randint(0, data.T, (B,), device=dev)
    togo = torch.flip(torch.cumsum(torch.flip(data.reward[b], [1]), 1), [1])  # reward from step t to the end
    target = togo[torch.arange(B, device=dev), t] / scales["rest"]
    left = (data.T - t).float() / data.T
    pred = rest(data.dyn[b, t], data.fixed[b], data.pad[b], left)
    return ((pred - target) ** 2).mean()


def train(args):
    import torch
    folder = args.folder.resolve(strict=True)
    out = folder / args.name
    out.mkdir(exist_ok=True)
    logf = out / "train.log"
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    t_start = time.time()
    data = Data(folder, dev, extra=[Path(e).resolve(strict=True) for e in args.extra])
    train_idx, val_idx, held_idx = data.split(args.heldout, args.val_share, args.seed)
    log(logf, "bodies: {} train, {} val, {} held out ({}); {} steps each; extra folders {}".format(
        len(train_idx), len(val_idx), len(held_idx), ",".join(args.heldout), data.T, args.extra))
    if args.init:  # continue from a trained model (its sizes and scales)
        world = World.load(Path(args.init).resolve(strict=True), dev)
        for net in world.members + [world.rest, world.body]:
            net.train()
        log(logf, "starting from {}".format(args.init))
    else:
        cfg = {"d": args.d, "layers": args.layers, "heads": args.heads, "body_d": args.body_d,
               "ensemble": args.ensemble, "K": args.K}
        world = World(data.L, cfg, dev)
        world.scales = change_scales(data, train_idx, args.K)
    log(logf, "state change scales (one step) median {:.4f}; reward sd {:.3f}; window sd {:.1f}".format(
        float(world.scales["one"].median()), float(world.scales["reward"]), float(world.scales["rest"])))

    # BodyHead: z -> fixed entries, reset state, limb slots
    zt = np.array([i for i in train_idx if data.has_z[i]])
    zv = np.array([i for i in np.concatenate([val_idx, held_idx]) if data.has_z[i]])
    if len(zt):
        opt = torch.optim.AdamW(world.body.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.body_steps)
        for step in range(1, args.body_steps + 1):
            lf, l0, lp = body_loss(world.body, data, zt, args.batch, dev)
            loss = lf + l0 + 0.1 * lp
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if step % args.log_every == 0 or step == args.body_steps:
                with torch.no_grad():
                    vf, v0, vp = body_loss(world.body, data, zv, min(1024, max(1, len(zv))), dev) if len(zv) else (lf, l0, lp)
                log(logf, "body {}: train fixed {:.4f} reset {:.4f} slots {:.4f} | held fixed {:.4f} reset {:.4f} slots {:.4f}".format(
                    step, float(lf), float(l0), float(lp), float(vf), float(v0), float(vp)))
    world.body.eval()

    # Rest head
    opt = torch.optim.AdamW(world.rest.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.rest_steps)
    for step in range(1, args.rest_steps + 1):
        loss = rest_loss(world.rest, data, train_idx, args.batch, world.scales)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % args.log_every == 0 or step == args.rest_steps:
            with torch.no_grad():
                v = rest_loss(world.rest, data, val_idx, 1024, world.scales) if len(val_idx) else loss
            log(logf, "rest {}: train {:.4f} val {:.4f} (units of window sd squared)".format(step, float(loss), float(v)))
    world.rest.eval()

    # Dynamics ensemble
    params = [p for m in world.members for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    for step in range(1, args.steps + 1):
        total, parts = 0.0, np.zeros(3)
        for member in world.members:
            ls, lr_, ld = window_loss(member, data, train_idx, args.K, args.batch, world.scales, dev)
            total = total + ls + lr_ + 0.1 * ld
            parts += [float(ls), float(lr_), float(ld)]
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0 or step == args.steps:
            with torch.no_grad():
                v = np.zeros(3)
                for member in world.members:
                    v += [float(x) for x in window_loss(member, data, val_idx if len(val_idx) else train_idx,
                                                         args.K, 512, world.scales, dev)]
            parts /= len(world.members)
            v /= len(world.members)
            log(logf, "dyn {}: train state {:.4f} reward {:.4f} fall {:.4f} | val {:.4f} {:.4f} {:.4f} | {:.0f} min".format(
                step, parts[0], parts[1], parts[2], v[0], v[1], v[2], (time.time() - t_start) / 60))
        if step % args.save_every == 0 or step == args.steps:
            torch.save(world.state_dict(), str(out / "wm.pt"))
    json.dump({"train": [data.uid[i] for i in train_idx], "val": [data.uid[i] for i in val_idx],
               "heldout": [data.uid[i] for i in held_idx]}, open(str(out / "split.json"), "w"))
    log(logf, "saved {}".format(out / "wm.pt"))


# ----------------------------------------------------------------------------- evaluate

def evaluate(args):
    import torch
    folder = args.folder.resolve(strict=True)
    out = folder / args.name
    dev = torch.device(args.device)
    data = Data(folder, dev)
    world = World.load(out / "wm.pt", dev)
    split = read_json(out / "split.json")
    index = {u: i for i, u in enumerate(data.uid)}
    groups = {name: np.array([index[u] for u in split[name] if u in index]) for name in ("val", "heldout")}
    policy = load_policy(folder, dev)
    rng = np.random.default_rng(args.seed)
    report = {"wm": str(out / "wm.pt"), "groups": {k: int(len(v)) for k, v in groups.items()}}

    # 1. open-loop prediction error on logged actions, relative to holding the state
    horizons = [1, 2, 4, 8, 16, 32]
    H = max(h for h in horizons if h < data.T)
    for name, idx in groups.items():
        if not len(idx):
            continue
        b = torch.as_tensor(rng.choice(idx, size=min(2048, len(idx))), device=dev)
        t0 = torch.as_tensor(rng.integers(0, data.T - H + 1, size=len(b)), device=dev)
        tt = t0[:, None] + torch.arange(H + 1, device=dev)[None]
        S, A, D = data.dyn[b[:, None], tt], data.action[b[:, None], tt[:, :H]], data.done[b[:, None], tt[:, :H]]
        fixed, pad = data.fixed[b], data.pad[b]
        real = (~pad).float().unsqueeze(-1)
        alive = torch.cumprod((~D).float(), 1)
        rows = {}
        with torch.no_grad():
            s = S[:, 0]
            for j in range(H):
                s, _, _, _ = world.step(s, A[:, j], fixed, pad, data.pad_state)
                if j + 1 in horizons:
                    ok = alive[:, j].view(-1, 1, 1) * real
                    err = (((s - S[:, j + 1]) ** 2) * ok).sum((0, 1)) / ok.sum((0, 1)).clamp(min=1)
                    hold = (((S[:, 0] - S[:, j + 1]) ** 2) * ok).sum((0, 1)) / ok.sum((0, 1)).clamp(min=1)
                    rows[str(j + 1)] = {"mse": float(err.mean()), "hold_mse": float(hold.mean()),
                                        "ratio": float(err.sum() / hold.sum().clamp(min=1e-9)),
                                        "windows": int(alive[:, j].sum())}
        report.setdefault("prediction", {})[name] = rows

    # 2. estimators against real window returns
    for name, idx in groups.items():
        if not len(idx):
            continue
        res = defaultdict(list)
        for sl in in_chunks(len(idx), args.chunk):
            b = torch.as_tensor(idx[sl], device=dev)
            args_true = (data.fixed[b], data.dyn[b, 0], data.pad[b], data.padf[b], data.act_pad[b], data.edges[b])
            with torch.no_grad():
                zf, z0, _ = world.body(data.z[b])
                zf = torch.where(data.pad[b].unsqueeze(-1), data.pad_fixed.expand_as(zf), zf)
                z0 = torch.where(data.pad[b].unsqueeze(-1), data.pad_state.expand_as(z0), z0)
            args_z = (zf, z0) + args_true[2:]
            for mode, inputs in (("true", args_true), ("z", args_z)):
                for horizon in (0, 32, data.T):
                    if horizon > data.T:
                        continue
                    key = "{}_H{}".format(mode, horizon)
                    est, sd = imagine(world, data, policy, *inputs, horizon=horizon, noise=args.noise, seed=args.seed)
                    res[key].append(est.cpu().numpy())
                    res[key + "_spread"].append(sd.cpu().numpy())
        real = data.real[idx]
        has_z = data.has_z[idx]
        table = {"bodies": int(len(idx)), "with_z": int(has_z.sum()), "real_mean": float(real.mean()),
                 "real_sd": float(real.std()), "real_replicates_mean": float(data.real_n[idx].mean())}
        for key, parts in res.items():
            if key.endswith("_spread"):
                continue
            est = np.concatenate(parts)
            use = has_z if key.startswith("z_") else np.ones(len(idx), bool)
            table[key] = {"spearman": spearman(est[use], real[use]), "mean": float(est[use].mean()),
                          "bias": float((est[use] - real[use]).mean()),
                          "reward_spread_mean": float(np.concatenate(res[key + "_spread"])[use].mean())}
            # picking the top tenth by the estimate: mean real return of the picks vs all
            k = max(1, int(0.1 * use.sum()))
            order = np.argsort(-est[use])
            table[key]["top10_real_gain"] = float(real[use][order[:k]].mean() - real[use].mean())
        k = max(1, int(0.1 * len(idx)))
        table["oracle_top10_gain"] = float(np.sort(real)[::-1][:k].mean() - real.mean())
        if name == "heldout":
            single = data.window[idx]
            table["one_rollout_vs_rest_spearman"] = spearman(single, real)
        report.setdefault("estimators", {})[name] = table
    text = json.dumps(report, indent=1)
    (out / "report.json").write_text(text + "\n")
    print(text)


# ----------------------------------------------------------------------------- ztest

def ztest(args):
    import torch
    from latent_bodies import Builder, LatentCodec, BodyError, tokens_to_spec
    import wm_data
    folder = args.folder.resolve(strict=True)
    out = folder / args.name / args.ztest_name
    walkers = out / "walkers"
    for sub in ("xml", "unimal_init", "tmp_samples"):
        (walkers / sub).mkdir(parents=True, exist_ok=True)
    if not (walkers / "tmp_samples" / "xml").exists():
        (walkers / "tmp_samples" / "xml").symlink_to("../xml")
    dev = torch.device(args.device)
    manifest = read_rows(folder / "manifest.jsonl")
    by_uid = {e["uid"]: e for e in manifest}
    rng = np.random.default_rng(args.seed)
    if args.bases:
        bases = args.bases
    else:
        pilots = [e["uid"] for e in manifest if e["uid"].startswith("lat__pilot__") and e.get("sigma") == 0.0]
        cma = sorted([e for e in manifest if e["source"] == "lat" and e.get("sigma") == 0.0 and "cma_" in e["uid"]
                      and e.get("label") is not None], key=lambda e: -e["label"])[:args.cma_bases]
        tests = [e["uid"] for e in manifest if e["source"] == "test"]
        tests = list(rng.choice(tests, size=min(args.test_bases, len(tests)), replace=False)) if tests else []
        bases = pilots + [e["uid"] for e in cma] + tests
    data = Data(folder, dev, uids=set(bases))
    bases = [u for u in bases if u in data.uid and data.has_z[data.uid.index(u)]]
    world = World.load(folder / args.name / "wm.pt", dev)
    policy = load_policy(folder, dev)
    policy_info = read_json(folder / "policy.json")
    codec = LatentCodec(Path(policy_info["vae"]).resolve(strict=True), "cpu")
    builder = Builder()
    scale = torch.as_tensor(data.z_scale, device=dev)
    log_path = out / "ztest.log"
    log(log_path, "bases: {}".format(bases))

    def estimator(i, u, horizon, grad):
        """Estimate at normalised latents u (n, 352) for base i, BodyHead anchored at the base."""
        n = u.shape[0]
        e = lambda x: x[i:i + 1].expand(n, *x.shape[1:])
        with torch.no_grad():
            f_base, s_base, _ = world.body(data.z[i:i + 1])
        f, s0, _ = world.body(u)
        fixed = e(data.fixed) + f - f_base
        reset = e(data.dyn[:, 0]) + s0 - s_base
        pad = e(data.pad)
        fixed = torch.where(pad.unsqueeze(-1), data.pad_fixed.expand_as(fixed), fixed)
        reset = torch.where(pad.unsqueeze(-1), data.pad_state.expand_as(reset), reset)
        return imagine(world, data, policy, fixed, reset, pad, e(data.padf), e(data.act_pad), e(data.edges),
                       horizon=horizon, noise=args.noise, seed=args.seed, grad=grad)[0]

    candidates, bodies = [], []
    for i, uid in enumerate(data.uid):
        if uid not in bases:
            continue
        z0 = data.z[i:i + 1]
        base_key = wm_data.body_key(codec, Path(by_uid[uid]["pkl"]).read_bytes())
        dirs = {}
        for horizon in args.horizons:
            u = z0.clone().requires_grad_(True)
            j = estimator(i, u, horizon, grad=True).mean()
            (g,) = torch.autograd.grad(j, u)
            g = g[0]
            unit = g / g.pow(2).mean().sqrt().clamp(min=1e-12)
            dirs["H{}_grad".format(horizon)] = unit
            dirs["H{}_neg".format(horizon)] = -unit
            log(log_path, "{} H{}: estimate {:.1f}, gradient rms {:.3g}".format(uid, horizon, float(j), float(g.pow(2).mean().sqrt())))
        for r in range(args.random_dirs):
            v = torch.as_tensor(rng.standard_normal(z0.shape[1]), dtype=torch.float32, device=dev)
            dirs["rand{}".format(r)] = v / v.pow(2).mean().sqrt()
        names, zs = [], []
        for dname, d in dirs.items():
            for eta in args.etas:
                names.append((dname, eta))
                zs.append(z0[0] + eta * d)
        u = torch.stack(zs)
        predicted = {}
        for horizon in args.horizons:
            with torch.no_grad():
                base_est = float(estimator(i, z0, horizon, grad=False)[0])
                est = estimator(i, u, horizon, grad=False).cpu().numpy()
            predicted[horizon] = (base_est, est)
        codes = (u * scale).detach().cpu().numpy()
        tokens = codec.decode(codes)
        bodies.append({"uid": "base__{}".format(uid), "xml": by_uid[uid]["xml"], "pkl": by_uid[uid]["pkl"]})
        for k, ((dname, eta), tok) in enumerate(zip(names, tokens)):
            row = {"base": uid, "direction": dname, "eta": eta,
                   "predicted": {str(h): float(predicted[h][1][k] - predicted[h][0]) for h in args.horizons}}
            cid = "c__{}__{}__{}".format(uid, dname, eta)
            try:
                body = builder.build(tokens_to_spec(tok, builder.joint_angles), cid, repair=True)
            except BodyError as error:
                row["decoded"] = "invalid: " + str(error)[:60]
                candidates.append(row)
                continue
            except Exception as error:
                row["decoded"] = "invalid: {}".format(type(error).__name__)
                candidates.append(row)
                continue
            key = wm_data.body_key(codec, body["pkl"])
            if key == base_key:
                row["decoded"] = "same as base"
                candidates.append(row)
                continue
            row["decoded"] = "new"
            row["uid"] = cid
            xml, pkl = walkers / "xml" / (cid + ".xml"), walkers / "unimal_init" / (cid + ".pkl")
            xml.write_bytes(body["xml"])
            pkl.write_bytes(body["pkl"])
            bodies.append({"uid": cid, "xml": str(xml.resolve()), "pkl": str(pkl.resolve())})
            candidates.append(row)
    seen = {}
    for b in bodies:  # the same decoded body under several names is simulated once
        seen.setdefault(b["uid"], b)
    rows = []
    for b in seen.values():
        for r in range(args.replicates):
            rows.append({"uid": "{}~{}".format(b["uid"], r), "source": "ztest", "name": b["uid"],
                         "xml": b["xml"], "pkl": b["pkl"]})
    for row in rows:
        for sub, key, ext in (("xml", "xml", ".xml"), ("unimal_init", "pkl", ".pkl")):
            link = walkers / sub / (row["uid"] + ext)
            if not link.exists() and not link.is_symlink():
                link.symlink_to(row[key])
    with open(str(out / "manifest.jsonl"), "w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    (out / "policy.json").write_text(json.dumps(policy_info) + "\n")
    with open(str(out / "candidates.jsonl"), "w") as stream:
        for row in candidates:
            stream.write(json.dumps(row) + "\n")
    counts = defaultdict(int)
    for row in candidates:
        counts[row["decoded"].split(":")[0]] += 1
    log(log_path, "candidates: {}; simulating {} bodies x {} replicates".format(dict(counts), len(seen), args.replicates))
    del data
    torch.cuda.empty_cache() if dev.type == "cuda" else None
    if not args.no_sim:
        subprocess.run([sys.executable, str(HERE / "wm_data.py"), "collect", "--out", str(out), "--batch",
                        str(args.batch_envs), "--steps", str(args.steps), "--device", str(dev), "--seed",
                        str(args.seed + 7)], check=True)
        summarize_ztest(out, args.horizons)


def summarize_ztest(out, horizons):
    real = defaultdict(list)
    for path in sorted((out / "shards").glob("shard_?????.npz")):
        shard = np.load(str(path))
        for uid, w in zip(shard["uid"], shard["reward"].sum(1)):
            real[str(uid).rsplit("~", 1)[0]].append(float(w))
    rows = read_rows(out / "candidates.jsonl")
    table = defaultdict(lambda: defaultdict(list))
    for row in rows:
        base = real.get("base__" + row["base"])
        if not base:
            continue
        if row["decoded"] == "same as base":
            gain = 0.0
        elif row["decoded"] == "new" and real.get(row["uid"]):
            gain = float(np.mean(real[row["uid"]]) - np.mean(base))
        else:
            continue
        row["real_gain"] = gain
        kind = "rand" if row["direction"].startswith("rand") else row["direction"].split("_", 1)[1]
        group = row["direction"].split("_")[0] if kind != "rand" else "rand"
        table[(group, kind, row["eta"])]["gain"].append(gain)
        table[(group, kind, row["eta"])]["new"].append(row["decoded"] == "new")
        for h in horizons:
            table[(group, kind, row["eta"])]["pred_H{}".format(h)].append(row["predicted"][str(h)])
    summary = {"bases": {b[6:]: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "n": len(v)}
                         for b, v in real.items() if b.startswith("base__")}, "by_direction": []}
    for (group, kind, eta), v in sorted(table.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
        entry = {"estimator": group, "direction": kind, "eta": eta, "n": len(v["gain"]),
                 "decoded_new": int(np.sum(v["new"])), "real_gain_mean": float(np.mean(v["gain"]))}
        for h in horizons:
            entry["predicted_gain_H{}".format(h)] = float(np.mean(v["pred_H{}".format(h)]))
        summary["by_direction"].append(entry)
    # grad beats neg on how many (base, eta) pairs, for each estimator
    paired = defaultdict(dict)
    for row in rows:
        if "real_gain" in row and not row["direction"].startswith("rand"):
            group, kind = row["direction"].split("_", 1)
            paired[(group, row["base"], row["eta"])][kind] = row["real_gain"]
    wins = defaultdict(lambda: [0, 0])
    for (group, _, eta), v in paired.items():
        if "grad" in v and "neg" in v and v["grad"] != v["neg"]:
            wins[(group, eta)][0] += v["grad"] > v["neg"]
            wins[(group, eta)][1] += 1
    summary["grad_beats_neg"] = {"{} eta {}".format(g, e): "{}/{}".format(w[0], w[1]) for (g, e), w in sorted(wins.items())}
    with open(str(out / "candidates_scored.jsonl"), "w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    text = json.dumps(summary, indent=1)
    (out / "summary.json").write_text(text + "\n")
    print(text)


# ----------------------------------------------------------------------------- latents

def latents(args):
    """VAE latents of a folder's bodies (a ztest folder, say), so that it can join the training."""
    from latent_bodies import LatentCodec
    import wm_data
    folder = args.folder.resolve(strict=True)
    main_folder = args.scale_from.resolve(strict=True)
    policy = read_json(main_folder / "policy.json")
    codec = LatentCodec(Path(policy["vae"]).resolve(strict=True), args.device)
    manifest = read_rows(folder / "manifest.jsonl")
    z = wm_data.encode_all(codec, manifest)
    has = ~np.isnan(z).any(axis=1)
    scale = np.load(str(main_folder / "latents.npz"))["scale"]
    np.savez(str(folder / "latents.npz"), uid=np.array([e["uid"] for e in manifest]), z=np.nan_to_num(z),
             has_z=has, scale=scale)
    print("latents: {} of {} bodies encoded -> {}".format(int(has.sum()), len(manifest), folder / "latents.npz"))


# ----------------------------------------------------------------------------- scorer for latent_search

class WorldScorer(object):
    """Scores candidate bodies from their first observation (all of the environment's observation
    keys) with a trained world model: the H-step estimator of the T-step window return."""

    def __init__(self, folder, name, device, horizon=32, noise=4, seed=0, policy=None):
        """policy: the frozen policy, already loaded (loading it here would merge its config again,
        undoing a caller's environment settings)."""
        import torch
        folder = Path(folder).resolve(strict=True)
        self.device = torch.device(device)
        self.layout = Layout(folder, self.device)
        self.world = World.load(folder / name / "wm.pt", self.device)
        self.policy = policy if policy is not None else load_policy(folder, self.device)
        self.horizon, self.noise, self.seed = horizon, noise, seed
        self.torch = torch

    def score(self, obs, chunk=512):
        """obs: numpy arrays proprioceptive, obs_padding_mask, act_padding_mask, edges (n rows).
        Returns (estimate, ensemble spread of the imagined rewards), both (n,)."""
        torch = self.torch
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.device)
        n = len(obs["proprioceptive"])
        est, spread = np.zeros(n), np.zeros(n)
        for sl in in_chunks(n, chunk):
            prop = t(obs["proprioceptive"][sl])
            fixed, s0 = self.layout.split_obs(prop)
            padf = t(obs["obs_padding_mask"][sl])
            e, sd = imagine(self.world, self.layout, self.policy, fixed, s0, padf > 0.5, padf,
                            t(obs["act_padding_mask"][sl]), t(obs["edges"][sl]),
                            horizon=self.horizon, noise=self.noise, seed=self.seed)
            est[sl], spread[sl] = e.cpu().numpy(), sd.cpu().numpy()
        return est, spread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--folder", type=Path, required=True, help="wm_data.py output folder")
    p.add_argument("--name", default="wm", help="subfolder of FOLDER for the model and its logs")
    p.add_argument("--extra", nargs="*", default=[], help="more folders in the same format (with latents.npz)")
    p.add_argument("--init", help="start from this wm.pt (its sizes and scales)")
    p.add_argument("--heldout", nargs="+", default=["test", "testvar"])
    p.add_argument("--val-share", type=float, default=0.03)
    p.add_argument("--ensemble", type=int, default=5)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--body-d", type=int, default=192)
    p.add_argument("--K", type=int, default=8, help="steps of each training window")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--steps", type=int, default=20000, help="ensemble updates")
    p.add_argument("--body-steps", type=int, default=6000)
    p.add_argument("--rest-steps", type=int, default=6000)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("evaluate")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--name", default="wm")
    p.add_argument("--noise", type=int, default=4, help="action-noise draws per body")
    p.add_argument("--chunk", type=int, default=512, help="bodies imagined at once")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("ztest")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--name", default="wm")
    p.add_argument("--ztest-name", default="ztest")
    p.add_argument("--bases", nargs="*")
    p.add_argument("--cma-bases", type=int, default=6)
    p.add_argument("--test-bases", type=int, default=6)
    p.add_argument("--horizons", type=int, nargs="+", default=[32, 200])
    p.add_argument("--etas", type=float, nargs="+", default=[0.1, 0.25, 0.5],
                   help="RMS step in units of the reference codes' spread")
    p.add_argument("--random-dirs", type=int, default=3)
    p.add_argument("--noise", type=int, default=8)
    p.add_argument("--replicates", type=int, default=8)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-envs", type=int, default=48)
    p.add_argument("--no-sim", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("latents")
    p.add_argument("--folder", type=Path, required=True, help="a folder with manifest.jsonl (a ztest folder, say)")
    p.add_argument("--scale-from", type=Path, required=True, help="the wm_data.py folder (VAE and latent scale)")
    p.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    {"train": train, "evaluate": evaluate, "ztest": ztest, "latents": latents}[args.command](args)


if __name__ == "__main__":
    main()
