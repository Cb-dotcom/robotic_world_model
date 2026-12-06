#!/usr/bin/env python3
"""T20 (#20, decision 2026-12-06 09:36): imagination penalty traces and the donor penalty. NumPy only (no torch).

Reset types (BaseEnv.reset_type): 0 initial (prepare_imagination), 1 history (a sampled history; warm GRU memory in
the _warm modes), 2 startup (a recorded physical reset state with zero memory, A4 D6).

TraceWriter     per imagination step, for the first n envs: own disagreement u (the value the lambda penalty
                multiplies), episode age (steps since the env's reset, before this step), reset type, the penalty
                signal used (pen) and the donor env (-1 = none). One compressed npz per PPO iteration.
read_traces / episodes   read them back; cut each env's column into episodes (age 0 starts one; the last one is
                right-censored).
DonorBank / DonorSampler the donor penalty. At age 0 a recipient env gets a donor episode of the same reset type,
                started in the same training block (start step // block_steps; the recipient's own start block), from
                another env. At age t it receives the donor's own disagreement at age t. When the donor episode has
                ended (length <= t), a new donor of the same type and block that is alive at age t is drawn (splice).
                So the donor value at age t is a uniform draw among bank episodes alive at age t: reset type, episode
                age and training stage match by construction; the recipient's own state does not enter.
PenaltyHook     what BaseEnv calls each step (BaseEnv.penalty_hook): records, and returns the donor values, or None
                (None = BaseEnv keeps its own disagreement tensor unchanged, so recording cannot change the
                lambda 1 / lambda 0 arms).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

RESET_TYPES = {0: "initial", 1: "history", 2: "startup"}
FIELDS = dict(u=np.float32, age=np.int16, rtype=np.int8, pen=np.float32, donor_env=np.int32)


class TraceWriter:
    def __init__(self, out, n_envs, steps_per_iteration, meta=None):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=False)            # a fresh folder only
        self.n, self.S, self.it, self.step = int(n_envs), int(steps_per_iteration), 0, 0
        self.buf = {k: [] for k in FIELDS}
        (self.out / "meta.json").write_text(json.dumps(dict(meta or {}, n_envs=self.n, steps_per_iteration=self.S,
                                                            fields={k: np.dtype(v).name for k, v in FIELDS.items()}),
                                                       indent=1, sort_keys=True))

    def add(self, step, extra=None, **cols):
        if int(step) != self.step:
            raise ValueError(f"trace step {step} != expected {self.step} (steps must be contiguous from 0)")
        for k, dt in FIELDS.items():
            self.buf[k].append(np.asarray(cols[k])[: self.n].astype(dt))
        self.step += 1
        if len(self.buf["u"]) == self.S:
            np.savez_compressed(self.out / f"it_{self.it:05d}.npz", **{k: np.stack(v) for k, v in self.buf.items()},
                                **{k: np.asarray(v) for k, v in (extra or {}).items()})
            self.buf = {k: [] for k in FIELDS}
            self.it += 1


def read_traces(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    files = sorted(folder.glob("it_*.npz"))
    if not files or [f.name for f in files] != [f"it_{i:05d}.npz" for i in range(len(files))]:
        raise ValueError(f"{folder}: iteration files missing or not contiguous from it_00000")
    parts = {k: [] for k in FIELDS}
    last = {}
    for f in files:
        with np.load(f) as z:
            for k in FIELDS:
                parts[k].append(z[k])
            last = {k: z[k].item() for k in z.files if k not in FIELDS}
    tr = {k: np.concatenate(v) for k, v in parts.items()}
    tr.update(meta=meta, counters=last, iterations=len(files))
    return tr


def trace_digest(folder):
    """sha256 over meta.json and every iteration file (name + bytes), in order."""
    h = hashlib.sha256()
    for f in [Path(folder) / "meta.json"] + sorted(Path(folder).glob("it_*.npz")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def episodes(age, rtype, env_ids=None):
    """age, rtype: [T, n] (step-major). Returns per-episode arrays (env-major order) and the flat index that maps an
    env-major flattening of any [T, n] field onto episode positions: values.T.ravel()[offset[e] + a] = age a of e.
    The first column entry must be age 0 (recording starts with the run); ages must count up by one within an
    episode and the reset type must be constant in it."""
    age = np.asarray(age, np.int64)
    rtype = np.asarray(rtype)
    T, n = age.shape
    env_ids = np.arange(n) if env_ids is None else np.asarray(env_ids)
    A, R = age.T.ravel(), rtype.T.ravel()
    first = np.zeros(T * n, bool)
    first[::T] = True
    start = A == 0
    if not start[first].all():
        raise ValueError("every recorded env must start at age 0")
    cont = ~start
    if not np.all(A[1:][cont[1:]] == A[:-1][cont[1:]] + 1) or (cont & first).any():
        raise ValueError("ages do not count up by one within an episode")
    if not np.all(R[1:][cont[1:]] == R[:-1][cont[1:]]):
        raise ValueError("reset type changes within an episode")
    offset = np.flatnonzero(start)
    ends = np.append(offset[1:], T * n)
    col = offset // T
    ends = np.minimum(ends, (col + 1) * T)
    length = ends - offset
    censored = ends == (col + 1) * T                       # the env's last recorded episode may continue
    return dict(env=env_ids[col], col=col, start=offset - col * T, length=length, censored=censored,
                rtype=R[offset].astype(np.int64), offset=offset)


class DonorBank:
    def __init__(self, ep, values, block_steps):
        self.env, self.length, self.rtype = ep["env"], ep["length"], ep["rtype"]
        self.offset, self.v, self.block_steps = ep["offset"], np.asarray(values, np.float32), int(block_steps)
        blk = ep["start"] // self.block_steps
        self.groups = {}
        for b, r in set(zip(blk.tolist(), self.rtype.tolist())):
            idx = np.flatnonzero((blk == b) & (self.rtype == r))
            idx = idx[np.argsort(-self.length[idx], kind="stable")]
            self.groups[(b, r)] = (idx, -self.length[idx])       # ascending -length: count(len > a) = searchsorted
        self.blocks = np.array(sorted({b for b, _ in self.groups}))

    def _eligible(self, b, r, a):
        g = self.groups.get((b, r))
        if g is None:
            return None, 0
        return g[0], int(np.searchsorted(g[1], -a, side="left"))

    def draw(self, blocks, rtypes, ages, envs, rng, tries=20):
        """One donor episode per recipient: same reset type, alive at the recipient's age (length > age), another
        env, started in the recipient's block; if that block has none, the nearest block that has; if no block has one
        of its type, another type (both flagged as fallback; a type fallback also shows as a type mismatch)."""
        out = np.empty(len(ages), np.int64)
        fb = np.zeros(len(ages), bool)
        if not len(self.blocks):
            raise ValueError("empty donor bank")
        lo, hi = int(self.blocks.min()), int(self.blocks.max())
        types = sorted({r for _, r in self.groups})
        for i, (b, r, a, e) in enumerate(zip(blocks.tolist(), rtypes.tolist(), ages.tolist(), envs.tolist())):
            pick = None
            # the recipient's type first; another type only if none of its type is alive at this age in any block
            for rr in [r] + [t for t in types if t != r]:
                for d in range(max(abs(b - lo), abs(b - hi)) + 1):
                    for bb in ((b,) if d == 0 else (b - d, b + d)):
                        idx, c = self._eligible(bb, rr, a)
                        if c == 0 or (c == 1 and self.env[idx[0]] == e):
                            continue
                        for _ in range(tries):
                            j = idx[rng.integers(c)]
                            if self.env[j] != e:
                                pick = j
                                break
                        if pick is not None:
                            break
                    if pick is not None:
                        break
                if pick is not None:
                    break
            if pick is None:   # nobody alive at this age: the longest episode of another env (the sampler holds its
                # last value and counts the steps as held, i.e. an age mismatch; the check then fails, the run goes on)
                pick = next(j for j in np.argsort(-self.length, kind="stable") if self.env[j] != e)
                fb[i] = True
            else:
                fb[i] = d > 0 or rr != r
            out[i] = pick
        return out, fb


class DonorSampler:
    def __init__(self, bank, n_envs, seed, env_ids=None):
        self.bank, self.rng = bank, np.random.default_rng(seed)
        self.env = np.arange(n_envs) if env_ids is None else np.asarray(env_ids)
        self.cur = np.full(n_envs, -1, np.int64)
        self.cur_fb = np.zeros(n_envs, bool)
        self.counters = dict(steps=0, draws=0, splices=0, fallback_draws=0, fallback_env_steps=0, env_steps=0,
                             held_env_steps=0)

    def step(self, g, age, rtype):
        """g: global imagination step (before this step); age, rtype: [n]. Returns donor values, donor envs, donor
        reset types and the donor ages (equal to age unless the bank has no episode that long; returned so a check can
        verify it)."""
        age = np.asarray(age, np.int64)
        rtype = np.asarray(rtype, np.int64)
        b = self.bank
        alive = (self.cur >= 0) & (b.length[np.maximum(self.cur, 0)] > age)
        need = (age == 0) | ~alive
        if need.any():
            ids = np.flatnonzero(need)
            ep, fb = b.draw((g - age[ids]) // b.block_steps, rtype[ids], age[ids], self.env[ids], self.rng)
            c = self.counters
            c["draws"] += len(ids)
            c["splices"] += int(((age[ids] > 0) & (self.cur[ids] >= 0)).sum())
            c["fallback_draws"] += int(fb.sum())
            self.cur[ids], self.cur_fb[ids] = ep, fb
        cur = self.cur
        self.counters["steps"] += 1
        self.counters["env_steps"] += len(age)
        self.counters["fallback_env_steps"] += int(self.cur_fb.sum())
        donor_age = np.minimum(age, b.length[cur] - 1)
        self.counters["held_env_steps"] += int((donor_age < age).sum())
        return b.v[b.offset[cur] + donor_age], b.env[cur], b.rtype[cur], donor_age


def load_bank(folder, block_iterations):
    tr = read_traces(folder)
    S = int(tr["meta"]["steps_per_iteration"])
    ep = episodes(tr["age"], tr["rtype"])
    return DonorBank(ep, tr["u"].T.ravel(), block_iterations * S), tr["meta"]


class PenaltyHook:
    """BaseEnv.penalty_hook(step, age, rtype, u) -> donor values [n] or None. Numpy in, numpy out."""

    def __init__(self, trace_dir, trace_envs, steps_per_iteration, meta=None, bank_dir=None, block_iterations=10,
                 seed=0):
        self.bank = self.sampler = None
        self.bank_meta = None
        if bank_dir is not None:
            self.bank, self.bank_meta = load_bank(bank_dir, block_iterations)
            if int(self.bank_meta["steps_per_iteration"]) != int(steps_per_iteration):
                raise ValueError("donor bank steps per iteration differ from this run's")
        self.seed = seed
        self.writer = TraceWriter(trace_dir, trace_envs, steps_per_iteration, meta)

    def __call__(self, step, age, rtype, u):
        if self.bank is not None:
            if self.sampler is None:
                self.sampler = DonorSampler(self.bank, len(age), self.seed)
            v, denv, _, _ = self.sampler.step(step, age, rtype)
            self.writer.add(step, extra=self.sampler.counters, u=u, age=age, rtype=rtype, pen=v, donor_env=denv)
            return v
        self.writer.add(step, u=u, age=age, rtype=rtype, pen=u, donor_env=np.full(len(u), -1))
        return None
