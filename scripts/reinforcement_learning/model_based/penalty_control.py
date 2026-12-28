"""Job 4 of orders 17.51 E and 17.57: what an imagined robot pays instead of its own uncertainty (e1_train.py --penalty-source).

own            its own uncertainty, as always (ON; with weight 0 OFF). Only watched: the distance to the start walker is written down
shuffled:FILE  the uncertainty of another imagined robot of the same moment, with the same kind of start (recorded history / recorded reset) and
               an episode age in the same bin (donor_penalty/PROTOCOL.md: 0-9, 10-19, 20-39, 40-79, 80-159, 160-255), drawn again in every step.
               Every robot's value is used exactly once, so the raw mean of an update is the arm's own mean. It is multiplied by ON's mean of the
               same update (FILE = ON's imagination_log.jsonl) divided by the arm's own mean of the update before; the first update has no factor
const:FILE     every robot pays ON's mean of the same update: the size without the noise (17.58)
near:WEIGHT    WEIGHT x squared distance between the walker's mean action and the start walker's in the same state, summed over the 12 joints
It has its own random generator and draws nothing from the trainer's. All is set at _post_imagination_step, the only place where the penalty enters
the reward; nothing else of the environment changes. Needs --record-imagination: its `uncertainty` stays the robot's own, its `penalty_per_step` is
what was paid. One more line per update in penalty_log.jsonl: near_distance (mean squared distance to the start walker), factor, alone (share of
robot-steps without a partner in their group; they pay their own), group_correlation (paid against own value after the mean of each group in each
step is taken out; 0 for const).
"""
import copy
import json
from pathlib import Path

import torch

AGES = (10, 20, 40, 80, 160)                                                    # left edges of the bins after the first


def group(kind, age):
    return kind * (len(AGES) + 1) + torch.bucketize(age, torch.tensor(AGES, device=age.device), right=True)


def partner(kind, age, generator):
    """For each robot another one of the same kind and age bin; every robot is somebody's partner once -> (index, alone)"""
    key = group(kind, age)
    p = torch.randperm(len(key), generator=generator, device=key.device)
    order = p[torch.argsort(key[p], stable=True)]                               # groups one after the other, random inside
    k = key[order]
    n = torch.arange(len(k), device=k.device)
    first = torch.ones_like(k, dtype=torch.bool)
    first[1:] = k[1:] != k[:-1]
    begin = torch.cummax(torch.where(first, n, 0), 0).values
    last = torch.roll(first, -1)                                                # the last of a group takes the first of its group
    last[-1] = True
    out = torch.empty_like(order)
    out[order] = order[torch.where(last, begin, torch.clamp(n + 1, max=len(k) - 1))]
    return out, out == torch.arange(len(out), device=out.device)


class PenaltySource:
    def __init__(self, source, env, alg, recorder, path, seed):
        if recorder is None or env._f1_on():
            raise SystemExit("--penalty-source needs --record-imagination and the standard penalty")
        self.kind, _, value = source.partition(":")
        self.env, self.alg, self.recorder, self.path = env, alg, recorder, path
        self.start = copy.deepcopy(alg.policy).eval()                           # before the first update: the start walker
        self.generator = torch.Generator(device=env.device).manual_seed(int(seed) + 1_000_003)
        self.factor, self.on, self.weight = 1.0, None, None
        if self.kind in ("shuffled", "const"):
            rows = [json.loads(x) for x in Path(value).read_text().splitlines()]
            self.on = {r["iteration"]: r["uncertainty"] for r in rows}
            self.iteration = min(self.on)
            self.on[max(self.on) + 1] = self.on[max(self.on)]                   # asked for only after the last update
        elif self.kind == "near":
            self.weight = float(value)
            if not self.weight > 0:
                raise SystemExit("near: the weight must be above 0")
        elif self.kind != "own" or value:
            raise SystemExit(f"unknown --penalty-source {source}")
        self._zero()
        post, write = env._post_imagination_step, recorder.write

        def _post(*args):
            own = env.epistemic_uncertainty
            paid = env.epistemic_uncertainty = self.paid(own)
            try:
                return post(*args)
            finally:
                env.epistemic_uncertainty, env.paid_signal = own, paid           # the recorder reads paid_signal

        def _write(iteration):
            write(iteration)
            self.write(iteration)

        env._post_imagination_step, recorder.write = _post, _write
        env.paid_signal = None
        print(f"[penalty] source {source}, own generator, start walker kept", flush=True)

    def _zero(self):
        z = lambda: torch.zeros((), dtype=torch.float64, device=self.env.device)
        self.steps, self.own, self.near, self.alone, self.xy, self.xx, self.yy = 0, z(), z(), z(), z(), z(), z()

    def paid(self, own):
        t = self.alg.transition                                                 # state and mean action of the step that is being paid
        distance = (t.action_mean - self.start.act_inference(t.observations)).square().sum(-1)
        self.steps += len(own)
        self.own += own.double().sum()
        self.near += distance.double().sum()
        if self.kind == "own":
            return own
        if self.kind == "near":
            return self.weight * distance
        if self.kind == "const":
            return torch.full_like(own, self.on[self.iteration])
        i, alone = partner(self.recorder.kind, self.env.episode_length_buf, self.generator)
        self.alone += alone.sum()
        key, x, y = group(self.recorder.kind, self.env.episode_length_buf), own.double(), own[i].double()
        n = torch.bincount(key).clamp(min=1)
        x, y = (v - (torch.bincount(key, v) / n)[key] for v in (x, y))
        self.xy, self.xx, self.yy = self.xy + (x * y).sum(), self.xx + (x * x).sum(), self.yy + (y * y).sum()
        return self.factor * own[i]

    def write(self, iteration):
        rec = dict(iteration=iteration, near_distance=float(self.near) / self.steps, factor=self.factor, alone=float(self.alone) / self.steps,
                   group_correlation=float(self.xy / (self.xx * self.yy).sqrt().clamp(min=1e-30)))
        if self.on is not None:
            if iteration not in self.on:
                raise SystemExit(f"ON's record has no update {iteration}")
            self.iteration = iteration + 1
        if self.kind == "shuffled":
            self.factor = self.on[iteration + 1] / (float(self.own) / self.steps)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self._zero()
