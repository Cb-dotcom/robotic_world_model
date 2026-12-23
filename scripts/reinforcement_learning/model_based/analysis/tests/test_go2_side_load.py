"""E2: a point load on the body, its read-back for every robot, and its place among the task's own mass events."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

# by path: rsl_rl/ on sys.path would shadow model_based/train.py for other tests
_spec = importlib.util.spec_from_file_location("side_load", Path(__file__).resolve().parents[3] / "rsl_rl" / "side_load.py")
sl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sl)


def cloud(points, mass):
    """Mass, centre and inertia about the centre of a set of points."""
    c = np.average(points, axis=0, weights=mass)
    d = points - c
    return mass.sum(), c, (mass[:, None, None] * ((d ** 2).sum(1)[:, None, None] * np.eye(3) - d[:, :, None] * d[:, None])).sum(0)


class View:
    """PhysX stand-in: keeps principal inertias and the pose of the principal axes, answers in `frame` axes."""

    def __init__(self, n, frame, bodies=3, seed=0):
        rng, self.frame = np.random.default_rng(seed), frame
        self.m = rng.uniform(1, 8, (n, bodies))
        self.c = rng.uniform(-.03, .03, (n, bodies, 3))
        self.d = np.zeros((n, bodies, 3))
        self.q = np.zeros((n, bodies, 4))
        self._store(np.array([[cloud(rng.uniform(-.2, .2, (6, 3)), rng.uniform(.5, 1, 6))[2] for _ in range(bodies)]
                              for _ in range(n)]))
        self.drop_offdiagonal = False

    def _store(self, inertia):
        from scipy.spatial.transform import Rotation
        self.d, axes = np.linalg.eigh(inertia)
        axes = axes * np.linalg.det(axes)[..., None, None]
        self.q = Rotation.from_matrix(axes.reshape(-1, 3, 3)).as_quat().reshape(self.q.shape)

    def _axes(self):
        return sl.rotation(self.q.reshape(-1, 4)).reshape(*self.m.shape, 3, 3)

    def _t(self, a):
        return torch.from_numpy(np.asarray(a, np.float32).copy())

    def get_masses(self):
        return self._t(self.m)

    def get_coms(self):
        return self._t(np.concatenate([self.c, self.q], -1))

    def get_inertias(self):
        inertia = self.d[..., None] * np.eye(3)
        if self.frame == "body":
            R = self._axes()
            inertia = R @ inertia @ R.swapaxes(-1, -2)
        return self._t(inertia.reshape(*self.m.shape, 9))

    def set_masses(self, v, ids):
        self.m = v.double().numpy()

    def set_coms(self, v, ids):
        self.c, self.q = v[..., :3].double().numpy(), v[..., 3:].double().numpy()

    def set_inertias(self, v, ids):
        inertia = v.double().numpy().reshape(*self.m.shape, 3, 3)
        if self.drop_offdiagonal:
            inertia = inertia * np.eye(3)
        if self.frame == "com":
            R = self._axes()
            inertia = R @ inertia @ R.swapaxes(-1, -2)
        self._store(inertia)


def environment(frame="body", n=40, startup=("add_base_mass", "side_load")):
    robot = NS(root_physx_view=View(n, frame), find_bodies=lambda name: ([0], ["base"]))
    env = NS(scene=dict(robot=robot), event_manager=NS(active_terms={"startup": list(startup)}), common_step_counter=0)
    env._reset_idx = lambda ids: None
    return env, robot


def test_point_load_equals_a_cloud_with_one_more_point():
    rng = np.random.default_rng(1)
    pts, mass, p = rng.uniform(-.2, .2, (8, 3)), rng.uniform(.5, 1, 8), np.array([0, .1, 0])
    M, c, I = cloud(pts, mass)
    got = sl.with_load(np.array([M]), c[None], I[None], 2.0, p)
    want = cloud(np.vstack([pts, p]), np.append(mass, 2.0))
    for g, w in zip(got, want):
        np.testing.assert_allclose(g[0], w, atol=1e-12)


@pytest.mark.parametrize("frame", ["body", "com"])
def test_load_is_added_to_the_mass_of_each_robot_and_read_back(frame):
    env, robot = environment(frame)
    view = robot.root_physx_view
    m, c, I = view.m.copy(), view.c.copy(), sl.read(robot, 0)["base_inertia"]
    sl.apply_event(env, None, 2.0, 0.10)
    assert env.side_load["frame"] == frame
    want = sl.with_load(m[:, 0], c[:, 0], I, 2.0, (0, .1, 0))
    now = sl.read(robot, 0)
    np.testing.assert_allclose(view.m[:, 0], m[:, 0] + 2, atol=1e-5)
    np.testing.assert_allclose(now["coms"][:, 0, :3], want[1], atol=1e-6)
    np.testing.assert_allclose(now["base_inertia"], want[2], atol=1e-6)
    np.testing.assert_allclose(view.m[:, 1:], m[:, 1:], atol=1e-6)


@pytest.mark.parametrize("change", ["mass", "com", "inertia", "other mass", "other inertia", "nan"])
def test_one_wrong_robot_stops_the_run(change):
    env, robot = environment()
    sl.apply_event(env, None, 2.0, 0.10)
    v = robot.root_physx_view
    if change == "mass":
        v.m[7, 0] -= 2.0
    elif change == "com":
        v.c[7, 0, 1] -= 0.001
    elif change == "inertia":
        v.d[7, 0] *= 1.01
    elif change == "other mass":
        v.m[7, 2] += 0.01
    elif change == "nan":
        v.m[7, 0] = np.nan
    else:
        v.d[7, 2] *= 1.01
    with pytest.raises(RuntimeError, match="MISMATCH now.*in 1 of 40 robots, first robot 7"):
        sl.verify(env.side_load, robot, "now")


def test_engine_that_ignores_part_of_the_inertia_is_found():
    env, robot = environment()
    robot.root_physx_view.drop_offdiagonal = True
    with pytest.raises(RuntimeError, match="MISMATCH after the load was applied: base_inertia"):
        sl.apply_event(env, None, 2.0, 0.10)


def test_load_must_be_the_last_startup_event():
    env, _ = environment(startup=("side_load", "add_base_mass"))
    with pytest.raises(RuntimeError, match="last start-up event"):
        sl.apply_event(env, None, 2.0, 0.10)


def test_resets_are_checked_and_a_mass_change_at_a_reset_stops_the_run():
    env, robot = environment()
    sl.apply_event(env, None, 2.0, 0.10)
    sl.watch_resets(env)
    env._reset_idx(torch.arange(40))
    for step in (5, 50, 104, 105, 300):
        env.common_step_counter = step
        env._reset_idx(torch.tensor([3, 4]))
    assert env.side_load["checks"] == ["after the load was applied", "after the first reset of all robots",
                                       "after a reset at step 5", "after a reset at step 105", "after a reset at step 300"]
    rec = sl.report(env)
    assert rec["verified"] and rec["robots_reset_during_run"] == 2 and rec["checks"] == 6
    robot.root_physx_view.m[3, 0] -= 2.0
    with pytest.raises(RuntimeError, match="before the result was written"):
        sl.report(env)


def test_mass_event_at_a_reset_is_refused(monkeypatch):
    monkeypatch.setitem(sys.modules, "isaaclab.managers", NS(EventTermCfg=NS))

    def randomize_rigid_body_mass():
        pass

    def randomize_rigid_body_material():
        pass
    events = NS(push_robot=None, a=NS(func=randomize_rigid_body_mass, mode="startup"),
                b=NS(func=randomize_rigid_body_material, mode="reset"))
    sl.add_to(NS(events=events), 2.0, 0.1)
    assert list(vars(events))[-1] == "side_load"
    events.c = NS(func=randomize_rigid_body_mass, mode="reset")
    with pytest.raises(ValueError, match="would overwrite"):
        sl.add_to(NS(events=events), 2.0, 0.1)


@pytest.mark.parametrize("kg,m", [(0, .1), (-1, .1), (11, .1), (float("nan"), .1), (2, 0), (2, 10)])
def test_bad_requests(kg, m):
    with pytest.raises(ValueError):
        sl.check_request(kg, m)
