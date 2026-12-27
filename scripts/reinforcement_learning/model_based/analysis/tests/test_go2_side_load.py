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


def px_diagonalize(m):
    """PxDiagonalize of PhysX 5.6.1 (PxMathUtils.cpp): Jacobi from the identity. A diagonal input keeps its order."""
    from scipy.spatial.transform import Rotation
    q = Rotation.identity()
    for _ in range(24):
        axes = q.as_matrix()
        d = axes.T @ m @ axes
        d0, d1, d2 = abs(d[1, 2]), abs(d[0, 2]), abs(d[0, 1])
        a = 0 if d0 > d1 and d0 > d2 else 1 if d1 > d2 else 2
        a1, a2 = (a + 1) % 3, (a + 2) % 3
        if abs(d[a1, a1] - d[a2, a2]) >= 2e6 * abs(2 * d[a1, a2]):
            break
        w = (d[a1, a1] - d[a2, a2]) / (2 * d[a1, a2])
        h = 1 / np.sqrt((1 / (abs(w) + np.sqrt(w * w + 1))) ** 2 + 1)
        r = np.zeros(4)
        r[a], r[3] = np.sqrt((1 - h) / 2) * (1 if w >= 0 else -1), np.sqrt((1 + h) / 2)
        q = q * Rotation.from_quat(r)
    return np.diag(d), q.as_quat()


class View:
    """PhysX stand-in: keeps principal inertias and the pose of the principal axes, answers in `frame` axes.

    keeps_axes=False: `set_inertias` throws the axes away, as the installed omni.physx.tensors 107.3.18 does.
    stale=True: the engine turns the body when the axes change (what a lost GPU update would do)."""

    def __init__(self, n, frame, bodies=3, seed=0, keeps_axes=False, stale=False):
        rng, self.frame = np.random.default_rng(seed), frame
        self.m = rng.uniform(1, 8, (n, bodies))
        self.c = rng.uniform(-.03, .03, (n, bodies, 3))
        self.d, self.q = np.zeros((n, bodies, 3)), np.zeros((n, bodies, 4))
        self._store(np.array([[cloud(rng.uniform(-.2, .2, (6, 3)), rng.uniform(.5, 1, 6))[2] for _ in range(bodies)]
                              for _ in range(n)]), True)
        self.keeps_axes, self.stale, self.root = keeps_axes, stale, np.tile([0., 0, 0, 1], (n, 1))

    def _store(self, inertia, axes):
        for k in np.ndindex(*self.m.shape):
            self.d[k], q = px_diagonalize(inertia[k])
            if axes:
                self.q[k] = q

    def get_root_transforms(self):
        return self._t(np.concatenate([np.zeros((len(self.m), 3)), self.root], -1))

    def get_root_velocities(self):
        return torch.zeros(len(self.m), 6)

    def step(self, render):
        assert not render
        if self.stale:
            self.root = self.q[:, 0].copy()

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
        old = self.q.copy()
        self._store(inertia, self.keeps_axes)
        if self.frame == "com" and self.keeps_axes:                            # new axes inside the old ones
            from scipy.spatial.transform import Rotation
            self.q = (Rotation.from_quat(old.reshape(-1, 4)) * Rotation.from_quat(self.q.reshape(-1, 4))).as_quat().reshape(old.shape)


def environment(frame="body", n=40, startup=("add_base_mass", "side_load"), **view):
    robot = NS(root_physx_view=View(n, frame, **view), find_bodies=lambda name: ([0], ["base"]))
    env = NS(scene=dict(robot=robot), event_manager=NS(active_terms={"startup": list(startup)}), common_step_counter=0,
             sim=NS(step=robot.root_physx_view.step), physics_dt=0.005)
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


@pytest.mark.parametrize("load", [3.0, 6.0])
@pytest.mark.parametrize("keeps_axes", [False, True])
@pytest.mark.parametrize("frame", ["body", "com"])
def test_load_is_added_to_the_mass_of_each_robot_and_read_back(frame, keeps_axes, load):
    env, robot = environment(frame, keeps_axes=keeps_axes)
    view = robot.root_physx_view
    m, c, I, others = view.m.copy(), view.c.copy(), sl.read(robot, 0)["base_inertia"], view.get_inertias()[:, 1:]
    sl.apply_event(env, None, load, 0.10)
    assert env.side_load["frame"] == frame
    want = sl.with_load(m[:, 0], c[:, 0], I, load, (0, .1, 0))
    now = sl.read(robot, 0)
    np.testing.assert_allclose(view.m[:, 0], m[:, 0] + load, atol=1e-5)
    np.testing.assert_allclose(now["coms"][:, 0, :3], want[1], atol=1e-6)
    np.testing.assert_allclose(now["base_inertia"], want[2], atol=1e-6)
    np.testing.assert_allclose(view.m[:, 1:], m[:, 1:], atol=1e-6)
    np.testing.assert_allclose(view.get_inertias()[:, 1:], others, atol=1e-6)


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


def go2_base(n=256):
    """Mass, centre of mass and inertia of the Go2 base as in Unitree's URDF, with the task's random mass of -1 to +3 kg."""
    m = 6.921 + np.linspace(-1, 3, n)
    I = np.array([[0.02448, 0.00012166, 0.0014849], [0.00012166, 0.098077, -3.12e-05], [0.0014849, -3.12e-05, 0.107]])
    return m, np.tile([0.021112, 0, -0.005366], (n, 1)), I * (m / 6.921)[:, None, None]


def test_engine_that_loses_the_axes_gives_the_error_of_the_first_night_and_the_new_way_does_not():
    m, c, I = go2_base()
    env, robot = environment(n=256, bodies=2)
    v = robot.root_physx_view
    v.m[:, 0], v.c[:, 0] = m, c
    v.d[:, 0], v.q[:, 0] = px_diagonalize(I[0])
    v.d[:, 0] *= (m / m[0])[:, None]
    _, _, wanted = sl.with_load(m, c, I, 3.0, (0, .1, 0))
    raw = v.get_inertias()
    raw[:, 0] = torch.from_numpy(wanted.reshape(-1, 9))
    kept = v.d.copy()
    v.set_inertias(raw, None)                                                  # the old way: the full matrix
    got = v.get_inertias()[:, 0].double().numpy().reshape(-1, 3, 3)
    error = np.abs(got - wanted).max((1, 2)) / np.trace(wanted, axis1=1, axis2=2)
    assert error.max() == pytest.approx(0.0177749, rel=0.002) and error.min() > 0.01
    v.d = kept
    sl.apply_event(env, None, 3.0, 0.10)                                       # raises on any difference
    assert env.side_load["largest_error"]["base_inertia_share"] < 1e-5


def test_axes_are_a_proper_rotation_near_the_old_ones_also_with_equal_values():
    m, c, I = go2_base(9)
    old = np.array([px_diagonalize(a)[1] for a in I])
    for kg in (3.0, 6.0):
        wanted = sl.with_load(m, c, I, kg, (0, .1, 0))[2]
        values, q = sl.principal(wanted, old)
        R = sl.rotation(q)
        np.testing.assert_allclose(np.linalg.det(R), 1)
        np.testing.assert_allclose(R @ (values[:, :, None] * R.transpose(0, 2, 1)), wanted, atol=1e-9)
        turned = np.einsum("nji,nji->n", sl.rotation(old), R)
        assert np.degrees(np.arccos((turned - 1) / 2)).max() < 15
    ball = np.tile(np.eye(3), (2, 1, 1))
    values, q = sl.principal(ball, np.tile([0., 0, 0, 1], (2, 1)))
    np.testing.assert_allclose(values, 1)
    np.testing.assert_allclose(np.linalg.det(sl.rotation(q)), 1)


def test_new_axes_that_turn_the_body_stop_the_run():
    env, _ = environment(stale=True)
    with pytest.raises(RuntimeError, match="turned the body"):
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
