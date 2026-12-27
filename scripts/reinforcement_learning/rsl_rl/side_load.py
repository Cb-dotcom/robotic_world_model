# SPDX-License-Identifier: BSD-3-Clause
"""A load on one side of the Go2 body, held by PhysX itself, with a read-back for every robot.

Definition: a point of `load_kg` kilograms fixed to the body `base` at (0, `offset_m`, 0) in the frame of that body.
+y is left. The body then has, for each robot (M, c, I = its own mass, centre of mass, inertia about c):
    mass M + m;  centre of mass (M c + m p) / (M + m);  inertia I + M m / (M + m) (|d|^2 1 - d d^T), d = p - c.

Order. The Go2 tasks already add a random mass of -1 to +3 kg to `base`, once, at start-up (event `add_base_mass`; the
centre-of-mass event `base_com` is off). The load is one more start-up event and must be the LAST one: it reads what
PhysX holds after the task's own events (this is the base value M, c, I of each robot) and adds the load to that.
Mass events at a reset or at an interval would overwrite the load: such a task is refused.

Read-back: mass and centre of mass of every body of every robot, inertia of `base`, and the raw inertia of all other
bodies (these must not change). Checked after the load is applied, after the first reset of all robots, after the first
reset in the run, then at a reset at least 100 steps after the last check, and before the result is written. Any
difference stops the run.

Why not a downward force on the body (IsaacLab `set_external_force_and_torque`)? (1) A force adds weight but no mass:
on slippery ground the grip grows with the weight while the mass to push does not, so 2 kg on a 15 kg robot gives 13 %
too much possible acceleration. (2) Without a position the force acts at the centre of mass, so an arm measured from the
body origin is wrong by the centre-of-mass offset. (3) PhysX has no getter for it, so nothing can be read back.

Frame of the inertia: IsaacLab says body axes, the PhysX text for rigid objects says centre-of-mass axes. The code finds
out which one is true from the numbers (the inertia is diagonal in the centre-of-mass axes) and stops if neither fits.

Setting the inertia. PhysX keeps three principal values and the rotation of their axes; the rotation is the quaternion of
the centre-of-mass pose. `set_inertias` of the installed omni.physx.tensors 107.3.18 keeps the three values and throws the
rotation away (read in its machine code; the public 107.3 source also stores the rotation). So the code sends the three
values as a diagonal matrix and then, LAST, the rotation with `set_coms`. This order is right for both versions. All
bodies are sent this way, because the setters always write every body.

One physics step follows inside the event. The first reset turns the wanted body pose into a centre-of-mass pose with the
GPU copy of that rotation, and a new rotation reaches the GPU only in a physics step (PhysX source: "this could be
outdated"). Without the step the robots could start tilted. The reset after it overwrites the state. The body orientation
is compared before and after the step.

What the rotation changes for the reader: nothing in the observations. IsaacLab turns root_lin_vel_b, root_ang_vel_b and
projected_gravity_b with the LINK orientation. Only root_com_quat_w, body_com_quat_* and root_com_pose_w / root_com_state_w
contain the rotation; the Go2 tasks and the recorder do not read them.

Note: IsaacLab's `root_lin_vel_b` (policy input and recorded state) is the velocity of the centre of mass of `base`.
With the load this point lies about 2 cm to the left for 2 kg, so a turning or rolling robot reads slightly differently.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

EVENT, BODY, CHECK_EVERY = "side_load", "base", 100
MASS_TOL_KG, COM_TOL_M, INERTIA_TOL = 1e-4, 1e-5, 1e-4       # INERTIA_TOL is a share of the trace
TURN_TOL_DEG = 2.0      # body orientation over one physics step, beyond its own turning; 3 to 6 kg turn the axes by 4 to 10
MASS_EVENTS = ("mass", "com", "inertia")


def add_args(parser):
    parser.add_argument("--side-load-kg", type=float, default=0.0, help="0 = no load")
    parser.add_argument("--side-load-offset-m", type=float, default=0.10, help="left of the body origin; negative = right")


def check_request(load_kg, offset_m):
    if not (math.isfinite(load_kg) and 0 < load_kg <= 10):
        raise ValueError("side load must be above 0 and at most 10 kg")
    if not (math.isfinite(offset_m) and 0 < abs(offset_m) <= 0.5):
        raise ValueError("side load offset must be in metres, not 0 and at most 0.5")


# ---------------------------------------------------------------- numbers only
def rotation(quat_xyzw):
    """Rotation matrices (N, 3, 3) of PhysX quaternions (x, y, z, w)."""
    x, y, z, w = (np.asarray(quat_xyzw, np.float64) / np.linalg.norm(quat_xyzw, axis=-1, keepdims=True)).T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def body_axes_inertia(raw, quat_xyzw):
    """(inertia about the centre of mass in body axes (N, 3, 3), frame of `raw`: 'body' or 'com')."""
    raw = np.asarray(raw, np.float64).reshape(-1, 3, 3)
    R = rotation(quat_xyzw)
    Rt = R.transpose(0, 2, 1)
    limit = INERTIA_TOL * np.trace(raw, axis1=1, axis2=2)

    def is_diagonal(a):
        return bool((np.abs(a * (1 - np.eye(3))).max((1, 2)) <= limit).all())
    if np.abs(R - np.eye(3)).max() < 1e-6 or is_diagonal(Rt @ raw @ R):       # equal axes: both frames are the same
        return raw, "body"
    if is_diagonal(raw):
        return R @ raw @ Rt, "com"
    raise RuntimeError("[side-load] the inertia fits neither the body axes nor the centre-of-mass axes")


def with_load(mass, com, inertia, load_kg, point):
    """Mass, centre of mass and inertia (body axes) of the bodies with a point load at `point`."""
    M, c, I = (np.asarray(a, np.float64) for a in (mass, com, inertia))
    total = M + load_kg
    d = np.asarray(point, np.float64) - c
    shift = np.einsum("ni,ni->n", d, d)[:, None, None] * np.eye(3) - d[:, :, None] * d[:, None, :]
    return total, (M[:, None] * c + load_kg * np.asarray(point)) / total[:, None], \
        I + (M * load_kg / total)[:, None, None] * shift


def principal(inertia, quat_xyzw):
    """Principal values (N, 3) and axes as quaternions (x, y, z, w) of inertias in body axes.

    Order and signs of the axes are free: take the proper rotation nearest to the present one, so that the frame turns little.
    """
    from scipy.spatial.transform import Rotation
    axes = np.linalg.eigh(inertia)[1]
    axes = axes * np.linalg.det(axes)[:, None, None]
    signed = [np.eye(3)[:, list(p)] * s for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)]
    choices = np.einsum("nij,kjl->nkil", axes, np.array([c for c in signed if np.linalg.det(c) > 0]))
    nearest = np.einsum("nij,nkij->nk", rotation(quat_xyzw), choices).argmax(1)
    axes = choices[np.arange(len(axes)), nearest]
    return np.einsum("nji,njk,nki->ni", axes, inertia, axes), Rotation.from_matrix(axes).as_quat()


# ---------------------------------------------------------------- PhysX view of the robot
def read(robot, body):
    view = robot.root_physx_view
    masses, coms, inertias = (np.array(f().cpu().numpy(), np.float64) for f in
                              (view.get_masses, view.get_coms, view.get_inertias))
    base, frame = body_axes_inertia(inertias[:, body], coms[:, body, 3:7])
    return dict(masses=masses, coms=coms, inertias=inertias, base_inertia=base, frame=frame)


def set_all(env, robot, want, body, frame):
    """Write masses, principal inertias and centre-of-mass poses of all bodies, then bring them to the GPU (see the top)."""
    import torch
    view = robot.root_physx_view
    everyone = torch.arange(len(want["masses"]))
    R = rotation(want["coms"][..., 3:7].reshape(-1, 4))
    local = want["inertias"].reshape(-1, 3, 3)
    if frame == "body":
        local = R.transpose(0, 2, 1) @ local @ R
    values = np.einsum("nii->ni", local).reshape(*want["masses"].shape, 3).copy()
    values[:, body], want["coms"][:, body, 3:7] = principal(want["base_inertia"], want["coms"][:, body, 3:7])
    for setter, data in ((view.set_masses, want["masses"]),
                         (view.set_inertias, (values[..., None] * np.eye(3)).reshape(*values.shape[:2], 9)),
                         (view.set_coms, want["coms"])):                       # set_coms last: it carries the axes
        setter(torch.from_numpy(data.astype(np.float32)), everyone)

    def quats():
        return view.get_root_transforms()[:, 3:7].cpu().numpy().astype(np.float64).copy()
    before = quats()
    env.sim.step(render=False)
    own = np.linalg.norm(view.get_root_velocities()[:, 3:6].cpu().numpy(), axis=-1) * env.physics_dt
    turned = np.einsum("nji,njk->nik", rotation(before), rotation(quats()))
    angle = np.degrees(np.arccos(np.clip((np.einsum("nii->n", turned) - 1) / 2, -1, 1)))
    if not (angle <= np.degrees(own) + TURN_TOL_DEG).all():                    # also catches NaN
        raise RuntimeError(f"[side-load] MISMATCH: the new centre-of-mass axes turned the body by up to {np.nanmax(angle):.3g} deg")


def verify(state, robot, when):
    """Compare what PhysX holds now with the request, for every robot. Raises on any difference."""
    now, want, b = read(robot, state["body"]), state["expected"], state["body"]
    others = np.arange(now["masses"].shape[1]) != b
    trace = np.trace(want["base_inertia"], axis1=1, axis2=2)[:, None, None]
    other_trace = np.abs(want["inertias"][:, others]).max(-1, keepdims=True)
    errors = dict(mass_kg=(np.abs(now["masses"] - want["masses"]).max(1), MASS_TOL_KG),
                  com_m=(np.abs(now["coms"][..., :3] - want["coms"][..., :3]).max((1, 2)), COM_TOL_M),
                  base_inertia_share=((np.abs(now["base_inertia"] - want["base_inertia"]) / trace).max((1, 2)), INERTIA_TOL),
                  other_inertia_share=((np.abs(now["inertias"] - want["inertias"])[:, others] / other_trace).max((1, 2)),
                                       INERTIA_TOL))
    for name, (error, limit) in errors.items():
        bad = np.flatnonzero(~(error <= limit))                               # also catches NaN
        if len(bad):
            text = (f"[side-load] MISMATCH {when}: {name} is off by up to {np.nanmax(error):.6g} (limit {limit:g}) "
                    f"in {len(bad)} of {len(error)} robots, first robot {bad[0]}")
            print(text, flush=True)
            raise RuntimeError(text)
        state["largest_error"][name] = max(state["largest_error"].get(name, 0.0), float(error.max()))
    state["checks"].append(when)


def apply_event(env, env_ids, load_kg, offset_m):
    """The start-up event. IsaacLab calls it once, after the start-up events of the task."""
    terms = env.event_manager.active_terms
    if terms["startup"][-1] != EVENT:
        raise RuntimeError(f"[side-load] {EVENT} must be the last start-up event: {terms['startup']}")
    robot = env.scene["robot"]
    ids, _ = robot.find_bodies(BODY)
    if len(ids) != 1:
        raise RuntimeError(f"[side-load] expected one body '{BODY}', found {len(ids)}")
    b = ids[0]
    before = read(robot, b)
    want = {k: v.copy() for k, v in before.items() if k != "frame"}
    mass, com, inertia = with_load(before["masses"][:, b], before["coms"][:, b, :3], before["base_inertia"],
                                   load_kg, (0.0, offset_m, 0.0))
    want["masses"][:, b], want["coms"][:, b, :3], want["base_inertia"] = mass, com, inertia
    set_all(env, robot, want, b, before["frame"])
    env.side_load = dict(body=b, expected=want, largest_error={}, checks=[], frame=before["frame"], load_kg=load_kg,
                         offset_m=offset_m, before=before, reset=np.zeros(len(mass), bool), order=list(terms["startup"]),
                         last_step=0)
    verify(env.side_load, robot, "after the load was applied")


# ---------------------------------------------------------------- use
def add_to(env_cfg, load_kg, offset_m):
    """Add the start-up event to the environment config, behind every other event. Call before gym.make."""
    from isaaclab.managers import EventTermCfg
    check_request(load_kg, offset_m)
    for name, term in vars(env_cfg.events).items():
        func = getattr(getattr(term, "func", None), "__name__", str(getattr(term, "func", "")))
        if term is not None and term.mode != "startup" and set(func.lower().split("_")) & set(MASS_EVENTS):
            raise ValueError(f"[side-load] event '{name}' ({func}, mode {term.mode}) would overwrite the load")
    setattr(env_cfg.events, EVENT, EventTermCfg(func=apply_event, mode="startup",
                                                params=dict(load_kg=load_kg, offset_m=offset_m)))


def watch_resets(base):
    """Check the load again after resets. Call once, after gym.make and before the first reset."""
    state, reset = base.side_load, base._reset_idx

    def reset_and_check(env_ids):
        reset(env_ids)
        step = int(base.common_step_counter)
        if step == 0:
            verify(state, base.scene["robot"], "after the first reset of all robots")
            return
        state["reset"][np.asarray(env_ids.cpu())] = True
        if state["last_step"] == 0 or step - state["last_step"] >= CHECK_EVERY:
            verify(state, base.scene["robot"], f"after a reset at step {step}")
            state["last_step"] = step
    base._reset_idx = reset_and_check


def report(base):
    """Last check, then the record for the result file."""
    s, b = base.side_load, base.side_load["body"]
    verify(s, base.scene["robot"], "before the result was written")

    def span(a):
        return [float(a.min()), float(a.max())]
    before, after = s["before"], s["expected"]
    rec = dict(verified=True, load_kg=s["load_kg"], left_m=s["offset_m"], body=BODY, method="mass, centre of mass and inertia",
               startup_order=s["order"], inertia_frame=s["frame"], robots=len(s["reset"]),
               robots_reset_during_run=int(s["reset"].sum()), checks=len(s["checks"]), first_checks=s["checks"][:3],
               largest_error=s["largest_error"],
               base_mass_kg_before=span(before["masses"][:, b]), base_mass_kg_with_load=span(after["masses"][:, b]),
               robot_mass_kg_with_load=span(after["masses"].sum(1)),
               base_com_y_m_before=span(before["coms"][:, b, 1]), base_com_y_m_with_load=span(after["coms"][:, b, 1]))
    print(f"[side-load] verified: {rec}", flush=True)
    return rec
