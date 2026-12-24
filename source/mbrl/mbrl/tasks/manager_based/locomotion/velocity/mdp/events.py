"""Events for the Go2 tasks."""

import torch


def two_floors(env, env_ids, share: float, scale: float, nominal: tuple[float, float]):
    """Startup: the first `share` of the robots gets `scale` times the friction (static, dynamic) on its own shapes.

    All robots stand on one ground, so the floor of a robot is set on the robot. Read back; a mismatch stops the run.
    """
    view = env.scene["robot"].root_physx_view
    want = view.get_material_properties().clone()          # [robots, shapes, (static, dynamic, restitution)], CPU
    if not torch.allclose(want[..., :2], torch.tensor(nominal, dtype=want.dtype)):
        raise RuntimeError(f"two_floors: the robots do not have the nominal friction {nominal}")   # wrong order of the events
    n = round(share * len(want))
    want[:n, :, :2] *= scale
    view.set_material_properties(want, torch.arange(len(want)))
    if not torch.allclose(view.get_material_properties(), want):
        raise RuntimeError("two_floors: the friction read back is not the one that was set")
    print(f"[two_floors] {n} robots x{scale:.2f}, {len(want) - n} robots x1.00, read back", flush=True)
