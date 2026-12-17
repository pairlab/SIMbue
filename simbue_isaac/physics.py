import numpy as np
from isaaclab.physics import PhysicsEvent
from isaaclab_newton.physics import NewtonBuilderCfg, NewtonManager
from mujoco_warp import OverflowType
from newton import ShapeFlags


def contacts(builder, root, profile):
    shapes = {
        i: label
        for i, label in enumerate(builder.shape_label)
        if builder.shape_flags[i] & ShapeFlags.COLLIDE_SHAPES
    }

    def under(path):
        matches = [
            i for i, label in shapes.items() if label == path or label.startswith(path + "/")
        ]
        if not matches:
            raise RuntimeError(f"No collision shapes under {path}")
        return matches

    fingers = []
    if "bodies" in profile:
        for arm in ("left", "right"):
            for path in profile["bodies"]:
                fingers.extend(under(f"{root}/{arm}/{path}"))
    else:
        for name in profile["geoms"]:
            matches = [
                i
                for i, label in shapes.items()
                if any(part == name or part.startswith(name + "_") for part in label.split("/"))
            ]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one collider for {name}, found {len(matches)}")
            fingers.extend(matches)

    objects = [i for name in profile["objects"] for i in under(f"{root}/{name}")]
    friction = np.asarray(profile["friction"])[[0, 0, 1, 2, 2]].tolist()
    for finger in fingers:
        for obj in objects:
            builder.add_custom_values(
                **{
                    "mujoco:pair_world": int(builder.shape_world[obj]),
                    "mujoco:pair_geom1": finger,
                    "mujoco:pair_geom2": obj,
                    "mujoco:pair_condim": profile["condim"],
                    "mujoco:pair_solref": profile["solref"],
                    "mujoco:pair_solreffriction": [0.0, 0.0],
                    "mujoco:pair_solimp": profile["solimp"],
                    "mujoco:pair_margin": 0.0,
                    "mujoco:pair_gap": 0.0,
                    "mujoco:pair_friction": friction,
                }
            )
    return len(fingers) * len(objects)


def initialize(sim, scene, spec):
    profile = spec["contact"]
    pair_count = 0

    def install(event):
        nonlocal pair_count
        builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
        pair_count = contacts(builder, scene.env_prim_paths[0], profile)

    handle = NewtonManager.register_callback(
        install,
        PhysicsEvent.MODEL_INIT,
        name="simbue_contacts",
        wrap_weak_ref=False,
    )
    try:
        sim.reset()
    finally:
        handle.deregister()

    solver = NewtonManager._solver
    if not pair_count or solver.mj_model.npair != pair_count:
        raise RuntimeError("Compiled fingertip contacts differ from the scene.")
    for key in ("solref", "solimp", "friction"):
        expected = np.asarray(profile[key])
        if key == "friction":
            expected = expected[[0, 0, 1, 2, 2]]
        values = getattr(solver.mjw_model, "pair_" + key).numpy()[0]
        if not np.allclose(values, expected, atol=1e-7, rtol=1e-6):
            raise RuntimeError(f"Compiled contact {key} differs from the scene.")
    if not np.all(solver.mjw_model.pair_dim.numpy() == profile["condim"]):
        raise RuntimeError("Compiled contact dimensions differ from the scene.")
    for key, expected in spec.get("coupling", {}).items():
        values = getattr(solver.mjw_model, "eq_" + key).numpy()[0]
        if len(values) != 2 or not np.allclose(values, expected, atol=1e-7, rtol=1e-6):
            raise RuntimeError(f"Compiled gripper {key} differs from the scene: {values}")


def check_overflow():
    flags = NewtonManager._solver.mjw_data.overflow.numpy()
    errors = [
        kind.name
        for kind in OverflowType
        if kind not in (OverflowType.ITERATIONS, OverflowType.LS_ITERATIONS)
        and np.any(flags & kind)
    ]
    if errors:
        raise RuntimeError(f"MuJoCo Warp buffer overflow in {errors}")
