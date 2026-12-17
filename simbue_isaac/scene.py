from isaaclab import sim
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_physx.renderers import IsaacRtxRendererCfg


def simulation_config(spec, device):
    physics = NewtonCfg(
        num_substeps=spec.get("substeps", 1),
        solver_cfg=MJWarpSolverCfg(**spec["solver"]),
    )
    cfg = sim.SimulationCfg(dt=spec["dt"], device=device, physics=physics)
    if spec["task"] == "bottles":
        cfg.default_visualizer_cfg = VisualizerCfg(background_color=(0.0, 0.0, 0.0))
    else:
        cfg.use_newton_actuators = False
    return cfg


def actuators(root, spec, asset):
    result = {}
    for name, params in asset["actuators"].items():
        if "gravity_comp_factor" in params:
            from .motor import YamMotorCfg

            model = str(root / spec["gravity_model"])
            result[name] = YamMotorCfg(gravity_model=model, **params)
        else:
            result[name] = ImplicitActuatorCfg(**params)
    return result


def entity_config(root, spec, name, asset):
    path = f"{{ENV_REGEX_NS}}/{name}"
    spawn = sim.UsdFileCfg(usd_path=str(root / asset["usd"]))
    if "variant" in asset:
        spawn.variants = {"Physics": asset["variant"]}
    pose = asset.get("pose", [0, 0, 0, 0, 0, 0, 1])
    if "joints" in asset:
        spawn.fix_root_link = asset["fixed"]
        return ArticulationCfg(
            prim_path=path,
            spawn=spawn,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=pose[:3],
                rot=pose[3:],
                joint_pos=asset["joints"],
                joint_vel={".*": 0.0},
            ),
            actuators=actuators(root, spec, asset),
        )
    cfg = RigidObjectCfg if name in spec["contact"]["objects"] else AssetBaseCfg
    return cfg(
        prim_path=path,
        spawn=spawn,
        init_state=cfg.InitialStateCfg(pos=pose[:3], rot=pose[3:]),
    )


def renderer(spec):
    cfg = IsaacRtxRendererCfg()
    settings = cfg.global_settings
    if spec["task"] == "croissant":
        settings.max_bounces = 6
        settings.carb_settings = {
            "/rtx/rendermode": "RealTimePathTracing",
            "/rtx/rtpt/maxSpecularAndTransmissionBounces": 6,
        }
    else:
        settings.enable_translucency = True
        settings.max_bounces = 12
        settings.split_glass = True
        settings.antialiasing_mode = "DLSS"
        settings.dlss_mode = spec["dlss_mode"]
        settings.enable_dlssg = False
    return cfg


def scene_config(root, spec):
    cfg = InteractiveSceneCfg(num_envs=1, env_spacing=2.5)
    for name, asset in spec["assets"].items():
        setattr(cfg, name, entity_config(root, spec, name, asset))
    if spec["task"] == "bottles":
        cfg.light = AssetBaseCfg(
            prim_path="/World/bimanual_light",
            spawn=sim.DomeLightCfg(intensity=1500.0, visible_in_primary_ray=False),
        )
    for camera in spec["cameras"].values():
        if "housing" in camera:
            name = camera["name"] + "_housing"
            parent = "{ENV_REGEX_NS}"
            if camera["parent"]:
                parent += "/" + camera["parent"]
            pose = camera["housing_pose"]
            housing = AssetBaseCfg(
                prim_path=f"{parent}/{name}",
                spawn=sim.UsdFileCfg(usd_path=str(root / camera["housing"])),
                init_state=AssetBaseCfg.InitialStateCfg(pos=pose[:3], rot=pose[3:]),
            )
            setattr(cfg, name, housing)
    return cfg
