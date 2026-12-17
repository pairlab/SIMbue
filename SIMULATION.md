# Simulation

`simbue_isaac` runs two reconstructed workspaces in Isaac Lab. The
croissant task uses the calibrated single-arm controller and oven hinge.
The bottle task uses the original two-arm servos. Both run Newton with
MuJoCo-Warp and render RGB with RTX.

## Install

Use Linux, Python 3.12 and an NVIDIA GPU with Vulkan and RTX support.
From the SIMbue checkout, create the Isaac Lab environment alongside it.
The pinned revision includes Isaac Sim 6.2 and Newton 1.6.1.

```sh
git clone https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
git -C ../IsaacLab checkout 13d3f13dcf7e1e11b3f998ad3bc00dd5080b83e5
uv sync --project ../IsaacLab --frozen --extra isaacsim
source ../IsaacLab/.venv/bin/activate
uv pip install -e '.[vision]'
```

On a headless machine, check that `vulkaninfo --summary` lists the NVIDIA
GPU. In a container, expose the graphics driver as well as CUDA. If only
`nvidia-smi` works, check the Vulkan driver configuration before launching
Isaac. The first launch can take several minutes to compile shaders.

## Open a scene

Keep each scene folder intact. `scene.json` specifies the controller,
contact model, cameras, reset distribution and success criteria. Its USD
layers, textures and gravity model use paths relative to the bundle.
The simulator reads these files in place. Both the generator and evaluator
take the path to this file as their first argument.

```sh
task=croissant
scene=scenes/$task/scene.json
data=data/$task
run=runs/$task
```

For the two-arm task set `task=bottles` before defining the paths. To check the
installation before preparing trajectories, render a shifted view and
hold the measured joint positions for one command.

```python
from simbue_isaac import View, open_scene

with open_scene("scenes/croissant/scene.json") as scene:
    scene.reset(42)
    scene.set_view(View(yaw=-15))
    rgb, poses, intrinsics = scene.capture()
    scene.advance(scene.state())
    print(rgb.shape, poses[0], intrinsics[0])
```

`scene.capture()` returns images, poses and intrinsics in `scene.cameras`
order. Scene views come first, followed by the left wrist and, for bottles,
the right wrist. Each pose maps OpenCV camera coordinates into the left
arm base in metres. The returned intrinsics describe the 256 × 256 crop.
Pixel `(row, col)` has its center at `(col + 0.5, row + 0.5)`.

For multiple views, pass `scene_views=N` to `open_scene` and set all N poses
with `scene.set_views(views)`. RTX tiles the scene views because they share
a projection. Each wrist renders separately. The renderer rounds tile
dimensions up to even pixels and samples the calibrated crop on the GPU.

## Render trajectories

Each task provides 250 starts for visual training, 70 held-out starts
for evaluation and one start per simulation demonstration. Each JSON
file maps episode names to saved Isaac states. For your own trajectories
you can also use integer placement seeds or paths to saved state files
relative to the JSON file.

The generator replays `data/<episode>/actions_joint_pos` from the matching
HDF5 file. Commands are absolute 30 Hz joint targets and gripper positions,
seven values per arm. Keep the visual and policy trajectories separate.

```sh
python -m simbue.generate "$scene" "$data/visual_starts.json" \
    "$data/visual_actions.h5" "$run/views.h5" --stride 10
python -m simbue.generate "$scene" "$data/policy_starts.json" \
    "$data/simulation_demonstrations.h5" "$run/policy.h5" --mode policy
```

The first command samples 12 scene cameras per episode across a 180° arc.
Pitch ranges from 0° to 20° and distance from 0.7× to 1.2× nominal.
At each stored state, it samples lighting once, captures every view before
advancing physics and stores the observed wrists. Every command still
runs. At stride 10, allow 50 GiB for croissant or 56 GiB for bottles.
Pass the resulting `views.h5` to `simbue.finetune`.

The second command replays joint targets at the nominal camera pose.
It records every command, measured joint state, scene image and wrist
image. Replaying commands can change object contacts. To train on the
supplied trajectories, pass `simulation_demonstrations.h5` directly to
`simbue.cache`.

For the bottle release, we rendered each recorded state with calibrated
wrist cameras and retrained both policies on those views.

## Evaluate

Run the full bottle evaluation with LVSM. Use the visual weights and
virtual camera that produced the policy cache.

```sh
task=bottles
model=checkpoints/$task
python -m simbue.evaluate scenes/$task/scene.json data/$task/evaluation_starts.json \
    "$model/lvsm_policy.pt" runs/$task/lvsm_scores.json \
    --lvsm "$model/lvsm.pt" --camera "$model/canonical_camera.json" --seed 100000
```

Each task has 70 held-out starts. The evaluator adds the start's zero-based
index to the base seed (0 for croissant and 100000 for bottles in our runs)
and reuses that seed for all eight poses. Use `--limit N` to run the first
N starts. The default horizon is 1,500 commands per trial.

After every trial, the evaluator atomically replaces the JSON file with
the completed trials and run settings. If interrupted, repeat the same
command with `--resume`. The evaluator checks the scene JSON, selected
starts, supplied weights, camera, seed and horizon before continuing.
Keep the scene assets unchanged. A failed render or physics error leaves
the current trial unscored. Restarting retries it with the same seed.

Once all trials finish, the file includes success rates per pose and the
mean over the seven shifted poses. The nominal view has zero yaw.
The shifts are yaw −15°, −30°, −45° and −60°, yaw +20° with pitch +10°,
pitch +15°, and 1.2× camera distance.

The controller queries every two commands. The croissant must stay in the
heating region with the door open at least 1.4 radians for ten consecutive
checks. Both bottles must stand on the table within 15° of vertical for
0.5 seconds, moving at most 1 cm and rotating at most 5° during the hold.
