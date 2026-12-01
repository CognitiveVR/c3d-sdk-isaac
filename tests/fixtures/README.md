# Test fixtures

Real files from both recorders, made on Isaac Sim 6.2 / Isaac Lab 3.0.0 (RTX 3060) with the scripts in `tools/fixtures/`. Each recorder's folder looks as a user's would. What the recording script knew goes in `truth/`, never in the recorder's folder.

## Isaac Lab datasets (`isaac_lab/`)

Written by Isaac Lab's own recorder (`ActionStateRecorderManagerCfg`, export mode all, `env_name` set as `record_demos.py` sets it), driven by `tools/fixtures/record_isaaclab.py`.

| File | Task | Backend | Episodes | Use |
|---|---|---|---|---|
| `stack_physx.hdf5` | `IsaacContrib-Stack-Cube-Franka-IK-Rel` (actions from NVIDIA's demos 0, 1, 12, 13, 14) | PhysX | 5 | gate; robot + 3 rigid objects |
| `anymal_physx.hdf5` | `Isaac-Velocity-Rough-AnymalD` (random actions, 4 s episodes) | PhysX | 3 | gate; joint order picked from the data; terrain without a seed |
| `anymal_newton.hdf5` | same | Newton | 3 | joint order picked from the data |
| `lift_franka.hdf5` | `IsaacContrib-Lift-Cube-Franka` (random) | PhysX (task default) | 3 | gate |
| `reach_ur10.hdf5` | `Isaac-Reach-UR10` (random) | Newton (task default) | 5 | gate |
| `h1_flat.hdf5` | `Isaac-Velocity-Flat-H1` (random) | Newton (task default) | 10 | gate; humanoid |
| `drawer_physx.hdf5`, `drawer_newton.hdf5` | `Isaac-Open-Drawer-Franka` (random) | PhysX, Newton | 2 each | refusal case: the cabinet's joint order can't be told from the data |
| `stack_visuomotor.hdf5` | `IsaacContrib-Stack-Cube-Franka-IK-Rel-Visuomotor` (random, `env.episode_length_s=3.0`, 120 steps) | PhysX | 2 of 60 steps | camera images in `obs/table_cam` and `obs/wrist_cam`, 200 × 200 RGB, one camera fixed and one on the hand |

No episode reaches success: random actions, and NVIDIA's old stacking demos don't stack in 3.0. Tasks with no success termination (the velocity tasks) store `success=False` for every episode.

## Episode Recorder files (`episode_recorder/<folder>/`)

Made the way a user makes them in the window: Export Scene, a session on everything target discovery finds under `/World`, three episodes of 240 samples at 60 Hz, the window's defaults (pose backend `usd`), `success=True` on stop. Driven by `tools/fixtures/record_episode_recorder.py`: each joint swings about its start inside its limits.

| Folder | Robot (Isaac Sim asset) | Articulation track | Separate rigid bodies | Use |
|---|---|---|---|---|
| `franka_blocks` | Isaac Lab's Franka + 3 blocks | `/World/Franka`, 12 links | 3 blocks | gate |
| `ur10` | `Robots/UniversalRobots/ur10/ur10.usd` | `/World/UR10/root_joint` (a joint), 9 links | 8: its own links again | gate; links recorded twice |
| `gen3` | `Robots/Kinova/Gen3/gen3n7_instanceable.usd` | `/World/Gen3`, 10 links | none | gate; continuous joints |
| `go2` | `Robots/Unitree/Go2/go2.usd`, variant `Physics=physx` | `/World/Go2/base`, 1 link | 16: its legs | gate; floating base; a robot split across tracks |
| `h1` | `Robots/Unitree/H1/h1.usd` | `/World/H1`, 26 links | none | gate; floating base, humanoid |
| `franka_no_snapshot` | as `franka_blocks`, no Export Scene | `/World/Franka` | 3 blocks | refusal case: no stage snapshot |
| `franka_pick_place` | Isaac Sim's Franka Pick Place example (Robotics Examples › Manipulation), recorded in the window by hand on 2026-11-18; episode 3 of 4 kept | `/World/robot`, 12 links | the cube; the ground plane's Xform, its mesh and its collision plane, as xforms | Export Scene after a run, so the snapshot holds the arm away from 0; a cube coloured by displayColor alone; each link's visual mesh twice in the USD; a DomeLight. Not in the gate |
| `session_never_opened` | Isaac Sim's palletizing example, 2026-11-19: Open Session failed (a bin found at Discover was gone), leaving this file | none | none | an empty `episodes` group and no `manifest`; listed as not uploaded, never queued. Not a recording: `test_fixtures.py` leaves it out |

The `go2` file was re-made on 2026-11-16 so Go2 stands in all three episodes (base 0.29–0.39 m, tilted at most 12°): it starts in the pose Isaac Lab's Go2 config stands it in, swings half as far, and its base goes back where it started at each episode. From the asset's own pose, or with the full swing, it falls over within 2 s. Go2's `Physics` variant is `None` by default: without `Physics=physx` its stage has no articulation, and the recorder finds nothing to record.

## Answer keys (`truth/`)

| File | Holds |
|---|---|
| `<isaac lab file>.truth.json` | the task, physics config, sim dt and decimation, each articulation's `joint_names` and `body_names` in the backend's order |
| `<episode recorder folder>.truth.npz` | `dof_names`, and per episode the commanded targets and the joint positions the articulation reported after every physics step (`ep<i>_commanded`, `ep<i>_actual`) |
| `ref_<task>__<backend>.json` | Isaac Lab's joint names, limits and defaults for that task on that backend (the joint-order rule's answer key) |
| `stack_visuomotor.cameras.npz` | what Isaac Lab reported after the first reset and after each step (entry t is the moment behind the t-th `obs` frame): `table_cam_pos`/`_quat` (Isaac Lab's camera pose, ROS axes, xyzw); for `wrist_cam`, the physics pose of the body it hangs on (`_body_pos`/`_body_quat`, `_body` = `panda_hand`) and the camera's transform in it as spawned (`_local`, OpenGL axes), since Isaac Lab's own pose for a camera on a link stays where the asset was authored; each camera's first 8 images (`_rgb`) |

## Model builder outputs (`models/<robot>/`)

What NVIDIA's tools made of three assets, for testing the rig step without Isaac Sim: `converter.gltf` (Asset Converter, JSON only: the rig step never reads the buffer), `exporter.urdf` (USD-to-URDF exporter), and `rigged.gltf`, the rig step's first rig of the two (JSON only).

| Folder | Asset |
|---|---|
| `franka` | Isaac Lab's `FrankaEmika/franka_panda.usda`, variants `Physics=physx`, `Colliders=primitives` |
| `anymal_d` | Isaac Lab's `ANYbotics/ANYmal-D/anymal_d.usd` |
| `sektion_cabinet` | `Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd` |

## Materials (`materials/`)

Small MDL files of our own for the material bake, one of each kind the Asset Converter writes white: `Orange.mdl` (a ready-made OmniPBR material in its own file), `Glow.mdl` (black and glowing, as Isaac's warehouse lamps), `Textured.mdl` (its colour a texture read in its own code, as Unreal-made files do) and `Plain.mdl` (hand-written, a plain colour). The tests write their textures.

## Gateway conformance (`conformance/events/`)

The ingest gateway's own fixtures for `POST /v0/capnp/events`, copied unchanged from the gateway's conformance suite: each `.bin` body with the status (and, for a `400`, the exact message) the gateway answers. The session code's local copy of the gateway's rules must answer the same.

## Re-make

From `~/IsaacLab-3.0.0`, with `OMNI_KIT_ACCEPT_EULA=YES`:

```bash
.venv/bin/python <repo>/tools/fixtures/record_isaaclab.py --task Isaac-Reach-UR10 \
    --out <repo>/tests/fixtures/isaac_lab --name reach_ur10 --steps 650 env.episode_length_s=4.0
.venv/bin/python <repo>/tools/fixtures/record_episode_recorder.py --out <repo>/tests/fixtures/episode_recorder/go2 \
    --robot Isaac/Robots/Unitree/Go2/go2.usd --name Go2 --height 0.45 --variant Physics=physx --snapshot \
    --joint-pos '{".*L_hip_joint": 0.1, ".*R_hip_joint": -0.1, "F[LR]_thigh_joint": 0.8, "R[LR]_thigh_joint": 1.0, ".*_calf_joint": -1.5}' \
    --swing 0.5 --reset-base
```

Add `physics=newton_mjwarp` or `physics=isaacsim_physx` to pick a backend. Stacking doesn't run on Newton in Isaac Lab 3.0. Never name an output folder `isaaclab` next to the scripts: Python would import it as the `isaaclab` package.
