"""Test fixture: an Isaac Sim 6.2 Episode Recorder file, made the way a user makes one in the window.

Stage: one robot from Isaac Sim's assets (optionally Isaac Lab's three blocks) on a ground. Then, as in Tools >
Replicator > Episode Recorder: optionally Export Scene (stage_snapshot.usd), open a session on everything target
discovery finds under /World (articulations + rigid bodies), record episodes, close. Recorder settings are the window's
defaults (SamplingConfig(), pose backend "usd"); episodes end with success=True, as the window's stop does.

The robot follows joint targets under physics: each joint swings about its starting position, inside its limits. A
floating-base robot is spawned at --height and moves as physics lets it. To keep a legged robot standing, start it in
the pose its Isaac Lab config stands it in (--joint-pos), swing less (--swing) and put its base back at each episode's
start (--reset-base): Go2 from the asset's own pose, or with the full swing, falls over. The answer key
(tests/fixtures/truth/<folder>.truth.npz) keeps what was commanded and the joint positions the articulation reported
after every physics step.

Run from ~/IsaacLab-3.0.0 (Isaac Sim 6.2 lives in its .venv):
  OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python <this file> --out <dir> --robot Isaac/Robots/Kinova/Gen3/gen3n7_instanceable.usd
      [--name Gen3] [--variant Physics=physx ...] [--height 0] [--blocks] [--snapshot] [--episodes 3] [--steps 240]
      [--joint-pos '{"<joint regex>": rad, ...}'] [--swing 1.0] [--reset-base]
"""
import argparse
import os

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, help="the recorder's output folder (created)")
ap.add_argument("--robot", required=True, help="robot USD path under Isaac Sim's asset root")
ap.add_argument("--name", default="Robot", help="the robot's prim name under /World")
ap.add_argument("--variant", action="append", default=[], help="VariantSet=choice on the robot prim")
ap.add_argument("--height", type=float, default=0.0, help="spawn height of the robot's root (m)")
ap.add_argument("--blocks", action="store_true", help="add Isaac Lab's three stacking blocks")
ap.add_argument("--snapshot", action="store_true", help="Export Scene before opening the session")
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--steps", type=int, default=240, help="physics steps per episode (60 Hz)")
ap.add_argument("--joint-pos", default=None,
                help='start pose as JSON {"<joint name regex>": rad}, as an Isaac Lab config writes joint_pos')
ap.add_argument("--swing", type=float, default=1.0, help="the swing's size, as a fraction of the default")
ap.add_argument("--reset-base", action="store_true", help="put the base back where it started at each episode")
ap.add_argument("--truth", default=None, help="answer key path (default: <out>/../../truth/<folder>.truth.npz)")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom, UsdPhysics  # noqa: E402

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.replicator.episode_recorder", True)

import omni.physics.tensors as tensors  # noqa: E402
from isaacsim.core.experimental.prims import Articulation  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.replicator.episode_recorder import (  # noqa: E402
    ArticulationRecordable, EpisodeRecorder, RigidBodyRecordable, SamplingConfig, export_stage_snapshot)
from isaacsim.replicator.episode_recorder.target_discovery import discover_all_under  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402

OUT = os.path.abspath(args.out)
os.makedirs(OUT, exist_ok=True)
BLOCKS = {"cube_1": ("blue_block", (0.4, 0.0, 0.0203)), "cube_2": ("red_block", (0.55, 0.05, 0.0203)),
          "cube_3": ("green_block", (0.60, -0.1, 0.0203))}


def say(msg):
    print(f"[fixture] {msg}", flush=True)


def place(prim, xyz):
    """Moves a referenced asset by a translate of its own, first in the op order. XformCommonAPI.SetTranslate fails,
    returning False, on assets that bring their own translate/orient/scale (Go2 does): the robot then stays where the
    asset puts it, its legs through the ground."""
    xf = UsdGeom.Xformable(prim)
    op = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "place")
    op.Set(Gf.Vec3d(*xyz))
    xf.SetXformOpOrder([op] + [o for o in xf.GetOrderedXformOps() if o.GetOpName() != op.GetOpName()])


def build_stage():
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")
    ground.CreateSizeAttr(1.0)
    ground.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    ground.AddScaleOp().Set(Gf.Vec3f(8, 8, 0.1))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    root = get_assets_root_path()
    robot = stage.DefinePrim(f"/World/{args.name}", "Xform")
    robot.GetReferences().AddReference(f"{root}/{args.robot}")
    place(robot, (0, 0, args.height))
    for v in args.variant:
        vs, choice = v.split("=", 1)
        if robot.GetVariantSets().HasVariantSet(vs):
            robot.GetVariantSets().GetVariantSet(vs).SetVariantSelection(choice)
    if args.blocks:
        for name, (usd, pos) in BLOCKS.items():
            p = stage.DefinePrim(f"/World/{name}", "Xform")
            p.GetReferences().AddReference(f"{root}/Isaac/Props/Blocks/{usd}.usd")
            place(p, pos)
    return stage


stage = build_stage()
for _ in range(20):
    app.update()
if args.snapshot:
    say(f"Export Scene -> {export_stage_snapshot(OUT)}")

recorder = EpisodeRecorder(OUT, file_prefix="episode", sampling=SamplingConfig())
arts, prims = discover_all_under("/World")
say(f"target discovery: articulations {arts}, rigid bodies {prims}")
for name, path in arts.items():
    recorder.add(ArticulationRecordable(group=f"state/{name}", prim_path=path))
for name, path in prims.items():
    recorder.add(RigidBodyRecordable(group=f"state/{name}", prim_path=path))

timeline = omni.timeline.get_timeline_interface()
timeline.play()
for _ in range(5):
    app.update()
art = Articulation(list(arts.values())[0])
base_pos, base_rot = (np.asarray(a.numpy()) for a in art.get_world_poses())
DOF = list(art.dof_names)
q_start = np.asarray(art.get_dof_positions().numpy()).reshape(-1)
if args.joint_pos:
    import json
    import re
    for pattern, v in json.loads(args.joint_pos).items():
        q_start[[i for i, n in enumerate(DOF) if re.fullmatch(pattern, n)]] = v
lo, hi = (np.asarray(a.numpy()).reshape(-1) for a in art.get_dof_limits())
prismatic = np.array([t == tensors.DofType.Translation for t in art.dof_types])
finite = np.isfinite(lo) & np.isfinite(hi) & (hi - lo < 1e6)
amp = np.where(prismatic, 0.3 * (hi - lo) / 2, np.minimum(0.35, np.where(finite, 0.3 * (hi - lo), 0.35)))
amp = np.where(finite | ~prismatic, amp, 0.0) * args.swing
center = np.where(finite, np.clip(q_start, lo + amp, hi - amp), q_start)
say(f"{len(DOF)} dofs {DOF}; physics dt {SimulationManager.get_physics_dt()}")


def targets(t, phase):
    return (center + amp * np.sin(2 * np.pi * (0.25 + 0.03 * np.arange(len(DOF))) * t + phase + np.arange(len(DOF)))).astype(np.float32)


h5 = recorder.open_session()
truth = []
for e in range(args.episodes):
    q0 = targets(0.0, e)
    if args.reset_base:
        art.set_world_poses(base_pos, base_rot)
        art.set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))
        art.set_dof_velocities(np.zeros((1, len(DOF))))
    art.set_dof_positions(q0.reshape(1, -1))
    art.set_dof_position_targets(q0.reshape(1, -1))
    for _ in range(3):
        app.update()
    t0 = SimulationManager.get_simulation_time()
    recorder.start_episode()
    cmd, act = [], []
    for k in range(args.steps):
        q = targets(SimulationManager.get_simulation_time() - t0, e)
        art.set_dof_position_targets(q.reshape(1, -1))
        app.update()
        cmd.append(q)
        act.append(np.asarray(art.get_dof_positions().numpy()).reshape(-1))
    recorder.end_episode(success=True)
    truth.append((np.array(cmd), np.array(act)))
    say(f"episode {e}: {args.steps} steps")
recorder.close_session()
timeline.stop()
TRUTH = args.truth or os.path.join(os.path.dirname(os.path.dirname(OUT)), "truth", os.path.basename(OUT) + ".truth.npz")
os.makedirs(os.path.dirname(TRUTH), exist_ok=True)
np.savez(TRUTH, dof_names=np.array(DOF),
         **{f"ep{i}_{k}": v for i, (c, a) in enumerate(truth) for k, v in (("commanded", c), ("actual", a))})
say(f"done: {h5}")
app.close()
