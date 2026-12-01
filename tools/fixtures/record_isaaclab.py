"""Test fixture: an Isaac Lab 3.0.0 recorder dataset, written by Isaac Lab's own recorder.

record_demos.py needs a teleop device, so this runner turns on the same recorder it uses (ActionStateRecorderManagerCfg,
or the task's demo_recorder_cfg_entry_point) and drives the env from a script. Export mode EXPORT_ALL; episodes are
exported by Isaac Lab itself on reset, with the success flag from the task's success termination.

  --actions_from <hdf5>  replay the actions of that dataset's demos, each from its initial state (reset_to), as
                         replay_demos.py does; with no time_out, as record_demos.py. Without it: random actions.

Physics backend: Isaac Lab's preset argument, e.g. `physics=newton_mjwarp`.

Beside the dataset, outside the recorder's folder: <name>.truth.json (each articulation's joint_names and body_names in
the backend's order, the physics config class, sim dt and decimation): the answer key the reader's tests check against.
A task with cameras (Isaac Lab 3.0 turns camera rendering on by itself) also gets <name>.cameras.npz, entry t taken
after the first reset or after step t, the moment behind the t-th frame the recorder writes in `obs` (obs is recorded
before each step): each camera's pose as Isaac Lab reports it (`data.pos_w` less the env origin,
`data.quat_w_ros`, xyzw), right for a camera that doesn't move; for one on a robot link, the physics pose of that rigid
body (`body_link_pose_w`) and the camera prim's transform in it as spawned (USD, OpenGL axes); and the camera's rgb
output at the first few entries, to check which state each frame shows.

Run from ~/IsaacLab-3.0.0:
  OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python <this file> --task <task> --out <dir> --name <file stem> [--steps N]
      [--actions_from <hdf5> --demos 0,1,2] [env.episode_length_s=4.0] [physics=newton_mjwarp]
"""
import argparse
import contextlib
import json
import os
import sys

import gymnasium as gym
import torch
from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--out", required=True, help="the recorder's export folder")
parser.add_argument("--name", required=True, help="dataset file stem")
parser.add_argument("--steps", type=int, default=600, help="env steps (random actions)")
parser.add_argument("--actions_from", default=None)
parser.add_argument("--demos", default="0,1,2,3,4")
parser.add_argument("--truth_dir", default=None, help="where <name>.truth.json goes (default: <out>/../truth)")
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=[])
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args

OUT = os.path.abspath(args_cli.out)
STEM = os.path.join(args_cli.truth_dir or os.path.join(os.path.dirname(OUT), "truth"), args_cli.name)
os.makedirs(os.path.dirname(STEM), exist_ok=True)
H5 = os.path.join(OUT, args_cli.name + ".hdf5")
os.makedirs(OUT, exist_ok=True)


def say(msg):
    print(f"[fixture] {msg}", flush=True)


def probe(label):
    """The finished-file check is settled; fixtures no longer probe."""


env_cfg, _ = resolve_task_config(args_cli.task, "")
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg  # noqa: E402
from isaaclab.managers import DatasetExportMode  # noqa: E402
from isaaclab_rl.entrypoints.common import apply_env_overrides  # noqa: E402

apply_env_overrides(args_cli, env_cfg)
env_cfg.scene.num_envs = 1
args_cli.device = env_cfg.sim.device
entry = gym.spec(args_cli.task.split(":")[-1]).kwargs.get("demo_recorder_cfg_entry_point")
if entry is None:
    env_cfg.recorders = ActionStateRecorderManagerCfg()
else:
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    env_cfg.recorders = load_cfg_from_registry(args_cli.task, "demo_recorder_cfg_entry_point")
env_cfg.recorders.dataset_export_dir_path = OUT
env_cfg.recorders.dataset_filename = args_cli.name
env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_ALL
env_cfg.env_name = args_cli.task.split(":")[-1]  # as record_demos.py; a script that skips this writes env_name ""
if args_cli.actions_from:
    env_cfg.terminations.time_out = None  # as record_demos.py: a demo runs until success or its actions end
say(f"task {args_cli.task}, physics {type(env_cfg.sim.physics).__name__}, recorder "
    f"{type(env_cfg.recorders).__name__}, dt {env_cfg.sim.dt}, decimation {env_cfg.decimation}")

with launch_simulation(env_cfg, args_cli):
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    scene = env.scene
    truth = {"task": args_cli.task, "physics": type(env_cfg.sim.physics).__name__,
             "sim_dt": env_cfg.sim.dt, "decimation": env_cfg.decimation,
             "articulations": {k: {"joint_names": list(a.joint_names), "body_names": list(a.body_names)}
                               for k, a in scene.articulations.items()},
             "rigid_objects": list(scene.rigid_objects.keys())}
    json.dump(truth, open(STEM + ".truth.json", "w"), indent=1)
    say(f"joint order: { {k: v['joint_names'] for k, v in truth['articulations'].items()} }")
    cams = {k: s for k, s in scene.sensors.items() if hasattr(s.data, "quat_w_ros")}
    cam_truth = {k: {"pos": [], "quat": [], "rgb": [], "body_pos": [], "body_quat": []} for k in cams}
    RGB_KEPT = 8
    # A camera on a robot link: Isaac Lab's camera pose (data.pos_w) reads the USD prim, which physics doesn't move, so
    # it stays where the asset was authored. The key keeps instead the physics pose of the rigid body the camera hangs
    # on (body_link_pose_w) and the camera prim's transform in that body as Isaac Lab spawned it (USD, OpenGL axes).
    cam_body = {}
    if cams:
        import numpy as np
        import isaaclab.sim as sim_utils
        from pxr import Gf, UsdGeom
        xf = UsdGeom.XformCache()
        stage = sim_utils.get_current_stage()
        for k, s in cams.items():
            def env0(pattern):  # the prim a scene path pattern names in env 0
                return next(x for x in sim_utils.find_matching_prim_paths(pattern) if "/env_0/" in x + "/")
            path = env0(s.cfg.prim_path)
            for an, art in scene.articulations.items():
                root = env0(art.cfg.prim_path)
                if not path.startswith(root + "/"):
                    continue
                p = path.rsplit("/", 1)[0]
                while p.startswith(root) and p.rsplit("/", 1)[1] not in art.body_names:
                    p = p.rsplit("/", 1)[0]
                if p.startswith(root):
                    rel = Gf.Transform(xf.GetLocalToWorldTransform(stage.GetPrimAtPath(path)) *
                                       xf.GetLocalToWorldTransform(stage.GetPrimAtPath(p)).GetInverse())
                    q = rel.GetRotation().GetQuat()
                    cam_body[k] = (an, art.body_names.index(p.rsplit("/", 1)[1]), p.rsplit("/", 1)[1],
                                   np.array([*rel.GetTranslation(), *q.GetImaginary(), q.GetReal()]))
        say(f"cameras on bodies: { {k: (v[0], v[2]) for k, v in cam_body.items()} }")

    def cam_record():
        """Each camera as Isaac Lab sees it now: the pose behind the next frame the recorder writes in obs."""
        origin = scene.env_origins[0].cpu().numpy()
        for k, s in cams.items():
            t = cam_truth[k]
            t["pos"].append(s.data.pos_w[0].cpu().numpy() - origin)
            t["quat"].append(s.data.quat_w_ros[0].cpu().numpy())
            if k in cam_body:
                an, i, _, _ = cam_body[k]
                bp = scene.articulations[an].data.body_link_pose_w.torch[0, i].cpu().numpy()
                t["body_pos"].append(bp[:3] - origin)
                t["body_quat"].append(bp[3:])
            if len(t["rgb"]) < RGB_KEPT and "rgb" in s.data.output:
                t["rgb"].append(s.data.output["rgb"][0, ..., :3].cpu().numpy())

    if not args_cli.actions_from:
        env.reset()  # with --actions_from, reset_to starts each demo (an extra reset would export an empty episode)
        if cams:
            cam_record()
    probe("env_running_no_export")
    first_export = [True]

    def after_step():
        if cams:
            cam_record()
        n = env.recorder_manager.exported_successful_episode_count + env.recorder_manager.exported_failed_episode_count
        if n >= 1 and first_export[0]:
            first_export[0] = False
            probe("after_first_export")

    if args_cli.actions_from:
        from isaaclab.utils.datasets import HDF5DatasetFileHandler
        src = HDF5DatasetFileHandler()
        src.open(args_cli.actions_from)
        names = list(src.get_episode_names())
        for d in [int(x) for x in args_cli.demos.split(",")]:
            ep = src.load_episode(names[d], env.device)
            env.reset_to(ep.get_initial_state(), torch.tensor([0], device=env.device), is_relative=True)
            actions = ep.data["actions"]
            done_at = None
            for k in range(actions.shape[0]):
                with torch.inference_mode():
                    _, _, terminated, truncated, _ = env.step(actions[k].reshape(1, -1).to(env.device))
                after_step()
                if bool(terminated[0]) or bool(truncated[0]):
                    done_at = k
                    break
            say(f"demo {names[d]}: {actions.shape[0]} actions, ended {'at step %d' % done_at if done_at is not None else 'when actions ran out'}")
        src.close()
        env.recorder_manager.record_pre_reset([0])  # export the last episode, as a reset would
    else:
        for k in range(args_cli.steps):
            a = 2 * torch.rand(env.action_space.shape, device=env.device) - 1
            with torch.inference_mode():
                env.step(a)
            after_step()
    say(f"exported: {env.recorder_manager.exported_successful_episode_count} succeeded, "
        f"{env.recorder_manager.exported_failed_episode_count} failed")
    if cams:
        import numpy as np
        keys = {f"{k}_{f}": np.asarray(v[f]) for k, v in cam_truth.items() for f in ("pos", "quat", "rgb")}
        for k, (_, _, body, local) in cam_body.items():
            keys.update({f"{k}_body_pos": np.asarray(cam_truth[k]["body_pos"]),
                         f"{k}_body_quat": np.asarray(cam_truth[k]["body_quat"]), f"{k}_local": local,
                         f"{k}_body": np.array(body)})
        np.savez_compressed(STEM + ".cameras.npz", **keys)
        say(f"cameras: {', '.join(cams)}, {len(next(iter(cam_truth.values()))['pos'])} poses each")
    probe("before_close")
    env.close()
    probe("after_close")
