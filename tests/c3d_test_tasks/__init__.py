"""A user's own task package, for the tests: Isaac Lab's Reach UR10 registered again under an id of its own, so a file
naming that id can only be read once this package is in Task packages (the extension's tests), and an ANYmal-D rough
task whose generated terrain can be rebuilt (rough.py, test_models_local.py)."""
import gymnasium as gym
import isaaclab_tasks  # noqa: F401  (registers Isaac-Reach-UR10, whose config this task reuses)

TASK = "C3D-Test-Reach-UR10"
_reach = gym.spec("Isaac-Reach-UR10")
gym.register(id=TASK, entry_point=_reach.entry_point, disable_env_checker=True,
             kwargs={"env_cfg_entry_point": _reach.kwargs["env_cfg_entry_point"]})

ROUGH = "C3D-Test-Rough-AnymalD-Seeded"
gym.register(id=ROUGH, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}.rough:SeededRoughEnvCfg"})
