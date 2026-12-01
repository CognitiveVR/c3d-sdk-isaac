"""Isaac Lab 3.0.0's replay_demos.py, run as it is, with one fix for --validate_states, to check imported datasets:
EpisodeData.get_state keeps a leading dimension (episode_data.py:139, keep_dim=True), so compare_states (replay_demos.py:117) compares a (1, n)
dataset state with the runtime's (n,) and raises "State shape ... don't match" on every dataset. Here the dataset state
loses that dimension; nothing else changes. It needs Kit's window (--viz kit): replay_demos.py opens a keyboard.

    OMNI_KIT_ACCEPT_EULA=YES ~/IsaacLab-3.0.0/.venv/bin/python tools/replay_validate.py --task <task> \
        --dataset_file <imported.hdf5> --validate_states --viz kit --num_envs 1"""
import os
import runpy
import sys
from pathlib import Path

from isaaclab.utils.datasets import episode_data as ED

_get_state = ED.EpisodeData.get_state


def get_state(self, index):
    s = _get_state(self, index)
    return None if s is None else ED._index_nested(s, 0, keep_dim=False)


ED.EpisodeData.get_state = get_state
script = str(Path(os.environ.get("ISAACLAB", Path.home() / "IsaacLab-3.0.0")) / "scripts/tools/replay_demos.py")
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
