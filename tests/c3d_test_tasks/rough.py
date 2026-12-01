"""ANYmal-D on rough terrain, set up so its generated terrain can be rebuilt where the robot was: a seed on the
generator, the env's own seed, envs on a grid, one env. Seed 7 on 4x4 tiles picks 6 random_rough and 3
boxes tiles, the two kinds that draw their heights from the seeded NumPy and torch states."""
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.config.anymal_d.rough_env_cfg import AnymalDRoughEnvCfg


@configclass
class SeededRoughEnvCfg(AnymalDRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.seed = 42
        self.scene.num_envs = 1
        self.scene.terrain.use_terrain_origins = False
        self.curriculum.terrain_levels = None
        self.scene.terrain.terrain_generator = self.scene.terrain.terrain_generator.replace(
            seed=7, num_rows=4, num_cols=4, curriculum=False)
