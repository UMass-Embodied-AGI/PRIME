from dataclasses import dataclass, fields, replace
from types import SimpleNamespace
import zlib


def stereo_depth_noise(value, episode_key):
    """The seed is derived from ``episode_key``, so an episode gets the same noise whichever model runs it."""
    from agent_runtime.measurement import StereoDepthNoise
    if not isinstance(value, dict):
        raise ValueError('benchmark.depth_noise must be an object')
    required = {f.name for f in fields(StereoDepthNoise)} - {'seed'}
    missing, unknown = sorted(required - set(value)), sorted(set(value) - required)
    if missing or unknown:
        raise ValueError(f'benchmark.depth_noise: missing fields {missing}, unknown fields {unknown} '
                         '(every field is explicit; the seed is derived from the episode)')
    seed = zlib.crc32(episode_key.encode())
    return StereoDepthNoise(seed=seed, **value)


def edge_filter(value):
    from agent_runtime.measurement import DepthEdgeFilter
    if not isinstance(value, dict):
        raise ValueError('benchmark.depth_edge_filter must be an object')
    required = {f.name for f in fields(DepthEdgeFilter)}
    missing, unknown = sorted(required - set(value)), sorted(set(value) - required)
    if missing or unknown:
        raise ValueError(f'benchmark.depth_edge_filter: missing fields {missing}, unknown fields {unknown}')
    return DepthEdgeFilter(**value)


@dataclass(frozen=True)
class DepthSensorOptions:
    # StereoDepthNoise fields except seed
    depth_noise: dict
    # A briefing sentence about the depth sensor, given verbatim
    sensor_briefing: str
    # DepthEdgeFilter fields, applied after the noise
    depth_edge_filter: dict

    def check_depth_sensor(self):
        stereo_depth_noise(self.depth_noise, '')
        edge_filter(self.depth_edge_filter)
        if not isinstance(self.sensor_briefing, str) or not self.sensor_briefing.strip():
            raise ValueError('benchmark.sensor_briefing must be a nonempty string')


def install_depth_sensor(env, options, episode_key, briefing):
    env.scene_variation = SimpleNamespace(depth_noise=stereo_depth_noise(options.depth_noise, episode_key),
                                          depth_edge_filter=edge_filter(options.depth_edge_filter))
    return {**briefing, 'depth_sensor': options.sensor_briefing}


def check_mask_dilation(value):
    if type(value) is not int or value < 0:
        raise ValueError('benchmark.robot_mask_dilation_px must be a nonnegative integer (pixels)')


def parse_task_notes(value):
    if not isinstance(value, list) or not value or any(not isinstance(n, str) or not n.strip() for n in value):
        raise ValueError('benchmark.task_notes must be a nonempty list of nonempty strings')
    return tuple(n.strip() for n in value)


@dataclass(frozen=True)
class LiberoConfig(DepthSensorOptions):
    # control steps at 20 Hz; the session uses the smaller of this and the agent's max_control_steps
    max_control_steps: int
    # Sentences given verbatim as the system prompt's task_notes field, after the task
    task_notes: list
    # Dilation (pixels) of the robot mask before the observed-cloud export removes the robot, so flying depth pixels
    # at its silhouette go too.
    robot_mask_dilation_px: int
    # per episode (eval_config.EPISODE_FIELDS); the defaults only serve validating the eval file's benchmark block
    suite: str = 'libero_spatial'
    task_id: int = 0
    init_state_index: int = 0

    def __post_init__(self):
        check_mask_dilation(self.robot_mask_dilation_px)
        if self.suite not in {'libero_spatial', 'libero_object', 'libero_goal', 'libero_10'}:
            raise ValueError('Unknown LIBERO suite')
        for name in ('task_id', 'init_state_index', 'max_control_steps'):
            value = getattr(self, name)
            if type(value) is not int or value < (1 if name == 'max_control_steps' else 0):
                raise ValueError(f'benchmark.{name} must be a valid nonnegative integer (max_control_steps > 0)')
        if self.init_state_index >= 50:
            raise ValueError('benchmark.init_state_index must be below 50 (LIBERO has 50 initial states per task)')
        self.check_depth_sensor()
        object.__setattr__(self, 'task_notes', parse_task_notes(self.task_notes))


@dataclass(frozen=True)
class RobodojoConfig(DepthSensorOptions):
    # As LiberoConfig.robot_mask_dilation_px.
    robot_mask_dilation_px: int
    # As LiberoConfig.task_notes.
    task_notes: list

    def __post_init__(self):
        check_mask_dilation(self.robot_mask_dilation_px)
        object.__setattr__(self, 'task_notes', parse_task_notes(self.task_notes))
        self.check_depth_sensor()


@dataclass(frozen=True)
class RobolabConfig(DepthSensorOptions):
    # RoboLab's instruction fields shown to the agent (RoboLab's --instruction-type)
    instruction_type: list[str]
    # episodes per task (RoboLab's --num-runs)
    num_runs: int
    # As LiberoConfig.task_notes.
    task_notes: list
    # As LiberoConfig.robot_mask_dilation_px.
    robot_mask_dilation_px: int

    def __post_init__(self):
        check_mask_dilation(self.robot_mask_dilation_px)
        object.__setattr__(self, 'task_notes', parse_task_notes(self.task_notes))
        self.check_depth_sensor()
        if type(self.num_runs) is not int or self.num_runs < 1:
            raise ValueError('benchmark.num_runs must be an integer >= 1')
        fields = self.instruction_type
        if (not isinstance(fields, list) or not fields
                or any(not isinstance(f, str) or not f for f in fields)):
            raise ValueError('benchmark.instruction_type must be a nonempty list of RoboLab instruction fields')


BACKENDS = {'libero': LiberoConfig, 'robodojo': RobodojoConfig, 'robolab': RobolabConfig}


def validate_config(value):
    if not isinstance(value, dict) or value.get('backend') not in BACKENDS:
        raise ValueError('benchmark.backend must be one of ' + ', '.join(BACKENDS))
    return BACKENDS[value['backend']](**{k: v for k, v in value.items() if k != 'backend'})


def create(config):
    backend = config.benchmark.get('backend')
    if backend == 'robodojo':
        return create_robodojo(config)
    if backend == 'robolab':
        return create_robolab(config)
    return create_libero(config)


def create_libero(config):
    options = validate_config(config.benchmark)
    if config.robot != 'panda' or config.embodiment != 'libero_panda':
        raise ValueError('LIBERO currently supports robot=panda, embodiment=libero_panda')
    from .libero import LiberoFrankaAdapter, LiberoSimEnv
    # robosuite's horizon also counts LIBERO's 10 stabilization steps; 10 more are spare
    env = LiberoSimEnv(options.suite, options.task_id, options.init_state_index, image_size=tuple(config.image_size),
                       horizon=options.max_control_steps + 20)
    try:
        robot = LiberoFrankaAdapter(env)
        kind, height = env.support_surface()
    except BaseException:
        env.close()
        raise
    env.task_notes = list(options.task_notes)
    env.robot_mask_dilation_px = options.robot_mask_dilation_px
    briefing = {**config.environment_briefing,
                'table_surface': f'For this task the {kind} the objects rest on is the horizontal plane '
                                 f'z={height:.3f} in robot-base coordinates.'}
    briefing = install_depth_sensor(env, options, f'{options.suite}/{options.task_id}/{options.init_state_index}',
                                    briefing)
    return env, robot, replace(config, task=env.task.definition.id, environment_briefing=briefing,
                               max_control_steps=min(config.max_control_steps, options.max_control_steps))


def create_robodojo(config):
    from .robodojo import ATTACHED, RobodojoEnvironment
    from .robodojo_x5 import X5Adapter
    options = validate_config(config.benchmark)
    if config.robot != 'x5' or config.embodiment != 'robodojo_x5':
        raise ValueError('RoboDojo currently supports robot=x5, embodiment=robodojo_x5')
    if 'task_env' not in ATTACHED:
        raise RuntimeError('No RoboDojo episode attached: run inside RoboDojo through the PRIME_Code policy')
    env = RobodojoEnvironment(task_env=ATTACHED['task_env'], image_size=config.image_size)
    env.task_notes = list(options.task_notes)
    env.robot_mask_dilation_px = options.robot_mask_dilation_px
    robot = X5Adapter(env)
    mounts = robot.mounts_base()
    # RoboDojo gives its policies no table height
    briefing = {key: value for key, value in config.environment_briefing.items() if key != 'table_surface'}
    briefing['arms'] = ('Two identical arms, left and right, are mounted with their bases at ' + ' and '.join(
        f'[{mounts[side][0]:.2f}, {mounts[side][1]:.2f}, {mounts[side][2]:.2f}] ({side})' for side in robot.arms)
        + f' in robot-base coordinates. The {robot.default_arm} arm is the default arm.')
    if {'agentview', 'left_wrist', 'right_wrist'} <= set(config.observation_cameras):
        briefing['cameras'] = ('agentview is the head camera, fixed above the robot; left_wrist and right_wrist are on '
                               'the left and right arms\' hands.')
    layout = getattr(env.native, 'env_seeds', [None])[0]
    briefing = install_depth_sensor(env, options, f'{env.task.definition.id}/{layout}', briefing)
    # RoboDojo ends the episode at its own step limit; the session budget is the same number of control steps.
    return env, robot, replace(config, task=env.task.definition.id, environment_briefing=briefing,
                               max_control_steps=min(config.max_control_steps, int(env.native.step_lim)))


def create_robolab(config):
    from .robolab import ATTACHED, RobolabEnvironment
    from .robolab_droid import DroidAdapter
    options = validate_config(config.benchmark)
    if config.robot != 'droid' or config.embodiment != 'robolab_droid':
        raise ValueError('RoboLab currently supports robot=droid, embodiment=robolab_droid')
    if 'loop' not in ATTACHED:
        raise RuntimeError('No RoboLab episode attached: run inside RoboLab through integrations/robolab/run.py')
    loop = ATTACHED['loop']
    env = RobolabEnvironment(loop=loop, instruction=ATTACHED['instruction'], image_size=config.image_size)
    env.robot_mask_dilation_px = options.robot_mask_dilation_px
    robot = DroidAdapter(env)
    env.task_notes = list(options.task_notes)
    briefing = {k: v for k, v in config.environment_briefing.items() if k != 'table_surface'}
    briefing = install_depth_sensor(env, options, env.task.definition.id, briefing)
    # RoboLab ends the episode at its own time limit; the session budget is what remains of it in control steps.
    remaining = int(loop.env.max_episode_length) - loop.steps
    return env, robot, replace(config, task=env.task.definition.id, environment_briefing=briefing,
                               max_control_steps=min(config.max_control_steps, remaining))
