"""Record evaluation rollouts of a saved agent in the rollout file format that the metric scripts read.

Works with the team fork's GAIL and InfoGAIL agents (detected from the pkl content) and with a policy that takes a
continuous condition vector appended to the observation (--cond_file). The fork is not changed: auto-reset is
switched off on the env instance only. Run it in the Python environment that has the fork installed (JAX + MJX).

What a run does
  * E parallel envs, one episode each, `--seconds` long (default 20 s = 2000 frames at 100 Hz).
  * Every condition starts from the same E reset states (env e's start depends only on --seed, e and the trajectory
    file, printed as [traj]).
  * Deterministic actions (mean of the Gaussian policy) unless --stochastic.
  * Observation normalisation frozen at the saved statistics (the fork's RunningMeanStd would otherwise update on
    every call). The policy of one env does not depend on the other envs in the batch.
  * No auto-reset. The env keeps stepping past its 1000-step horizon and past the end of the reference clip; its
    'done' flag is recorded as env_done (information only).
  * fall = env absorbing flag (pelvis height outside the data range +-0.3 m) OR pelvis tilt > 30 deg OR a
    non-finite state. alive[t] is True until the first fall frame (that frame and all later ones are False).
    The env's root-rotation termination is switched off here, so turning is never a fall (with the straightened
    training file it would otherwise end an episode about 68 deg from +x).
  * Same agent, --seed and --n_envs on the same machine give identical arrays (meta_json timings differ) on a CPU, or
    on a GPU with XLA_FLAGS=--xla_gpu_deterministic_ops=true; without that flag two GPU recordings part after about
    0.4 s. Another --n_envs gives the same start states for the first envs but not bit-identical trajectories
    (rounding depends on the batch size), so compare conditions within one file, not across files with different E.

Usage (python -X utf8 rollout_eval.py ...)
  --agent InfoGAILJax_saved.pkl --seed 0 --out infogail_s0.npz                    one condition per code
  --agent seed2/InfoGAILJax_saved.pkl --train-seed 2 --seed 0 --out infogail_t2.npz   label the training seed
  --agent multi/InfoGAILJax_saved.pkl --train_seed_index 2 --seed 0 --out infogail_t2.npz   a pkl with n_seeds > 1:
                                                       the index is required (train_seed defaults to it)
  --agent InfoGAILJax_saved.pkl --seed 0 --code-map code0=neutral,code1=stomp --out infogail_s0.npz
  --agent GAILJax_saved.pkl --seed 0 --out gail_s0.npz                            one condition, d = 0
  --agent LANG.pkl --cond_file conds.json --seed 0 --out lang_s0.npz              named condition vectors
  --agent ... --alpha-grid code0,code1,11 --out alpha.npz                         interpolation, alpha 0..1
  --agent ... --switch code0,code1,10 --switch code1,code0,10 --out switch.npz    condition changes at 10 s
  --agent ... --probe                                                             load check only, no output
FROM/TO in --alpha-grid and --switch are condition names (code0, code1, or names from --cond_file), or a style
(neutral / stomp) when exactly one base condition has that target style.

--cond_file formats
  JSON: [{"name": "neutral_t0", "vector": [...], "target_style": "neutral", "text": "walk normally",
          "group": "train_template"}, ...]   (or {"conditions": [...]}; target_style, text, group are optional)
  NPZ:  cond (K,d) float, cond_names (K,) str, optional target_style / text / cond_group (K,) str.

InfoGAIL codes have no names. Map them to styles on a calibration run with another seed, never on the test run:
  python rollout_eval.py --agent A.pkl --seed 1000 --out calib_s1000.npz        (fork environment)
  python map_codes.py calib_s1000.npz --out code_map.json                        (metrics environment)
  python rollout_eval.py --agent A.pkl --seed 0 --code-map code_map.json --out test_s0.npz
  (or record the test run without --code-map and give code_map.json to evaluate.py instead)
--code-map takes code0=neutral,code1=stomp, the METHOD@SEED:code0=... line printed by map_codes.py, or its JSON
file; a map calibrated with the same --seed as this run, or (JSON) for another training seed, is refused, and a JSON
file without a map of this agent gives a warning (a map belongs to the agent with the same agent_sha1; an older map
without one, to the same absolute agent path; a file name alone is not enough). The map entry used (seed, margin,
stability, warnings, and agent_match: whether the map is of this agent) is written to meta_json.code_map, and
evaluate.py prints it in the report notes, with a warning when the map is of another agent or cannot be told.

Output (.npz, loads with allow_pickle=False). K conditions, T frames, E envs.
  qpos float32 (K,T,E,26), qvel float32 (K,T,E,25)   frame 0 = reset state, frame t = state after t control steps,
                                                       time of frame t = t / fps
  absorbing bool (K,T,E)        env terminal flag of that frame (False at frame 0)
  alive bool (K,T,E)            True up to and including the last frame before the first fall
  cond float32 (K,T,d)          condition given to the policy at frame t (picks the action from frame t to t+1)
  cond_names, target_style, text str (K,);  switch_step int (K,) (-1 = none);  alpha float (K,) (NaN = none)
  start_clip, start_frame int (E,)   reference clip / frame (at the control rate) of the reset state
  fps float; method str; seed int (rollout seed = --seed); agent_path str, traj_path str (file names only)
  agent_sha1, traj_sha1 str     extra: sha1 of the agent pkl and of the --traj file (identity without a path)
  train_seed int                extra: training seed of the policy (--train-seed, default --train_seed_index);
                                evaluate.py groups seeds by it
  env_done bool (K,T,E)         env done flag (fall, horizon, clip end); information only
  cond_group str (K,)           extra: group label from --cond_file ('alpha' / 'switch' for those conditions)
  interp_group str (K,)         extra: 'FROM>TO' for alpha conditions, '' otherwise
  meta_json str                 extra: env / agent / version / timing details as JSON
  No local path is written: paths in argv, notes, the code-map and cond-file arguments and the agent's stored
  training-data path (env.agent_traj_path, with env.agent_traj_sha1) become file names.
  optional: actions float32 (K,T,E,19) with --save-actions; q_logits float32 (K,T,E,n) with --save-q-logits
            (InfoGAIL posterior; diagnostics only, never a metric)

Loading a pkl from another machine: the default loader tries the fork's own load_agent and, if that fails (other
JAX / flax / numpy versions), a portable loader that needs only the config, the policy parameters and the
normalisation statistics from the pkl: JAX arrays are read back as numpy arrays, flax / JAX / optax / omegaconf /
fork objects become inert stubs, and the layer sizes come from the parameter shapes. It rebuilds the fork's
ActorCritic (and the InfoGAIL posterior); another network class needs the native loader (--algo module:Class).
If neither works, run this script on the training machine and send the npz.
"""
import argparse
import importlib
import json
import math
import os
import pickle
import platform
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import rollout_io

HERE = Path(__file__).resolve().parent
DEFAULT_TRAJ = HERE.parent.parent / 'h1_style_data' / 'data' / 'h1_neutral_march_100hz.npz'
STYLES = ('neutral', 'stomp', 'unknown')


def training_traj(exp):
    """Trajectory for reset states and termination when --traj is not given: the agent's own training file. Agents of
    the current training patch save its repository-relative path and sha1; the file is looked up there and in
    h1_style_data/data/, by sha1. Agents without a saved sha1 get DEFAULT_TRAJ, as before. A policy started from
    another file's states would start in poses it never saw: the straightened file faces +x, the original one faces
    every direction."""
    stored, stored_sha1 = exp.get('custom_traj_path', None), exp.get('custom_traj_sha1', None)
    if not stored_sha1:
        return DEFAULT_TRAJ.resolve()
    sha1 = str(stored_sha1).lower()
    places = [HERE.parent.parent / str(stored)] if stored and not os.path.isabs(str(stored)) else []
    places += sorted(DEFAULT_TRAJ.parent.glob('*.npz'))
    for p in places:
        if p.is_file() and rollout_io.sha1_file(p) == sha1:
            return p.resolve()
    raise FileNotFoundError(f'the agent was trained on {rollout_io.file_name(stored) or "a trajectory"} (sha1 '
                            f'{sha1[:12]}), which is not in h1_style_data/data/: give that file with --traj')


TILT_LIMIT_DEG = 30.0


# ------------------------------------------------------------------------------------------------ pkl loading
class _Stub:
    """Stand-in for a class from the pkl that evaluation does not need (flax module internals, fork classes)."""
    stub_of = '?'

    def __new__(cls, *args, **kwargs):
        obj = object.__new__(cls)
        obj.__dict__['args'] = args
        obj.__dict__['state'] = None
        return obj

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__['state'] = state

    def fields(self):
        st = self.state
        if isinstance(st, tuple) and len(st) == 2 and all(s is None or isinstance(s, dict) for s in st):
            out = dict(st[0] or {})
            out.update(st[1] or {})
            return out
        return dict(st) if isinstance(st, dict) else {}

    def __repr__(self):
        return f'<stub of {self.stub_of}>'


_STUBS = {}


def _stub_class(module, name):
    key = f'{module}.{name}'
    if key not in _STUBS:
        _STUBS[key] = type(f'Stub_{name}', (_Stub,), {'stub_of': key})
    return _STUBS[key]


def _rebuild_array(fun, args, arr_state, *rest):
    """Replacement for jax._src.array._reconstruct_array: returns the numpy array (no JAX needed)."""
    a = fun(*args)
    a.__setstate__(arr_state)
    return a


def _as_dict(*args, **kwargs):
    return dict(*args, **kwargs)


class _PortableUnpickler(pickle.Unpickler):
    """Reads a fork pkl without the fork's or flax's classes: arrays come back as numpy, flax modules and other
    classes as stubs that keep their fields. numpy 1.x / 2.x module names are mapped onto each other."""

    def find_class(self, module, name):
        if module.startswith(('jax', 'jaxlib')) and 'reconstruct' in name:
            return _rebuild_array
        if module == 'flax.core.frozen_dict' and name == 'FrozenDict':
            return _as_dict
        if module.startswith('numpy'):
            try:
                return super().find_class(module, name)
            except (ImportError, AttributeError):
                alt = (module.replace('numpy._core', 'numpy.core') if module.startswith('numpy._core')
                       else module.replace('numpy.core', 'numpy._core'))
                return super().find_class(alt, name)
        if module.startswith(('flax', 'loco_mujoco', 'jax', 'jaxlib', 'optax', 'distrax', 'omegaconf')):
            return _stub_class(module, name)
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            return _stub_class(module, name)


def read_pkl_portable(path):
    with open(path, 'rb') as f:
        return _PortableUnpickler(f).load()


@dataclass
class Agent:
    kind: str                    # 'infogail' | 'gail' | 'continuous'
    loader: str                  # 'native' | 'portable'
    config: object               # OmegaConf DictConfig
    network: object              # flax module (ActorCritic or the method's own network)
    params: object
    run_stats: object
    posterior: object = None     # InfoGAIL Q(c|s) network (diagnostics only)
    post_params: object = None
    post_run_stats: object = None
    class_name: str = ''
    notes: list = field(default_factory=list)
    traj_from: str = ''          # how the trajectory file was chosen (printed as [traj])


def _native_class(algo, kind_guess, path):
    if algo and ':' in algo:
        mod, cls_name = algo.split(':', 1)
        return getattr(importlib.import_module(mod), cls_name)
    from loco_mujoco.algorithms import InfoGAILJax, GAILJax, AMPJax
    name = Path(path).name
    if algo == 'infogail' or (algo in ('auto', None) and kind_guess == 'infogail'):
        return InfoGAILJax
    if name.startswith('AMPJax'):
        return AMPJax
    if algo == 'gail' or (algo in ('auto', None) and kind_guess == 'gail'):
        return GAILJax
    return None


def _guess_kind(raw, path):
    """Class for the native loader: InfoGAIL if the pkl has a posterior (also a method derived from InfoGAIL without
    n_codes), GAIL if it has a discriminator (or by file name), else unknown (the final kind is decided from the
    policy's input width once the env exists)."""
    conf = raw.get('agent_conf', {}) if isinstance(raw, dict) else {}
    if conf.get('posterior') is not None:
        return 'infogail'
    if Path(path).name.startswith(('GAILJax', 'AMPJax')) or conf.get('discriminator') is not None:
        return 'gail'
    return 'unknown'


def load_native(path, cls):
    agent_conf, agent_state = cls.load_agent(str(path))
    ts = agent_state.train_state
    post = getattr(agent_conf, 'posterior', None)
    pts = getattr(agent_state, 'post_train_state', None)
    return dict(config=agent_conf.config, network=agent_conf.network, params=ts.params, run_stats=ts.run_stats,
                posterior=post, post_params=None if pts is None else pts.params,
                post_run_stats=None if pts is None else pts.run_stats, class_name=cls.__name__)


def _dense_sizes(tree):
    """Output sizes of Dense_0 .. Dense_n of a FullyConnectedNet parameter dict."""
    keys = sorted((k for k in tree if k.startswith('Dense_')), key=lambda k: int(k.split('_')[1]))
    return [int(np.asarray(tree[k]['kernel']).shape[-1]) for k in keys]


def _field(fields, key, kind, default):
    v = fields.get(key)
    return v if isinstance(v, kind) and not isinstance(v, _Stub) else default


def load_portable(raw):
    """Rebuild the policy from the raw pkl content with the local fork's network classes. Needs only the config
    (stored as a plain dict), the parameters and the normalisation statistics (numpy arrays). Layer sizes come from
    the parameter shapes; activation and input indices from the pickled module's fields, else from the config."""
    import jax.numpy as jnp
    from omegaconf import OmegaConf
    from loco_mujoco.algorithms import ActorCritic, FullyConnectedNet

    conf, state = raw['agent_conf'], raw['agent_state']
    config = OmegaConf.create(conf['config'])
    exp = config.experiment
    params = state['train_state']['params']
    if not (isinstance(params, dict) and 'FullyConnectedNet_0' in params and 'log_std' in params):
        raise RuntimeError('portable loader: the parameters are not those of the fork ActorCritic '
                           f'(top-level keys {list(params) if isinstance(params, dict) else type(params)})')
    net = conf.get('network')
    if isinstance(net, _Stub) and not net.stub_of.endswith('.ActorCritic'):
        raise RuntimeError(f'portable loader: network class {net.stub_of} is not the fork ActorCritic')
    f = net.fields() if isinstance(net, _Stub) else {}
    notes = []

    def ind(key):
        v = f.get(key)
        if isinstance(v, np.ndarray):
            return jnp.asarray(v)
        if exp.get('actor_obs_group') or exp.get('critic_obs_group'):
            raise RuntimeError(f'portable loader: {key} not readable and the config selects observation groups')
        notes.append(f'{key} not readable from the pkl: the network uses all inputs (right for the fork configs)')
        return None
    sizes = _dense_sizes(params['FullyConnectedNet_0'])
    network = ActorCritic(sizes[-1], activation=_field(f, 'activation', str, str(exp.get('activation', 'tanh'))),
                          init_std=float(_field(f, 'init_std', (int, float), exp.get('init_std', 1.0))),
                          learnable_std=bool(_field(f, 'learnable_std', bool, exp.get('learnable_std', True))),
                          hidden_layer_dims=tuple(sizes[:-1]), actor_obs_ind=ind('actor_obs_ind'),
                          critic_obs_ind=ind('critic_obs_ind'))
    out = dict(config=config, network=network, params=params, run_stats=state['train_state']['run_stats'],
               posterior=None, post_params=None, post_run_stats=None, class_name='portable:ActorCritic', notes=notes)
    post = conf.get('posterior')
    if post is not None and isinstance(state.get('posterior'), dict):
        g = post.fields() if isinstance(post, _Stub) else {}
        pp, prs = state['posterior']['params'], state['posterior']['run_stats']
        ps = _dense_sizes(pp)
        out['posterior'] = FullyConnectedNet(
            tuple(ps[:-1]), ps[-1], activation=_field(g, 'activation', str, str(exp.get('activation', 'tanh'))),
            output_activation=_field(g, 'output_activation', str, None),
            use_running_mean_stand=isinstance(prs, dict) and 'RunningMeanStd_0' in prs,
            squeeze_output=bool(_field(g, 'squeeze_output', bool, False)))
        out['post_params'], out['post_run_stats'] = pp, prs
    return out


def load_agent(path, algo='auto', loader='auto'):
    """Returns (Agent without kind, raw pkl dict). kind is set later from the env's observation size."""
    import jax
    import jax.numpy as jnp
    raw = read_pkl_portable(path)
    kind_guess = _guess_kind(raw, path)
    notes, got = [], None
    if loader in ('auto', 'native'):
        cls = None
        try:
            cls = _native_class(algo, kind_guess, path)
        except Exception as e:                                 # noqa: BLE001
            notes.append(f'native class not available: {type(e).__name__}: {e}')
        if cls is None and loader == 'native':
            raise RuntimeError('no native class for this pkl; pass --algo module:Class or use --loader portable')
        if cls is not None:
            try:
                got, used = load_native(path, cls), 'native'
            except Exception as e:                             # noqa: BLE001
                if loader == 'native':
                    raise
                notes.append(f'native load with {cls.__name__} failed ({type(e).__name__}: {e}); '
                             f'using the portable loader')
    if got is None:
        got, used = load_portable(raw), 'portable'
        notes += got.pop('notes', [])
    to_j = lambda t: None if t is None else jax.tree.map(lambda v: jnp.asarray(np.asarray(v)), t)   # noqa: E731
    exp = got['config'].experiment
    n_seeds = int(exp.get('n_seeds', 1) or 1)
    params, run_stats = to_j(got['params']), to_j(got['run_stats'])
    post_params, post_rs = to_j(got['post_params']), to_j(got['post_run_stats'])
    if n_seeds > 1:
        notes.append(f'pkl holds {n_seeds} training seeds (leading axis); use --train_seed_index to choose')
    agent = Agent(kind='', loader=used, config=got['config'], network=got['network'], params=params,
                  run_stats=run_stats, posterior=got['posterior'], post_params=post_params, post_run_stats=post_rs,
                  class_name=got['class_name'], notes=notes)
    return agent, raw


def select_training_seed(agent, index):
    import jax
    n_seeds = int(agent.config.experiment.get('n_seeds', 1) or 1)
    if n_seeds <= 1:
        return agent
    pick = lambda t: None if t is None else jax.tree.map(lambda v: v[index], t)   # noqa: E731
    agent.params, agent.run_stats = pick(agent.params), pick(agent.run_stats)
    agent.post_params, agent.post_run_stats = pick(agent.post_params), pick(agent.post_run_stats)
    return agent


# ------------------------------------------------------------------------------------------------ env
def build_env(config, traj_path):
    """The fork's eval.py construction (with the custom-trajectory patch), headless, on the given trajectory."""
    from omegaconf import OmegaConf
    from loco_mujoco import TaskFactory
    from loco_mujoco.task_factories import CustomDatasetConf
    from loco_mujoco.trajectory import Trajectory

    exp = config.experiment
    if int(exp.get('len_obs_history', 1) or 1) > 1:
        raise RuntimeError('len_obs_history > 1 (stacked observations) is not supported by this recorder')
    factory = TaskFactory.get_factory_cls(exp.task_factory.name)
    factory_params = OmegaConf.to_container(exp.task_factory.params, resolve=True)
    env_params = OmegaConf.to_container(exp.env_params, resolve=True)
    env_params['headless'] = True
    factory_params.pop('default_dataset_conf', None)
    factory_params['custom_dataset_conf'] = CustomDatasetConf(traj=Trajectory.load(str(traj_path)))
    # Falls are judged by pelvis height, tilt and non-finite states only. The handler's root-rotation rule is
    # switched off: on the straightened file (orientation spread 37.7 deg) it would also end an episode about 68 deg
    # from +x, and on the original file it never fires. Observations and actions do not change (no auto-reset).
    tst = env_params.get('terminal_state_type', factory_params.get('terminal_state_type',
                                                                   'RootPoseTrajTerminalStateHandler'))
    if tst == 'RootPoseTrajTerminalStateHandler':
        tsp = dict(env_params.pop('terminal_state_params', None) or factory_params.get('terminal_state_params') or {})
        tsp['root_rot_margin_degrees'] = 360.0
        # Falls always use the reference pelvis-height rule (data range +-0.3 m, the handler default), also for an
        # agent trained with a tighter root_height_margin, so the training-time margin never changes what a fall is.
        tsp['root_height_margin'] = 0.3
        factory_params['terminal_state_params'] = tsp
    return factory.make(**env_params, **factory_params)


def env_info(env):
    import mujoco
    m = env.get_model()
    qpos_names = []
    for j in range(m.njnt):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            qpos_names += [f'{n}_{s}' for s in ('x', 'y', 'z', 'qw', 'qx', 'qy', 'qz')]
        else:
            qpos_names.append(n)
    tsh = env._terminal_state_handler
    term = {'handler': type(tsh).__name__}
    for a in ('root_height_range', 'root_height_margin', 'root_rot_margin_degrees', 'max_root_pos_deviation'):
        if hasattr(tsh, a):
            v = getattr(tsh, a)
            term[a] = [float(x) for x in v] if isinstance(v, (tuple, list)) else float(v)
    if getattr(tsh, '_valid_threshold', None) is not None:
        term['root_rot_threshold_deg'] = float(np.degrees(tsh._valid_threshold))
    sp = np.asarray(env.th.traj.data.split_points).astype(int)
    return dict(env=type(env).__name__, obs_dim=int(env.info.observation_space.shape[0]),
                act_dim=int(env.info.action_space.shape[0]), dt=float(env.dt), horizon=int(env.info.horizon),
                nq=int(m.nq), nv=int(m.nv), qpos_names=qpos_names, termination=term,
                goal=type(env._goal).__name__, reward=type(env._reward_function).__name__,
                clip_end_sets_done=bool(env._goal.requires_trajectory or env._reward_function.requires_trajectory),
                split_points=sp.tolist(), clip_lengths=np.diff(sp).tolist())


# ------------------------------------------------------------------------------------------------ policy
def _frozen_rms_interceptor(counter):
    """flax method interceptor: RunningMeanStd.__call__ normalises with the stored statistics and updates nothing."""
    import jax.numpy as jnp

    def interceptor(next_fun, args, kwargs, context):
        if type(context.module).__name__ == 'RunningMeanStd' and context.method_name == '__call__':
            counter.append(1)
            x = jnp.atleast_2d(args[0])
            mean = context.module.get_variable('run_stats', 'mean')
            var = context.module.get_variable('run_stats', 'var')
            return jnp.squeeze((x - mean) / jnp.sqrt(var + 1e-8))      # same formula as the fork, no update
        return next_fun(*args, **kwargs)
    return interceptor


def make_policy(agent, deterministic=True):
    """policy(obs (E,D), cond (d,), key) -> actions (E,A). Also returns posterior(obs) -> logits or None."""
    import flax.linen as nn
    import jax.numpy as jnp
    counter = []
    icpt = _frozen_rms_interceptor(counter)
    network, params, run_stats = agent.network, agent.params, agent.run_stats

    def policy(obs, cond, key):
        E = obs.shape[0]
        x = jnp.concatenate([obs, jnp.broadcast_to(cond, (E, cond.shape[-1])).astype(obs.dtype)], axis=-1)
        with nn.intercept_methods(icpt):
            (pi, _), _ = network.apply({'params': params, 'run_stats': run_stats}, x, mutable=['run_stats'])
        a = pi.mean() if deterministic else pi.sample(seed=key)
        return a.reshape(E, -1)

    posterior = None
    if agent.posterior is not None and agent.post_params is not None:
        post_net, pp, prs = agent.posterior, agent.post_params, agent.post_run_stats

        def posterior(obs):
            with nn.intercept_methods(icpt):
                logits, _ = post_net.apply({'params': pp, 'run_stats': prs}, obs, mutable=['run_stats'])
            return logits.reshape(obs.shape[0], -1)
    return policy, posterior, counter


# ------------------------------------------------------------------------------------------------ conditions
@dataclass
class Condition:
    name: str
    seq: np.ndarray              # (T, d) float32
    target_style: str = 'unknown'
    text: str = ''
    alpha: float = float('nan')
    switch_step: int = -1
    group: str = ''
    interp: str = ''               # interp_group: one label per alpha sweep


def parse_code_map(spec, names, agent_path, seed, train_seed=0, used=None, agent_sha1=None):
    """'code0=neutral,code1=stomp', 'METHOD[@SEED]:code0=...' (map_codes.py print-out; SEED = the calibration run's
    rollout seed) or a map_codes.py JSON file (matched by agent, then by train_seed; a warning when no map in the file
    is of this agent). A map is of this agent when its agent_sha1 equals the pkl's sha1 (agent_sha1, default: computed
    from agent_path); an older map without agent_sha1 has the sha1 of the pkl at its absolute agent_path when that pkl
    is on this machine (rollout_io.known_sha1), else it is of this agent when that path is this pkl's path.
    Refuses a map calibrated with the same rollout seed as this run (same start states = calibrating on the test),
    and a JSON map calibrated for another training seed. `used` (dict) receives the map entry's seed, margin,
    stability and warnings, and for a JSON map agent_match (True / False / None: the map is of this agent / of another
    agent / cannot tell), which the recorder writes to meta_json (evaluate.py reports them, and warns unless
    agent_match is True); a JSON spec is recorded by its file name."""
    src_seed = None
    used = {} if used is None else used
    used['spec'] = rollout_io.file_name(spec) if spec.lower().endswith('.json') else spec
    if spec.lower().endswith('.json'):
        maps = json.loads(Path(spec).read_text(encoding='utf-8'))['maps']
        if agent_sha1 is None:
            agent_sha1 = rollout_io.sha1_file(agent_path) if os.path.isfile(agent_path) else ''
        here = os.path.abspath(agent_path)
        mine = [m for m in maps if rollout_io.same_agent(m.get('agent_path') or '', rollout_io.known_sha1(
            m.get('agent_path'), m.get('agent_sha1')), here, agent_sha1)]
        pick = mine or maps
        if not mine:
            print(f'[code-map] WARNING: no map in {spec} was calibrated with this agent ({Path(agent_path).name}, '
                  f'sha1 {agent_sha1[:12] or "unknown"}); the file names '
                  f'{sorted({rollout_io.file_name(m.get("agent_path")) for m in maps})}. Use a map only for the '
                  f'checkpoint it was calibrated on.')
        if len(pick) > 1:          # e.g. one pkl with several training seeds: one map per training seed
            pick = [m for m in pick if m.get('train_seed') is not None and int(m['train_seed']) == int(train_seed)]
        if len(pick) != 1:
            raise ValueError(f'--code-map {spec}: {len(pick)} maps fit this agent and training seed {train_seed}; '
                             f'pass the map as text instead')
        if pick[0].get('train_seed') is not None and int(pick[0]['train_seed']) != int(train_seed):
            raise ValueError(f'--code-map {spec}: the map was calibrated for training seed {pick[0]["train_seed"]}, '
                             f'this run is training seed {train_seed} (--train-seed / --train_seed_index)')
        mapping, src_seed = dict(pick[0]['mapping']), pick[0].get('seed')
        used.update({k: pick[0].get(k) for k in ('seed', 'train_seed', 'margin', 'stability', 'warnings')})
        # True = the map is of this agent, False = of another agent, None = cannot tell (evaluate.py warns)
        used['agent_match'] = rollout_io.same_agent(pick[0].get('agent_path') or '', rollout_io.known_sha1(
            pick[0].get('agent_path'), pick[0].get('agent_sha1')), here, agent_sha1)
        for w in pick[0].get('warnings', []):
            print(f'[code-map] warning from map_codes.py: {w}')
    else:
        scope, body = spec.split(':', 1) if ':' in spec else ('', spec)
        if '@' in scope:
            src_seed = int(scope.split('@', 1)[1])
            used['seed'] = src_seed
        mapping = {}
        for item in filter(None, (p.strip() for p in body.split(','))):
            k, v = (x.strip() for x in item.split('='))
            mapping[f'code{k}' if k.isdigit() else k] = v
    if src_seed is not None and int(src_seed) == int(seed):
        raise ValueError(f'--code-map was calibrated with rollout seed {src_seed}, the seed of this run: the '
                         f'mapping must come from a run with another seed')
    if not mapping:
        raise ValueError(f'--code-map {spec}: the map is empty (no code could be mapped; see the map_codes.py '
                         f'warnings). Record without --code-map, or calibrate again.')
    for k, v in mapping.items():
        if k not in names:
            raise ValueError(f'--code-map: unknown condition {k!r} (have {names})')
        if v not in ('neutral', 'stomp', 'unknown'):
            raise ValueError(f'--code-map: style must be neutral / stomp / unknown, got {v!r}')
    return mapping


def read_cond_file(path, d):
    p = Path(path)
    rows = []
    if p.suffix.lower() == '.json':
        data = json.loads(p.read_text(encoding='utf-8'))
        data = data.get('conditions', data) if isinstance(data, dict) else data
        for i, r in enumerate(data):
            rows.append(dict(name=str(r.get('name', f'cond{i}')), vec=np.asarray(r['vector'], np.float32).reshape(-1),
                             target_style=str(r.get('target_style', 'unknown') or 'unknown'),
                             text=str(r.get('text', '') or ''), group=str(r.get('group', '') or '')))
    else:
        z = np.load(p, allow_pickle=False)
        V = np.atleast_2d(np.asarray(z['cond'] if 'cond' in z.files else z['vectors'], np.float32))
        K = len(V)
        names = z['cond_names'] if 'cond_names' in z.files else z['names'] if 'names' in z.files else \
            np.array([f'cond{i}' for i in range(K)])
        col = lambda key, dflt: [str(x) for x in z[key]] if key in z.files else [dflt] * K    # noqa: E731
        ts, tx, gr = col('target_style', 'unknown'), col('text', ''), col('cond_group', '')
        rows = [dict(name=str(names[i]), vec=V[i], target_style=ts[i], text=tx[i], group=gr[i]) for i in range(K)]
    for r in rows:
        if r['vec'].shape != (d,):
            raise ValueError(f"--cond_file: vector of {r['name']!r} has {r['vec'].size} values, the policy takes {d}")
        if r['target_style'] not in STYLES:
            raise ValueError(f"--cond_file: target_style of {r['name']!r} must be one of {STYLES}")
    if len({r['name'] for r in rows}) != len(rows):
        raise ValueError('--cond_file: condition names must be unique')
    return rows


def resolve(name, base):
    by_name = {c['name']: c for c in base}
    if name in by_name:
        return by_name[name]
    hits = [c for c in base if c['target_style'] == name and name in ('neutral', 'stomp')]
    if len(hits) == 1:
        return hits[0]
    raise ValueError(f'condition {name!r} not found (names: {list(by_name)}; a style name needs exactly one '
                     f'condition with that target_style)')


def build_conditions(args, agent, cond_dim, T, fps):
    """Base conditions (codes / cond_file rows / GAIL), then alpha-grid and switch conditions if requested."""
    if args.cond_file:
        base = read_cond_file(args.cond_file, cond_dim)
    elif agent.kind == 'infogail':
        n = cond_dim
        codes = list(range(n)) if args.codes is None else args.codes
        if any(c < 0 or c >= n for c in codes):
            raise ValueError(f'--codes must be in 0..{n - 1}')
        base = [dict(name=f'code{c}', vec=np.eye(n, dtype=np.float32)[c], target_style='unknown', text='', group='')
                for c in codes]
    elif cond_dim == 0:
        base = [dict(name='no_condition', vec=np.zeros(0, np.float32), target_style='unknown', text='', group='')]
    else:
        raise ValueError(f'the policy takes a {cond_dim}-dim condition vector after the observation: '
                         f'pass --cond_file')
    if args.code_map:
        args.code_map_used = {}
        m = parse_code_map(args.code_map, [c['name'] for c in base], args.agent, args.seed, train_seed_of(args),
                           used=args.code_map_used, agent_sha1=getattr(args, 'agent_sha1', None))
        for c in base:
            c['target_style'] = m.get(c['name'], c['target_style'])

    conds = []
    if not args.alpha_grid and not args.switch:
        conds = [Condition(c['name'], np.tile(c['vec'], (T, 1)).astype(np.float32), c['target_style'], c['text'],
                           group=c['group']) for c in base]
    if args.alpha_grid:
        if cond_dim == 0:
            raise ValueError('--alpha-grid needs a conditioned policy')
        a, b, n = [s.strip() for s in args.alpha_grid.split(',')]
        A, B = resolve(a, base), resolve(b, base)
        if A['target_style'] in ('neutral', 'stomp') and A['target_style'] == B['target_style']:
            raise ValueError(f'--alpha-grid {args.alpha_grid}: both ends have target style {A["target_style"]}; '
                             f'choose two conditions mapped to different styles')
        for al in np.linspace(0.0, 1.0, int(n)):
            al = float(np.round(al, 10))
            vec = ((1 - al) * A['vec'] + al * B['vec']).astype(np.float32)
            ood = agent.kind == 'infogail' and 0 < al < 1
            tgt = A['target_style'] if al == 0 else B['target_style'] if al == 1 else 'unknown'
            txt = A['text'] if al == 0 else B['text'] if al == 1 else ''
            conds.append(Condition(f"alpha={al:.2f} {A['name']}>{B['name']}" + (' [OOD mixed one-hot]' if ood else ''),
                                   np.tile(vec, (T, 1)), tgt, txt, alpha=al, group='alpha',
                                   interp=f"{A['name']}>{B['name']}"))
    for sw in args.switch or []:
        a, b, sec = [s.strip() for s in sw.split(',')]
        A, B = resolve(a, base), resolve(b, base)
        if A['name'] == B['name']:
            raise ValueError('--switch: FROM and TO are the same condition')
        s = int(round(float(sec) * fps))
        if not 1 <= s <= T - 1:
            raise ValueError(f'--switch time {sec} s is outside the episode (1..{T - 1} frames)')
        ta, tb = A['target_style'], B['target_style']
        if ta in ('neutral', 'stomp') and tb in ('neutral', 'stomp'):
            if ta == tb:
                raise ValueError(f'--switch {sw}: both conditions have target style {ta}')
            tgt = f'{ta}>{tb}'
        else:
            tgt = 'unknown'
        seq = np.concatenate([np.tile(A['vec'], (s, 1)), np.tile(B['vec'], (T - s, 1))]).astype(np.float32)
        txt = f"{A['text']} || {B['text']}" if (A['text'] or B['text']) else ''
        conds.append(Condition(f"switch {A['name']}>{B['name']} at {float(sec):g}s", seq, tgt, txt,
                               switch_step=s, group='switch'))
    if len({c.name for c in conds}) != len(conds):
        raise ValueError('condition names must be unique')
    return conds, base


# ------------------------------------------------------------------------------------------------ rollouts
def make_rollout(env, policy, posterior, E, T, save_actions, save_q):
    """jitted run(reset_keys (E,), cond_seq (T,d), noise_key) -> dict of (T, E, ...) arrays and start info."""
    import jax
    import jax.numpy as jnp
    reset = jax.vmap(env.mjx_reset)
    step = jax.vmap(env.mjx_step)

    def run(reset_keys, cond_seq, noise_key):
        s0 = reset(reset_keys)
        tkeys = jax.random.split(noise_key, T)

        def body(state, xs):
            cond_t, key_t = xs
            a = policy(state.observation, cond_t, key_t)
            extra = {}
            if save_actions:
                extra['actions'] = a
            if save_q and posterior is not None:
                extra['q_logits'] = posterior(state.observation)
            new = step(state, a)
            rec = dict(qpos=new.data.qpos, qvel=new.data.qvel, absorbing=new.absorbing, env_done=new.done)
            return new, (rec, extra)

        last, (rec, extra) = jax.lax.scan(body, s0, (cond_seq[:-1], tkeys[:-1]))
        first = dict(qpos=s0.data.qpos, qvel=s0.data.qvel, absorbing=jnp.zeros(E, bool), env_done=jnp.zeros(E, bool))
        out = {k: jnp.concatenate([first[k][None], rec[k]], axis=0) for k in first}
        if save_actions:      # the last frame's action is computed but not applied
            out['actions'] = jnp.concatenate([extra['actions'], policy(last.observation, cond_seq[-1], tkeys[-1])[None]])
        if save_q and posterior is not None:
            out['q_logits'] = jnp.concatenate([extra['q_logits'], posterior(last.observation)[None]])
        ts0 = s0.additional_carry.traj_state
        return out, dict(start_clip=ts0.traj_no, start_frame=ts0.subtraj_step_no, obs0=s0.observation)

    return jax.jit(run)


def reset_keys_for(seed, E):
    import jax
    import jax.numpy as jnp
    base = jax.random.key(seed)
    return jax.vmap(lambda i: jax.random.fold_in(base, i))(jnp.arange(E))


def pelvis_tilt_deg(qpos):
    """Angle between the pelvis z axis and the world vertical, from the root quaternion (w, x, y, z)."""
    q = qpos[..., 3:7].astype(np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    return np.degrees(np.arccos(np.clip(1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2), -1, 1)))


def alive_mask(qpos, qvel, absorbing):
    """(..., T, E) bool, time axis -2... here arrays are (T, E, .): True until the first fall frame."""
    with np.errstate(invalid='ignore'):
        tilt = pelvis_tilt_deg(qpos)
        nonfinite = ~np.isfinite(qpos).all(-1) | ~np.isfinite(qvel).all(-1)
        fall = absorbing | (tilt > TILT_LIMIT_DEG) | nonfinite
    alive = ~np.logical_or.accumulate(fall, axis=0)
    reasons = dict(absorbing=absorbing, tilt=np.nan_to_num(tilt, nan=180.0) > TILT_LIMIT_DEG, nonfinite=nonfinite)
    return alive, reasons


# ------------------------------------------------------------------------------------------------ main
def versions():
    out = dict(python=sys.version.split()[0], platform=platform.platform())
    for m in ('jax', 'jaxlib', 'flax', 'optax', 'mujoco', 'numpy', 'omegaconf'):
        try:
            out[m] = importlib.import_module(m).__version__
        except Exception:                                   # noqa: BLE001
            out[m] = None
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--agent', required=True, help='saved agent .pkl')
    ap.add_argument('--traj', default=None,
                    help='reference trajectory for reset states and termination (default: the agent\'s own training '
                         'file, found by the sha1 saved in the agent at its saved repository path or in '
                         'h1_style_data/data/, an error if it is not there; agents saved without a sha1: '
                         'h1_style_data/data/h1_neutral_march_100hz.npz)')
    ap.add_argument('--seed', type=int, default=0, help='start states (env e uses fold_in(key(seed), e))')
    ap.add_argument('--n_envs', '--n-envs', dest='n_envs', type=int, default=32)
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--out', default=None, help='output .npz')
    ap.add_argument('--codes', type=int, nargs='*', default=None, help='InfoGAIL codes to run (default: all)')
    ap.add_argument('--code-map', '--code_map', dest='code_map', default=None,
                    help='target style per condition, e.g. code0=neutral,code1=stomp (from a calibration run)')
    ap.add_argument('--cond_file', '--cond-file', dest='cond_file', default=None, help='named condition vectors')
    ap.add_argument('--alpha-grid', '--alpha_grid', dest='alpha_grid', default=None, help='FROM,TO,N')
    ap.add_argument('--switch', action='append', default=None, help='FROM,TO,SECONDS (repeatable)')
    ap.add_argument('--algo', default='auto', help='auto | infogail | gail | module:Class (native loader class)')
    ap.add_argument('--loader', default='auto', choices=['auto', 'native', 'portable'])
    ap.add_argument('--method', default=None, help='method name written to the file (default: from the pkl)')
    ap.add_argument('--train_seed_index', '--train-seed-index', dest='train_seed_index', type=int, default=None,
                    help='required when the pkl holds several training seeds (n_seeds > 1): which one to record')
    ap.add_argument('--train-seed', '--train_seed', dest='train_seed', type=int, default=None,
                    help='training seed written to the file (train_seed); statistics over seeds group by it. '
                         'Default: --train_seed_index. Give it when each training seed is a separate pkl.')
    ap.add_argument('--stochastic', action='store_true', help='sample actions (same noise for every condition)')
    ap.add_argument('--save-actions', '--save_actions', dest='save_actions', action='store_true')
    ap.add_argument('--save-q-logits', '--save_q_logits', dest='save_q', action='store_true',
                    help='InfoGAIL posterior logits (diagnostics only, not a metric)')
    ap.add_argument('--no-compress', dest='compress', action='store_false')
    ap.add_argument('--probe', action='store_true', help='load the agent (both loaders), build the env, run 10 steps, '
                                                         'print what was found; writes nothing')
    return ap.parse_args(argv)


def train_seed_of(args):
    if getattr(args, 'train_seed', None) is not None:
        return args.train_seed
    return args.train_seed_index if args.train_seed_index is not None else 0


def setup(args):
    """Load agent + env, decide the kind and the condition size. Shared by the recorder and the test scripts."""
    t0 = time.time()
    agent, raw = load_agent(args.agent, args.algo, args.loader)
    n_seeds = int(agent.config.experiment.get('n_seeds', 1) or 1)
    if n_seeds > 1 and args.train_seed_index is None and not getattr(args, 'probe', False):
        raise ValueError(f'{args.agent} holds {n_seeds} training seeds: give --train_seed_index (0..{n_seeds - 1}) on '
                         f'every rollout_eval.py line, the calibration run included (--train-seed alone only labels '
                         f'the file)')
    if args.train_seed_index is not None and not 0 <= args.train_seed_index < n_seeds:
        raise ValueError(f'--train_seed_index {args.train_seed_index}: the pkl holds {n_seeds} training seed(s)')
    agent = select_training_seed(agent, args.train_seed_index or 0)
    traj = Path(args.traj).resolve() if args.traj else training_traj(agent.config.experiment)
    if not traj.is_file():
        raise FileNotFoundError(f'trajectory not found: {traj}')
    if args.traj:
        agent.traj_from = '--traj'
    elif agent.config.experiment.get('custom_traj_sha1', None):
        agent.traj_from = "the agent's training file"
    else:
        agent.traj_from = 'default: the agent stores no trajectory sha1'
        agent.notes.append(f'the agent stores no trajectory sha1 (other training code, or an earlier patch): reset '
                           f'states and termination come from {traj.name}. If it was trained on another file, give '
                           f'that file with --traj (the file we train on: '
                           f'../h1_style_data/data/h1_neutral_march_100hz_pinstraight.npz)')
    env = build_env(agent.config, traj)
    info = env_info(env)
    in_dim = int(np.asarray(agent.run_stats['RunningMeanStd_0']['mean']).shape[-1])
    if isinstance(agent.params, dict) and 'text_encoder' in agent.params:
        # CLIPEncoderSupervisionJax: RunningMeanStd_0 covers the observation only; the condition enters through the
        # learned Dense 'text_encoder', whose kernel is (condition width, encoder_dim)
        in_dim += int(np.asarray(agent.params['text_encoder']['kernel']).shape[0])
    cond_dim = in_dim - info['obs_dim']
    if cond_dim < 0:
        raise RuntimeError(f"policy input {in_dim} < env observation {info['obs_dim']}: wrong env config?")
    exp = agent.config.experiment
    coded = agent.posterior is not None and bool(exp.get('n_codes'))
    if coded and cond_dim == int(exp.n_codes) and not getattr(args, 'cond_file', None):
        agent.kind = 'infogail'
    else:
        agent.kind = 'gail' if cond_dim == 0 else 'continuous'
        if coded and cond_dim > 0:
            agent.notes.append(f'the pkl has an InfoGAIL posterior with n_codes = {exp.n_codes}, but ' +
                               ('--cond_file is given' if getattr(args, 'cond_file', None) else
                                f'the policy takes {cond_dim} condition values') +
                               ': recorded as a condition-vector policy (conditions from --cond_file)')
    # the agent's training data, recorded by name and sha1 only: agents saved with the current training patch store
    # custom_traj_sha1 (and a repository-relative path), older ones only an absolute path
    stored, stored_sha1 = exp.get('custom_traj_path', None), exp.get('custom_traj_sha1', None)
    traj_sha1 = rollout_io.sha1_file(traj)
    if not stored_sha1 and stored and os.path.isfile(stored):
        stored_sha1 = rollout_io.sha1_file(stored)
    info['agent_traj_path'] = rollout_io.file_name(stored) if stored else stored
    info['agent_traj_sha1'] = str(stored_sha1 or '')
    if stored_sha1 and str(stored_sha1).lower() != traj_sha1:
        agent.notes.append(f'the agent was trained on {rollout_io.file_name(stored) or "another file"} (sha1 '
                           f'{str(stored_sha1).lower()[:12]}), which differs from the trajectory used, {traj.name} (sha1 '
                           f'{traj_sha1[:12]})')
    if info['goal'] != 'NoGoal':
        agent.notes.append(f"goal_type {info['goal']}: the observation contains the reference clip, so the policy "
                           f"follows the reference (and its style) rather than a condition; past a clip end the "
                           f"reference jumps to the next clip. Retrain with NoGoal for this evaluation.")
    info['build_s'] = round(time.time() - t0, 2)
    return agent, env, info, cond_dim, traj, raw


def probe(args, agent, env, info, cond_dim, raw):
    import jax
    import jax.numpy as jnp
    print(json.dumps({k: v for k, v in info.items() if k != 'qpos_names'}, indent=1))
    policy, posterior, counter = make_policy(agent)
    keys = reset_keys_for(args.seed, min(args.n_envs, 8))
    st = jax.vmap(env.mjx_reset)(keys)
    cond = jnp.zeros(cond_dim, jnp.float32) if cond_dim == 0 or agent.kind != 'infogail' else jnp.eye(cond_dim)[0]
    a = jax.jit(policy)(st.observation, cond, jax.random.key(0))
    print(f'[probe] kind={agent.kind} loader={agent.loader} class={agent.class_name} cond_dim={cond_dim} '
          f'normalisation layers frozen: {len(counter)}  action shape {tuple(a.shape)} finite {bool(jnp.isfinite(a).all())}')
    other = 'portable' if agent.loader == 'native' else 'native'
    try:
        a2_agent, _ = load_agent(args.agent, args.algo, other)
        a2_agent = select_training_seed(a2_agent, args.train_seed_index or 0)
        a2_agent.kind = agent.kind
        p2, _, _ = make_policy(a2_agent)
        a2 = jax.jit(p2)(st.observation, cond, jax.random.key(0))
        print(f'[probe] {other} loader also works; max |action difference| = {float(jnp.abs(a - a2).max()):.3g}')
    except Exception as e:                                      # noqa: BLE001
        print(f'[probe] {other} loader failed: {type(e).__name__}: {e}')
    stp = jax.jit(jax.vmap(env.mjx_step))
    for _ in range(10):
        st = stp(st, jax.jit(policy)(st.observation, cond, jax.random.key(0)))
    print(f'[probe] 10 steps ok, qpos finite: {bool(jnp.isfinite(st.data.qpos).all())}')


def main(argv=None):
    args = parse_args(argv)
    import jax
    import jax.numpy as jnp
    agent, env, info, cond_dim, traj, raw = setup(args)
    print(f"[agent] {agent.kind} ({agent.class_name}, {agent.loader} loader), training seed {train_seed_of(args)}, "
          f"rollout seed {args.seed}  {args.agent}")
    print(f"[env]   {info['env']} goal={info['goal']} obs={info['obs_dim']} cond={cond_dim} act={info['act_dim']} "
          f"dt={info['dt']} horizon={info['horizon']}  clips {info['clip_lengths']} frames  build {info['build_s']} s")
    print(f"[traj]  {traj.name} (sha1 {rollout_io.sha1_file(traj)[:12]}), {agent.traj_from}")
    for n in agent.notes:
        print('[note] ', n)
    if args.probe:
        probe(args, agent, env, info, cond_dim, raw)
        return 0
    if not args.out:
        raise SystemExit('--out is required (or use --probe)')

    fps = 1.0 / info['dt']
    T = int(round(args.seconds * fps))
    E = args.n_envs
    args.agent_sha1 = rollout_io.sha1_file(args.agent)     # the agent's identity in the file (no path is written)
    conds, base = build_conditions(args, agent, cond_dim, T, fps)
    policy, posterior, counter = make_policy(agent, deterministic=not args.stochastic)
    env._mjx_reset_in_step = lambda state: state          # no auto-reset (instance override; fork untouched)
    run = make_rollout(env, policy, posterior, E, T, args.save_actions, args.save_q and agent.kind == 'infogail')
    rkeys = reset_keys_for(args.seed, E)
    nkey = jax.random.key(args.seed + 7919)

    rec, starts, times = {}, None, []
    t_first = None
    for k, c in enumerate(conds):
        t1 = time.time()
        out, st = run(rkeys, jnp.asarray(c.seq), nkey)
        out = jax.tree.map(np.asarray, out)
        st = jax.tree.map(np.asarray, st)
        dt_run = time.time() - t1
        times.append(dt_run)
        if starts is None:
            starts = st
            if len(counter) == 0:
                warnings.warn('no RunningMeanStd layer was intercepted: observation normalisation may not be frozen')
        elif not (np.array_equal(starts['start_clip'], st['start_clip']) and
                  np.array_equal(starts['start_frame'], st['start_frame']) and
                  np.array_equal(starts['obs0'], st['obs0'])):
            raise RuntimeError('reset states differ between conditions')
        for name, v in out.items():
            rec.setdefault(name, []).append(v)
        alive, _ = alive_mask(out['qpos'], out['qvel'], out['absorbing'].astype(bool))
        t_fall = alive.sum(0)
        print(f'[run]   {k + 1}/{len(conds)} {c.name!r} target={c.target_style}: fell {int((t_fall < T).sum())}/{E}, '
              f'median time to fall {np.median(t_fall) / fps:.2f} s (censored at {T / fps:g} s), {dt_run:.1f} s')

    def stackT(name, dtype):              # (K,T,E,...) from per-condition (T,E,...)
        return np.stack(rec[name]).astype(dtype)

    qpos, qvel = stackT('qpos', np.float32), stackT('qvel', np.float32)
    absorbing, env_done = stackT('absorbing', bool), stackT('env_done', bool)
    alive = np.zeros(absorbing.shape, bool)
    reason_counts = {}
    for k in range(len(conds)):
        alive[k], rs = alive_mask(qpos[k], qvel[k], absorbing[k])
        first = np.where(alive[k].all(0), -1, alive[k].sum(0))           # first fall frame per env
        cnt = {r: int(sum(rs[r][f, e] for e, f in enumerate(first) if f >= 0)) for r in rs}
        reason_counts[conds[k].name] = dict(falls=int((first >= 0).sum()), **cnt)

    horizon = info['horizon']
    traj_sha1 = rollout_io.sha1_file(traj)
    meta = dict(
        contract='rollout file v1 (frame 0 = reset state; time of frame t = t / fps)',
        agent=dict(kind=agent.kind, loader=agent.loader, class_name=agent.class_name, cond_dim=cond_dim,
                   n_codes=int(agent.config.experiment.get('n_codes', 0) or 0) if agent.kind == 'infogail' else 0,
                   train_seed_index=args.train_seed_index, train_seed=train_seed_of(args), notes=agent.notes,
                   run_stats_count=float(np.asarray(agent.run_stats['RunningMeanStd_0']['count'])),
                   goal_type=info['goal']),
        env={k: v for k, v in info.items()}, traj=dict(path=traj.name, sha1=traj_sha1),
        rollout=dict(n_envs=E, frames=T, seconds=args.seconds, deterministic=not args.stochastic,
                     normalisation='frozen at saved statistics', autoreset=False,
                     reset_keys='fold_in(key(seed), env_index)', tilt_limit_deg=TILT_LIMIT_DEG,
                     fall='absorbing or tilt > limit or non-finite state'),
        conditions=[dict(name=c.name, target_style=c.target_style, text=c.text, alpha=None if math.isnan(c.alpha)
                         else c.alpha, switch_step=c.switch_step, group=c.group) for c in conds],
        base_conditions=[dict(name=b['name'], target_style=b['target_style'], vector=np.asarray(b['vec']).tolist())
                         for b in base],
        code_map=getattr(args, 'code_map_used', None),
        falls=reason_counts,
        env_done_info=dict(horizon_steps=horizon, frames_with_env_done=int(env_done.sum()),
                           note='env_done is True at the env horizon (every frame >= horizon), at the last frame of '
                                'a reference clip and at falls; stepping continues regardless'),
        timing_s=dict(build=info['build_s'], first_condition_incl_jit=round(times[0], 2),
                      per_condition=[round(t, 2) for t in times]),
        versions=versions(), argv=sys.argv[1:] if argv is None else list(argv))
    # no local paths in the file: these paths (as typed or absolute, and anything under them) and any other absolute
    # path become file names, in argv, notes, the code map entry and every other value
    local = [args.agent, args.traj, traj, args.out, args.cond_file,
             agent.config.experiment.get('custom_traj_path', None), os.getcwd(), os.path.expanduser('~'),
             tempfile.gettempdir()]
    if args.code_map and args.code_map.lower().endswith('.json'):
        local.append(args.code_map)
    meta['argv'] = rollout_io.scrub_argv(meta['argv'], local)
    meta = rollout_io.scrub_tree(meta, local)

    out = dict(qpos=qpos, qvel=qvel, absorbing=absorbing, alive=alive,
               cond=np.stack([c.seq for c in conds]).astype(np.float32).reshape(len(conds), T, cond_dim),
               cond_names=np.array([c.name for c in conds]), target_style=np.array([c.target_style for c in conds]),
               switch_step=np.array([c.switch_step for c in conds], np.int64),
               alpha=np.array([c.alpha for c in conds], np.float64), text=np.array([c.text for c in conds]),
               start_clip=np.asarray(starts['start_clip']).astype(np.int64).reshape(E),
               start_frame=np.asarray(starts['start_frame']).astype(np.int64).reshape(E),
               fps=np.float64(fps), method=np.array(args.method or {'infogail': 'InfoGAIL', 'gail': 'GAIL'}.get(
                   agent.kind, 'conditioned')), seed=np.int64(args.seed), train_seed=np.int64(train_seed_of(args)),
               agent_path=np.array(rollout_io.file_name(args.agent)), agent_sha1=np.array(args.agent_sha1),
               traj_path=np.array(traj.name), traj_sha1=np.array(traj_sha1),
               env_done=env_done, cond_group=np.array([c.group for c in conds]),
               interp_group=np.array([c.interp for c in conds]), meta_json=np.array(json.dumps(meta)))
    if 'actions' in rec:
        out['actions'] = stackT('actions', np.float32)
    if 'q_logits' in rec:
        out['q_logits'] = stackT('q_logits', np.float32)
    Path(args.out).resolve().parent.mkdir(parents=True, exist_ok=True)
    (np.savez_compressed if args.compress else np.savez)(args.out, **out)
    size = os.path.getsize(args.out) / 1e6
    print(f'[save]  {args.out} ({size:.1f} MB)  K={len(conds)} T={T} E={E} d={cond_dim}; '
          f'first condition incl. JIT {times[0]:.1f} s' +
          (f', later ones {np.mean(times[1:]):.1f} s each' if len(times) > 1 else ''))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError) as e:          # bad arguments / inputs: one clear line, no traceback
        print(f'error: {e}', file=sys.stderr)
        sys.exit(2)
