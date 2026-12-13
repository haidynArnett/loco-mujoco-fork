import os
import hashlib
import argparse
from datetime import datetime

from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import InfoGAILJax
from loco_mujoco.task_factories import CustomDatasetConf
from loco_mujoco.trajectory import Trajectory

from omegaconf import OmegaConf

os.environ['XLA_FLAGS'] = (
    '--xla_gpu_triton_gemm_any=True ')

# Set up argument parser
parser = argparse.ArgumentParser(description='Run evaluation with InfoGAILJax.')
parser.add_argument('--path', type=str, required=True, help='Path to the agent pkl file')
parser.add_argument('--use_mujoco', action='store_true', help='Use MuJoCo for evaluation instead of Mjx')
parser.add_argument('--code', type=int, default=None,
                    help='Evaluate only this latent code (default: render codes 0 and 1)')
parser.add_argument('--traj', type=str, default=None,
                    help='Trajectory .npz the agent was trained on (default: the file saved with the agent)')
args = parser.parse_args()

# Use the path from command line arguments
path = args.path
agent_conf, agent_state = InfoGAILJax.load_agent(path)
config = agent_conf.config

# get task factory
factory = TaskFactory.get_factory_cls(config.experiment.task_factory.name)

# create env
OmegaConf.set_struct(config, False)  # Allow modifications
config.experiment.env_params["headless"] = False
factory_params = OmegaConf.to_container(config.experiment.task_factory.params, resolve=True)
custom_traj_path = OmegaConf.select(config, "experiment.custom_traj_path", default=None)
if args.traj or custom_traj_path:  # same reference data as in training (initial states / termination come from it)
    # experiment.py saves the path relative to the repository root (three folders above this file's folder), or only
    # the file name for a file outside it; agents saved before that hold an absolute path
    repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    if args.traj:
        if not os.path.isfile(args.traj):
            parser.error(f"--traj: file not found: {args.traj}")
        traj_path = args.traj
    elif os.path.isabs(custom_traj_path) and os.path.isfile(custom_traj_path):
        traj_path = custom_traj_path
    elif os.path.isfile(os.path.join(repo_root, custom_traj_path)):
        traj_path = os.path.normpath(os.path.join(repo_root, custom_traj_path))
    elif os.path.isabs(custom_traj_path):
        parser.error(f"trajectory saved with the agent not found: {custom_traj_path}; pass the file with --traj")
    else:
        parser.error(f"trajectory saved with the agent not found: {custom_traj_path} (a relative path is looked up "
                     f"from the repository root {repo_root}); pass the file with --traj")
    custom_traj_sha1 = OmegaConf.select(config, "experiment.custom_traj_sha1", default=None)
    if custom_traj_sha1:
        with open(traj_path, "rb") as f:
            traj_sha1 = hashlib.sha1(f.read()).hexdigest()
        if traj_sha1 != custom_traj_sha1:
            msg = f"{traj_path} has sha1 {traj_sha1}, but the agent was trained on a file with sha1 {custom_traj_sha1}"
            if not args.traj:
                parser.error(f"{msg}; pass the training file with --traj (or this file, to use it anyway)")
            print(f"Warning: {msg}; using it because --traj was given")
    factory_params.pop("default_dataset_conf", None)
    factory_params["custom_dataset_conf"] = CustomDatasetConf(traj=Trajectory.load(traj_path))
env = factory.make(**config.experiment.env_params, **factory_params)

config_n_codes = int(config.experiment.n_codes)
codes = [(args.code, f"code_{args.code}")] if args.code is not None else [(0, "walking"), (1, "marching")]
if any(code < 0 or code >= config_n_codes for code, _ in codes):
    parser.error(f"evaluation needs latent codes 0 and 1, but this checkpoint has n_codes={config_n_codes}")
eval_tag = datetime.now().strftime("infogail_eval_%Y-%m-%d_%H-%M-%S_%f")

for code, video_name in codes:
    # Set the name on the renderer before each playback. play_policy stops the viewer
    # after recording, so the next call constructs a fresh recorder with this name.
    env._viewer_params["recorder_params"] = {"tag": eval_tag, "video_name": video_name}
    if args.use_mujoco:
        InfoGAILJax.play_policy_mujoco(env, agent_conf, agent_state, deterministic=False,
                                       n_steps=10000, record=True, train_state_seed=0, code=code)
    else:
        InfoGAILJax.play_policy(env, agent_conf, agent_state, deterministic=False,
                                n_steps=10000, n_envs=1, record=True, train_state_seed=0, code=code)
    print(f"Saved {video_name} rollout (InfoGAIL code {code}) to: {env.video_file_path}")
