import argparse
import hashlib
import os
from datetime import datetime

from loco_mujoco import TaskFactory
from loco_mujoco import algorithms
from loco_mujoco.task_factories import CustomDatasetConf
from loco_mujoco.trajectory import Trajectory
from omegaconf import OmegaConf

from clip_supervision_style_helper import encode_texts, project

os.environ["XLA_FLAGS"] = "--xla_gpu_triton_gemm_any=True"
parser = argparse.ArgumentParser(description="Evaluate a CLIP-supervision policy.")
parser.add_argument("--path", required=True, help="Saved CLIP(Encoder)SupervisionJax agent pickle")
group = parser.add_mutually_exclusive_group(required=True)
group.required = False
group.add_argument("--text", help="Run one custom natural-language style command")
group.add_argument("--mix-text", nargs=2, metavar=("TEXT_A", "TEXT_B"),
                   help="Run one interpolation between two language commands")
parser.add_argument("--alpha", type=float, default=0.5, help="Interpolation weight for TEXT_B in [0,1]")
parser.add_argument("--train-state-seed", type=int, default=0, help="Seed index for a multi-seed checkpoint")
parser.add_argument("--traj", help="Training trajectory override")
parser.add_argument("--use-mujoco", action="store_true")
parser.add_argument("--steps", type=int, default=10000)
args = parser.parse_args()

# the checkpoint's file name is <AlgorithmClass>_saved.pkl
Algo = getattr(algorithms, os.path.basename(args.path).split("_saved")[0])
agent_conf, agent_state = Algo.load_agent(args.path)
config = agent_conf.config
clip_model = config.experiment.clip_model
_projection = OmegaConf.select(config, "experiment.clip_projection", default=None)


def encode(texts):
    """CLIP text embeddings, PCA-compressed when the checkpoint was trained with condition_dim."""
    embeddings = encode_texts(texts, model_name=clip_model)
    return project(embeddings, OmegaConf.to_container(_projection)) if _projection is not None else embeddings

if args.mix_text:
    if not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be between 0 and 1")
    e_a, e_b = encode(args.mix_text)
    rollouts = [((1.0 - args.alpha) * e_a + args.alpha * e_b, "custom_mix")]
elif args.text:
    rollouts = [(encode([args.text])[0], "custom")]
else:
    e_walk, e_march = encode(["walk normally", "march with high knees"])
    rollouts = [(e_walk, "walking"), (e_march, "marching")]

factory = TaskFactory.get_factory_cls(config.experiment.task_factory.name)
OmegaConf.set_struct(config, False)
config.experiment.env_params["headless"] = False
factory_params = OmegaConf.to_container(config.experiment.task_factory.params, resolve=True)
custom_traj_path = args.traj or OmegaConf.select(config, "experiment.custom_traj_path", default=None)
if custom_traj_path:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    if not os.path.isabs(custom_traj_path):
        custom_traj_path = os.path.join(repo_root, custom_traj_path)
    if not os.path.isfile(custom_traj_path):
        parser.error(f"trajectory not found: {custom_traj_path}")
    expected_sha1 = OmegaConf.select(config, "experiment.custom_traj_sha1", default=None)
    if expected_sha1:
        with open(custom_traj_path, "rb") as f:
            actual_sha1 = hashlib.sha1(f.read()).hexdigest()
        if actual_sha1 != expected_sha1:
            parser.error("trajectory SHA1 does not match the checkpoint; pass the original training trajectory")
    factory_params.pop("default_dataset_conf", None)
    factory_params["custom_dataset_conf"] = CustomDatasetConf(traj=Trajectory.load(custom_traj_path))
env = factory.make(**config.experiment.env_params, **factory_params)
eval_tag = datetime.now().strftime("clip_supervision_eval_%Y-%m-%d_%H-%M-%S_%f")

for condition, video_name in rollouts:
    env._viewer_params["recorder_params"] = {"tag": eval_tag, "video_name": video_name}
    if args.use_mujoco:
        Algo.play_policy_mujoco(env, agent_conf, agent_state, deterministic=False,
                                              n_steps=args.steps, record=True,
                                              train_state_seed=args.train_state_seed, condition=condition)
    else:
        Algo.play_policy(env, agent_conf, agent_state, deterministic=False,
                                       n_steps=args.steps, n_envs=1, record=True,
                                       train_state_seed=args.train_state_seed, condition=condition)
    print(f"Saved {video_name} rollout to: {env.video_file_path}")
