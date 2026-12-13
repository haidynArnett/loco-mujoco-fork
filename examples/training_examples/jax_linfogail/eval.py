import argparse
import hashlib
import os
from datetime import datetime

import numpy as np
from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import LInfoGAILJax
from loco_mujoco.task_factories import CustomDatasetConf
from loco_mujoco.trajectory import Trajectory
from omegaconf import OmegaConf

from style_conditions import encode_texts

os.environ["XLA_FLAGS"] = "--xla_gpu_triton_gemm_any=True"
parser = argparse.ArgumentParser(description="Evaluate a continuous-condition LInfoGAIL policy.")
parser.add_argument("--path", required=True, help="Saved LInfoGAIL agent pickle")
group = parser.add_mutually_exclusive_group(required=True)
group.required = False
group.add_argument("--text", help="Run one custom natural-language style command")
group.add_argument("--condition", type=float, nargs="+", help="Run one condition (standardized attribute vector)")
group.add_argument("--mix-text", nargs=2, metavar=("TEXT_A", "TEXT_B"),
                   help="Run one interpolation between two language commands")
parser.add_argument("--alpha", type=float, default=0.5, help="Interpolation weight for TEXT_B in [0,1]")
parser.add_argument("--train-state-seed", type=int, default=0, help="Seed index for a multi-seed checkpoint")
parser.add_argument("--traj", help="Training trajectory override")
parser.add_argument("--use-mujoco", action="store_true")
parser.add_argument("--steps", type=int, default=10000)
args = parser.parse_args()

agent_conf, agent_state = LInfoGAILJax.load_agent(args.path)
config = agent_conf.config
style_dim = int(config.experiment.style_dim)
mapper = OmegaConf.to_container(config.experiment.clip_mapper, resolve=True)
text_weight = np.asarray(mapper["text_projection_weight"], dtype=np.float32)
text_bias = np.asarray(mapper["text_projection_bias"], dtype=np.float32)
attr_weight = np.asarray(mapper["attribute_decoder_weight"], dtype=np.float32)
attr_bias = np.asarray(mapper["attribute_decoder_bias"], dtype=np.float32)


def encode_condition(features):
    projected = features @ text_weight.T + text_bias
    projected /= np.maximum(np.linalg.norm(projected, axis=-1, keepdims=True), 1e-8)
    return projected @ attr_weight.T + attr_bias


if args.text is None and args.condition is None and args.mix_text is None:
    prompts = ["walk normally", "march with high knees"]
    features = encode_texts(prompts, model_name=mapper.get("clip_model", "ViT-B/32"))
    conditions = encode_condition(features)
    rollouts = [(conditions[0], "walking"), (conditions[1], "marching")]
elif args.condition is not None:
    condition = np.asarray(args.condition, dtype=np.float32)
    if condition.shape != (style_dim,):
        parser.error(f"--condition needs {style_dim} standardized values")
    rollouts = [(condition, "custom")]
elif args.mix_text:
    if not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be between 0 and 1")
    features = encode_texts(args.mix_text, model_name=mapper.get("clip_model", "ViT-B/32"))
    cond_a, cond_b = encode_condition(features)
    rollouts = [((1.0 - args.alpha) * cond_a + args.alpha * cond_b, "custom_mix")]
else:
    mapper = OmegaConf.to_container(config.experiment.clip_mapper, resolve=True)
    feature = encode_texts([args.text], model_name=mapper.get("clip_model", "ViT-B/32"))[0]
    rollouts = [(encode_condition(feature[None])[0], "custom")]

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
eval_tag = datetime.now().strftime("linfogail_eval_%Y-%m-%d_%H-%M-%S_%f")

for condition, video_name in rollouts:
    env._viewer_params["recorder_params"] = {"tag": eval_tag, "video_name": video_name}
    if args.use_mujoco:
        LInfoGAILJax.play_policy_mujoco(env, agent_conf, agent_state, deterministic=False,
                                        n_steps=args.steps, record=True,
                                        train_state_seed=args.train_state_seed, condition=condition)
    else:
        LInfoGAILJax.play_policy(env, agent_conf, agent_state, deterministic=False,
                                 n_steps=args.steps, n_envs=1, record=True,
                                 train_state_seed=args.train_state_seed, condition=condition)
    print(f"Saved {video_name} rollout to: {env.video_file_path}")
