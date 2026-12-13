import argparse
import hashlib
import os
from datetime import datetime

from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import CLIPSupervisionJax
from loco_mujoco.task_factories import CustomDatasetConf
from loco_mujoco.trajectory import Trajectory
from omegaconf import OmegaConf

from clip_supervision import encode_texts

os.environ["XLA_FLAGS"] = "--xla_gpu_triton_gemm_any=True"
parser = argparse.ArgumentParser(description="Evaluate a CLIP-supervision policy.")
parser.add_argument("--path", required=True, help="Saved CLIPSupervisionJax agent pickle")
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

agent_conf, agent_state = CLIPSupervisionJax.load_agent(args.path)
config = agent_conf.config
clip_model = config.experiment.clip_model

if args.mix_text:
    if not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be between 0 and 1")
    e_a, e_b = encode_texts(args.mix_text, model_name=clip_model)
    rollouts = [((1.0 - args.alpha) * e_a + args.alpha * e_b, "custom_mix")]
elif args.text:
    rollouts = [(encode_texts([args.text], model_name=clip_model)[0], "custom")]
else:
    e_walk, e_march = encode_texts(["walk normally", "march with high knees"], model_name=clip_model)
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
        CLIPSupervisionJax.play_policy_mujoco(env, agent_conf, agent_state, deterministic=False,
                                              n_steps=args.steps, record=True,
                                              train_state_seed=args.train_state_seed, condition=condition)
    else:
        CLIPSupervisionJax.play_policy(env, agent_conf, agent_state, deterministic=False,
                                       n_steps=args.steps, n_envs=1, record=True,
                                       train_state_seed=args.train_state_seed, condition=condition)
    print(f"Saved {video_name} rollout to: {env.video_file_path}")
