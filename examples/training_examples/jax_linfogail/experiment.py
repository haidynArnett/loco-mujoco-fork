import os
import sys
import hashlib
import jax
import jax.numpy as jnp
import wandb
from dataclasses import fields
from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import LInfoGAILJax
from loco_mujoco.utils.metrics import QuantityContainer
from loco_mujoco.utils import MetricsHandler
from loco_mujoco.trajectory import Trajectory
from loco_mujoco.task_factories import CustomDatasetConf

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf, open_dict
import traceback
import pandas as pd

from style_conditions import encode_texts, build_expert_conditions


@hydra.main(version_base=None, config_path="./", config_name="conf")
def experiment(config: DictConfig):
    try:

        expert_dataset_path = "expert_traj.npz"

        os.environ['XLA_FLAGS'] = (
            '--xla_gpu_triton_gemm_any=True ')

        # Accessing the current sweep number
        result_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir

        # setup wandb
        wandb.login()
        config_dict = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
        run = wandb.init(project=config.wandb.project, config=config_dict)

        # get task factory
        factory = TaskFactory.get_factory_cls(config.experiment.task_factory.name)

        # optional custom trajectory (made with make_locomujoco_traj.py). CustomDatasetConf needs a Trajectory
        # object, so it cannot be written in conf.yaml; the yaml only holds the path.
        factory_params = OmegaConf.to_container(config.experiment.task_factory.params, resolve=True)
        custom_traj_path = OmegaConf.select(config, "experiment.custom_traj_path", default=None)
        if custom_traj_path:
            custom_traj_path = to_absolute_path(custom_traj_path)  # loading uses the absolute path
            with open(custom_traj_path, "rb") as f:
                custom_traj_sha1 = hashlib.sha1(f.read()).hexdigest()
            # saved with the agent without local folders: the path inside the repository (root = three folders above
            # this file's folder), or only the file name for a file outside it, plus the sha1 of the file
            saved_traj_path = os.path.basename(custom_traj_path)
            repo_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
            for root, path in ((os.path.abspath(repo_root), os.path.abspath(custom_traj_path)),
                               (os.path.realpath(repo_root), os.path.realpath(custom_traj_path))):
                if os.path.normcase(path).startswith(os.path.normcase(os.path.join(root, ""))):
                    saved_traj_path = os.path.relpath(path, root).replace(os.sep, "/")
                    break
            with open_dict(config.experiment):
                config.experiment.custom_traj_path = saved_traj_path
                config.experiment.custom_traj_sha1 = custom_traj_sha1
            factory_params.pop("default_dataset_conf", None)  # train on the custom data only
            factory_params["custom_dataset_conf"] = CustomDatasetConf(traj=Trajectory.load(custom_traj_path))
            # one cache file per trajectory content, so a changed trajectory never reuses an old expert dataset
            expert_dataset_path = f"expert_traj_custom_{custom_traj_sha1[:12]}.npz"

        # create env
        env = factory.make(**config.experiment.env_params, **factory_params)

        # check if dataset file exists
        if not os.path.exists(expert_dataset_path):
            expert_dataset = env.create_dataset()
            # save trajectory with expert transitions to speed-up loading next time
            new_traj = Trajectory(info=env.th.traj.info, data=env.th.traj.data,
                                  obs_container=env.obs_container, transitions=expert_dataset)
            new_traj.save(expert_dataset_path)
        else:
            # if it exists, load it
            new_traj = Trajectory.load(expert_dataset_path)
            env.load_trajectory(new_traj)
            expert_dataset = env.create_dataset()

        # Pair every expert transition with its measured stride attributes. CLIP stays frozen;
        # the contrastive text/attribute projections and decoder are fit once and saved.
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
        labels_path = os.path.join(repo_root, "h1_style_data", "labels", "stride_labels.csv")
        labels = pd.read_csv(labels_path)
        clip_features = encode_texts(labels["text"].astype(str).tolist(), model_name=config.experiment.clip_model)
        expert_conditions, clip_mapper = build_expert_conditions(
            custom_traj_path, labels_path, expert_dataset.observations.shape[0], clip_features,
            source_fps=float(config.experiment.source_fps),
            language_style_dim=int(config.experiment.language_style_dim),
            align_epochs=int(config.experiment.language_align_epochs),
            temperature=float(config.experiment.language_temperature),
            decode_coef=float(config.experiment.language_decode_coef))
        with open_dict(config.experiment):
            config.experiment.clip_mapper = clip_mapper

        # get initial agent configuration
        resume_path = OmegaConf.select(config, "experiment.resume_path", default=None)
        resume_state = None
        if resume_path:
            resume_path = to_absolute_path(resume_path)
            agent_conf, resume_state = LInfoGAILJax.load_agent(resume_path)
            # Keep the checkpoint's model and optimizer configuration, changing only
            # the number of additional environment steps for this continuation.
            with open_dict(agent_conf.config.experiment):
                exp = agent_conf.config.experiment
                exp.total_timesteps = float(config.experiment.total_timesteps)
                exp.num_updates = exp.total_timesteps // exp.num_steps // exp.num_envs
                exp.validation_interval = exp.num_updates // exp.validation.num
                exp.validation.num = int(exp.num_updates // exp.validation_interval)
                exp.proportion_env_reward = float(config.experiment.proportion_env_reward)
                exp.clip_mapper = clip_mapper
            with open_dict(config.experiment):
                config.experiment.num_updates = agent_conf.config.experiment.num_updates
                config.experiment.validation_interval = agent_conf.config.experiment.validation_interval
                config.experiment.validation.num = agent_conf.config.experiment.validation.num
            agent_conf = agent_conf.add_style_data(expert_dataset, expert_conditions)
            run.config.update({"resumed_from": resume_path,
                               "continuation_timesteps": config.experiment.total_timesteps,
                               "proportion_env_reward": config.experiment.proportion_env_reward})
        else:
            agent_conf = LInfoGAILJax.init_agent_conf(env, config)
            agent_conf = agent_conf.add_style_data(expert_dataset, expert_conditions)
        run.config.update({"clip_model": config.experiment.clip_model,
                           "style_attributes": clip_mapper["attribute_columns"],
                           "language_alignment_loss": clip_mapper["alignment_loss"],
                           "language_attribute_decode_loss": clip_mapper["attribute_decode_loss"]})

        # setup metric handler (optional)
        mh = MetricsHandler(config, env) if config.experiment.validation.active else None

        # build training function
        if resume_state is None:
            train_fn = LInfoGAILJax.build_train_fn(env, agent_conf, mh=mh)
        else:
            train_fn = LInfoGAILJax.build_resume_train_fn(env, agent_conf, mh=mh)

        # jit and vmap training function
        train_fn = jax.jit(jax.vmap(train_fn)) if config.experiment.n_seeds > 1 else jax.jit(train_fn)

        # get rng keys and run training
        seed_offset = int(getattr(config.experiment, "seed_offset", 0) or 0)
        print("training seed keys from", seed_offset + 1)
        rngs = [jax.random.PRNGKey(seed_offset + i) for i in range(config.experiment.n_seeds+1)]
        rng, _rng = rngs[0], jnp.squeeze(jnp.vstack(rngs[1:]))
        if resume_state is None:
            out = train_fn(_rng)
        else:
            _rng = jax.random.fold_in(_rng, resume_state.train_state.step)
            out = train_fn(_rng, resume_state)

        # save agent state
        agent_state = out["agent_state"]
        save_path = LInfoGAILJax.save_agent(result_dir, agent_conf, agent_state)
        run.config.update({"agent_save_path": save_path})

        import time
        t_start = time.time()
        # get the metrics and log them
        if not config.experiment.debug:
            training_metrics = out["training_metrics"]
            validation_metrics = out["validation_metrics"]

            # calculate mean across seeds
            training_metrics = jax.tree.map(lambda x: jnp.mean(jnp.atleast_2d(x), axis=0), training_metrics)
            validation_metrics = jax.tree.map(lambda x: jnp.mean(jnp.atleast_2d(x), axis=0), validation_metrics)

            # Keep per-update metrics beside the checkpoint for offline analysis.
            import numpy as np
            try:
                metric_values = {field.name: getattr(training_metrics, field.name) for field in fields(training_metrics)}
            except TypeError:
                metric_values = training_metrics._asdict()
            np.savez(os.path.join(result_dir, "training_metrics.npz"),
                     **{key: np.asarray(value) for key, value in metric_values.items()
                        if hasattr(value, "shape")})

            for i in range(len(training_metrics.mean_episode_return)):
                run.log({"Mean Episode Return": training_metrics.mean_episode_return[i],
                         "Mean Episode Length": training_metrics.mean_episode_length[i],
                         "Discriminator/Critic Score Policy": training_metrics.discriminator_output_policy[i],
                         "Discriminator/Critic Score Expert": training_metrics.discriminator_output_expert[i],
                         "Posterior/Loss": training_metrics.posterior_loss[i],
                         "Posterior/Condition MAE": training_metrics.condition_mae[i],
                         "Posterior/Mean Log Q": training_metrics.mean_log_posterior[i]},
                        step=int(training_metrics.max_timestep[i]))

                if (i+1) % config.experiment.validation_interval == 0 and config.experiment.validation.active:
                    run.log({"Validation Info/Mean Episode Return": validation_metrics.mean_episode_return[i],
                             "Validation Info/Mean Episode Length": validation_metrics.mean_episode_length[i]},
                            step=int(training_metrics.max_timestep[i]))

                    # log all measures
                    metrics_to_log = {}
                    for field in fields(validation_metrics):
                        attr = getattr(validation_metrics, field.name)
                        if isinstance(attr, QuantityContainer):
                            measure_name = field.name
                            for field_attr in fields(attr):
                                attr_name = field_attr.name
                                attr_value = getattr(attr, attr_name)
                                if attr_value.size > 0:
                                    metrics_to_log[f"Validation Measures/{measure_name}/{attr_name}"] = attr_value[i]

                    run.log(metrics_to_log, step=int(training_metrics.max_timestep[i]))

                    # metric for used for wandb sweep (optional)
                    site_rpos = validation_metrics.euclidean_distance.site_rpos[i]
                    site_rrotvec = validation_metrics.euclidean_distance.site_rpos[i]
                    site_rvel = validation_metrics.euclidean_distance.site_rpos[i]
                    run.log({"Metric for Sweep": site_rpos + site_rrotvec + site_rvel},
                            step=int(training_metrics.max_timestep[i]))

        print(f"Time taken to log metrics: {time.time() - t_start}s")
        # run the environment with the trained agent to record video
        LInfoGAILJax.play_policy(env, agent_conf, agent_state, deterministic=True, n_steps=200, n_envs=1,
                                 record=True, train_state_seed=0,
                                 condition=jnp.zeros(config.experiment.style_dim, dtype=jnp.float32))
        video_file = env.video_file_path
        run.log({"Agent Video": wandb.Video(video_file)})
        wandb.finish()

    except Exception:
        with open("experiment_crash.log", "w") as f:
            f.write(traceback.format_exc())
        raise


if __name__ == "__main__":
    experiment()
