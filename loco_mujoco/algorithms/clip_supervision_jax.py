from omegaconf import open_dict

from loco_mujoco.algorithms.linfogail_jax import LInfoGAILJax


class CLIPSupervisionJax(LInfoGAILJax):
    """
    End-to-end language baseline: conditional adversarial imitation on frozen CLIP caption embeddings.

        offline     caption -> CLIP -> e;  each expert transition gets its stride's e
        training    e ~ caption pool;  pi(a | s, e);  critic D(s, e) vs expert states with the same caption
                    reward = D(s, e) + reward_bias [+ speed_reward_coef * speed reward, if set in the config]
        inference   text -> CLIP -> e -> pi

    No gait attributes, no text->attribute mapper, no posterior reward. The inherited posterior is still fitted
    (one step per update) but carries zero weight in the reward. The label-free expert-speed reward is taken from the
    config as is (off in conf.yaml, 5.0 in conf_K.yaml, the same as InfoGAIL K).
    """

    @classmethod
    def init_agent_conf(cls, env, config):
        with open_dict(config.experiment):
            config.experiment.info_coef = 0.0 # no info in GAIL
            config.experiment.info_ramp_start = None
            config.experiment.attribute_coef = 0.0 # no attribute supervision
            config.experiment.n_post_epochs = 1
        return super().init_agent_conf(env, config)
