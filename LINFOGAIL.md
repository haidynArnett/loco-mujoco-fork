# LInfoGAIL: Language- and Attribute-Conditioned InfoGAIL

## Method

LInfoGAIL trains a locomotion policy conditioned on a continuous gait-attribute vector derived from language. Its initial H1 experiment uses the Neutral and March clips in `h1_style_data/data/h1_neutral_march_100hz_straight.npz`, paired with per-stride text and measurements in `h1_style_data/labels/stride_labels.csv`. The label file calls the high-knee March style `stomp`.

For each labeled stride $i$, let $x_i$ be its text, $a_i\in\mathbb R^m$ its measured attributes, and $s_t$ an H1 observation. Attributes include cadence, stride length, speed, knee and hip flexion, foot clearance, touchdown speed, elbow bend, shoulder swing, pelvis pitch, and stomp score. Training uses the dataset's attribute means $\mu_a$ and standard deviations $\sigma_a$:

\[
\tilde a_i = \frac{a_i-\mu_a}{\sigma_a+\epsilon}.
\]

Stride frame ranges are converted from their source frequency (30 Hz) to seconds, then to the trajectory's frequency (100 Hz). Each expert transition is paired with the attribute vector for its containing stride. The attribute conditions are sampled per policy episode and held fixed for that episode.

## Frozen CLIP and language-attribute alignment

LInfoGAIL uses the frozen OpenAI CLIP ViT-B/32 text tower $E_{\mathrm{CLIP}}$, which returns a 512-dimensional feature. It does not update CLIP weights during alignment or policy training. Train small projections from text and standardized attributes into a shared style space:

\[
v_i^t=\operatorname{norm}(g_t(E_{\mathrm{CLIP}}(x_i))),\qquad
v_i^a=\operatorname{norm}(g_a(\tilde a_i)).
\]

For a minibatch, let $S_{ij}=(v_i^t)^\top v_j^a/\tau$ and let $P_{ij}$ mark valid positive text/attribute pairs. The mask includes the diagonal pair and repeated identical prompts. Define

\[
\operatorname{MPNCE}(S,P)=-\frac1B\sum_i
\log\frac{\sum_{j:P_{ij}}e^{S_{ij}}}{\sum_j e^{S_{ij}}},\qquad
\mathcal L_{\mathrm{align}}=\tfrac12[\operatorname{MPNCE}(S,P)+\operatorname{MPNCE}(S^\top,P^\top)].
\]

A decoder $h$ predicts the standardized gait attributes from the text code:

\[
\mathcal L_{\mathrm{decode}}=\mathbb E_i\|h(v_i^t)-\tilde a_i\|_2^2,\qquad
\mathcal L_{\mathrm{language}}=\mathcal L_{\mathrm{align}}+\lambda_{\mathrm{decode}}\mathcal L_{\mathrm{decode}}.
\]

At inference the policy condition is the decoder output $z(x)=h(v^t(x))\in\mathbb R^m$. The alignment projection and decoder are saved with the agent; training fits them from the paired stride descriptions and measured attributes before policy training.

## Policy, conditional critic, and posterior

The policy is $\pi_\theta(u_t\mid s_t,z)$, where $u_t$ is the action and $z$ is the continuous attribute condition. The critic receives state and condition together, $D_\omega(s,z)$. Expert samples are paired with their annotated condition, and policy samples are paired with the condition used to generate them. The conditional WGAN-GP critic is optimized in minimization form:

\[
\begin{aligned}
\mathcal L_D ={}&
\mathbb E_{(s_\pi,z)}D_\omega(s_\pi,z)
-\mathbb E_{(s_E,z)}D_\omega(s_E,z)\\
&+\lambda_{\mathrm{GP}}
\mathbb E_{(s_E,s_\pi,z)}
\left(\|\nabla_{\hat s}D_\omega(\hat s,z)\|_2-1\right)^2,
\end{aligned}
\]

where (\hat s=\rho s_E+(1-\rho)s_\pi), (\rho\sim U[0,1]), and (z) is held fixed while differentiating with respect to state. The initial coefficient is (\lambda_{\mathrm{GP}}=10). The critic scores expert transitions higher; the policy maximizes its score.

The InfoGAIL posterior is continuous and temporal. A fixed-size window \(\tau_t\) of recent observations is cleared at episode boundaries. A network predicts the mean and diagonal log standard deviation of a Gaussian \(Q_\phi(z\mid \tau_t)\):

\[
Q_\phi(z\mid \tau_t)=\mathcal N\left(\mu_\phi(\tau_t),\operatorname{diag}(\sigma_\phi^2(\tau_t))\right).
\]

It is trained by negative log likelihood:

\[
\mathcal L_Q=-\mathbb E_{(\tau_t,z)\sim\pi_\theta}\left[\log Q_\phi(z\mid \tau_t)\right].
\]

The log likelihood is also an information reward. The policy reward is

\[
r_t=p_{\mathrm{env}}r_{\mathrm{env},t}
+(1-p_{\mathrm{env}})\left[c_DD_\omega(s_t,z)+b_D
+\beta\log Q_\phi(z\mid \tau_t)
-\eta\|\mu_\phi(\tau_t)-z\|_2^2\right],
\]

where $c_D$ scales the critic score, $b_D$ is the survival bias, $p_{\mathrm{env}}$ controls environment reward, and $\beta$ is `info_coef`. The policy and value function use the existing clipped PPO objective:

\[
\begin{aligned}
\rho_t(\theta)&=\frac{\pi_\theta(u_t\mid s_t,z)}{\pi_{\theta_{\mathrm{old}}}(u_t\mid s_t,z)},\\
L_t^{\mathrm{clip}}&=\min\left(\rho_t\hat A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right),\\
\mathcal L_{\mathrm{PPO}}&=-\mathbb E[L_t^{\mathrm{clip}}]
+c_V\mathcal L_V-c_H\mathcal H(\pi_\theta).
\end{aligned}
\]

The optimizer steps are separate: minimize $\mathcal L_D$ for the critic, $\mathcal L_Q$ for the posterior, and $\mathcal L_{\mathrm{PPO}}$ for policy/value parameters. The CLIP projections and attribute decoder are trained on paired labels before JAX policy training.

## Interpolation and evaluation

For two text commands with conditions $z_A$ and $z_B$, linearly interpolate in standardized attribute space:

\[
z_\alpha=(1-\alpha)z_A+\alpha z_B,\qquad \alpha\in[0,1].
\]

Because the condition coordinates represent measured attributes, this interpolation has a direct attribute interpretation. The resulting policy motion still needs evaluation for attribute fidelity and stability; a linear condition path alone does not guarantee a linear change in generated gait.

## Current limits

The H1 example pairs commands with stride attributes and trains a temporal Gaussian posterior and attribute predictor over the same window. Its mean predicts the requested standardized attributes; the mean-squared attribute error is included as a separate policy reward alongside the Gaussian information reward. The predictor is trained on policy windows against the condition used to generate them, so its fit is measured by condition MAE during training and should be checked against held-out stride metrics.

The current data contains two style families. It supports a proof of concept for Neutral/March conditioning, but it is not enough to establish broad free-form language understanding or interpolation across many walking styles. CLIP is pretrained on image-text pairs rather than gait instructions, which is why the explicit regression to measured gait attributes is included.

## CLIP API

The training utility uses `clip.load("ViT-B/32", device=...)`, `clip.tokenize(texts)`, and `model.encode_text(tokens)` from [OpenAI CLIP](https://github.com/openai/CLIP). CLIP is frozen; the learned language projection and attribute decoder are saved with the policy checkpoint.

References: Ho and Ermon (GAIL, NeurIPS 2016); Li et al. (InfoGAIL, NeurIPS 2017); Gulrajani et al. (WGAN-GP, NeurIPS 2017); Radford et al. (CLIP, ICML 2021).
