"""Build CLIP-to-attribute conditions and per-transition expert labels for LInfoGAIL."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

ATTRIBUTE_COLUMNS = [
    "cadence_spm", "stride_len_m", "speed_m_s", "knee_max_deg", "hip_flex_max_deg",
    "clearance_cm", "touchdown_speed_m_s", "elbow_bend_deg", "shoulder_swing_deg",
    "pelvis_pitch_deg", "stomp_score",
]


def encode_texts(texts, model_name="ViT-B/32", device="cpu"):
    """Encode descriptions with frozen OpenAI CLIP on CPU by default.

    Keeping this small preprocessing step on CPU avoids PyTorch CUDA architecture
    mismatches (for example, a CUDA 13 wheel on a V100), and leaves GPU memory for JAX.
    """
    try:
        # OpenAI CLIP's module-level default device calls torch.cuda.is_available()
        # while importing, even when this call explicitly requests CPU. Filter only
        # the resulting unsupported-GPU warning; CLIP itself stays on CPU.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"Found GPU0 .*compute capability")
            import clip
            import torch
    except ImportError as exc:
        raise RuntimeError(
            "LInfoGAIL text encoding needs OpenAI CLIP. Install it with: "
            "pip install git+https://github.com/openai/CLIP.git"
        ) from exc

    device = device or "cpu"
    model, _ = clip.load(model_name, device=device, jit=False)
    model.eval()
    batches = []
    with torch.no_grad():
        for start in range(0, len(texts), 128):
            tokens = clip.tokenize(list(texts[start:start + 128])).to(device)
            features = model.encode_text(tokens).float()
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            batches.append(features.cpu().numpy())
    return np.concatenate(batches, axis=0).astype(np.float32)


def fit_clip_attribute_mapper(text_features, attributes, texts, style_dim=16, epochs=200,
                              batch_size=128, temperature=0.07, decode_coef=1.0):
    """Fit CLIP/attribute projections with symmetric multi-positive InfoNCE and attribute decoding."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    x = np.asarray(text_features, dtype=np.float32)
    y = np.asarray(attributes, dtype=np.float32)
    attr_mean = y.mean(axis=0)
    attr_scale = y.std(axis=0).clip(1e-6)
    y_norm = (y - attr_mean) / attr_scale
    if x.shape[0] != y_norm.shape[0] or len(texts) != len(x):
        raise ValueError("CLIP text features, text strings, and stride attributes must have matching rows.")

    # This mapper is tiny and trained only once on the stride labels. Use CPU so that
    # CLIP preprocessing does not require a PyTorch build matching the training GPU.
    device = "cpu"
    torch.manual_seed(0)
    text_t = torch.as_tensor(x, device=device)
    attr_t = torch.as_tensor(y_norm, device=device)
    positive = torch.as_tensor(
        np.equal.outer(np.asarray(texts, dtype=str), np.asarray(texts, dtype=str)),
        dtype=torch.bool, device=device)

    class AlignmentModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.text_projection = nn.Linear(x.shape[1], style_dim)
            self.attribute_projection = nn.Linear(y_norm.shape[1], style_dim)
            self.attribute_decoder = nn.Linear(style_dim, y_norm.shape[1])

        def forward(self, text, attrs):
            z_text = F.normalize(self.text_projection(text), dim=-1)
            z_attr = F.normalize(self.attribute_projection(attrs), dim=-1)
            return z_text, z_attr, self.attribute_decoder(z_text)

    model = AlignmentModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def multi_positive_nce(logits, positive_mask):
        numerator = torch.logsumexp(logits.masked_fill(~positive_mask, -torch.inf), dim=1)
        denominator = torch.logsumexp(logits, dim=1)
        return -(numerator - denominator).mean()

    for _ in range(epochs):
        permutation = torch.randperm(len(x), device=device)
        for start in range(0, len(x), batch_size):
            idx = permutation[start:start + batch_size]
            if idx.numel() < 2:
                continue
            z_text, z_attr, decoded = model(text_t[idx], attr_t[idx])
            logits = (z_text @ z_attr.T) / temperature
            pos = positive[idx][:, idx]
            align = 0.5 * (multi_positive_nce(logits, pos) + multi_positive_nce(logits.T, pos.T))
            decode = F.mse_loss(decoded, attr_t[idx])
            loss = align + decode_coef * decode
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    state = model.cpu().state_dict()
    mapper = {
        "text_projection_weight": state["text_projection.weight"].numpy().astype(np.float32).tolist(),
        "text_projection_bias": state["text_projection.bias"].numpy().astype(np.float32).tolist(),
        "attribute_decoder_weight": state["attribute_decoder.weight"].numpy().astype(np.float32).tolist(),
        "attribute_decoder_bias": state["attribute_decoder.bias"].numpy().astype(np.float32).tolist(),
        "attribute_mean": attr_mean.astype(np.float32).tolist(),
        "attribute_scale": attr_scale.astype(np.float32).tolist(),
        "attribute_columns": ATTRIBUTE_COLUMNS,
        "clip_model": "ViT-B/32",
        "style_dim": style_dim,
        "temperature": temperature,
        "alignment_loss": float(align.detach().cpu()),
        "attribute_decode_loss": float(decode.detach().cpu()),
    }
    return mapper, y_norm.astype(np.float32)


def build_expert_conditions(trajectory_path, labels_path, transition_count, clip_features, source_fps=30.0,
                            language_style_dim=16, align_epochs=200, temperature=0.07, decode_coef=1.0):
    """Map source stride labels onto flattened 100 Hz expert transitions and fit the text mapper."""
    labels = pd.read_csv(labels_path)
    required = {"clip", "style", "start_frame", "end_frame", "text", *ATTRIBUTE_COLUMNS}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"Stride labels are missing columns: {sorted(missing)}")
    attributes = labels[ATTRIBUTE_COLUMNS].to_numpy(dtype=np.float32)
    mapper, attr_norm = fit_clip_attribute_mapper(
        clip_features, attributes, labels["text"].astype(str).tolist(),
        style_dim=language_style_dim, epochs=align_epochs,
        temperature=temperature, decode_coef=decode_coef)

    data = np.load(trajectory_path, allow_pickle=False)
    splits = np.asarray(data["split_points"], dtype=np.int64)
    target_fps = float(data["frequency"])
    if len(splits) < 2 or splits[0] != 0 or splits[-1] != len(data["qpos"]):
        raise ValueError("Trajectory has invalid split_points; expected [0, ..., number_of_frames].")

    # The provided trajectory stores Neutral first and March second. Label clip names are the
    # 100STYLE source names; match each by its style word and preserve the trajectory split order.
    groups = []
    for i in range(len(splits) - 1):
        if i == 0:
            group = labels[labels["style"].str.lower() == "neutral"]
        elif i == 1:
            group = labels[labels["style"].str.lower().isin(["stomp", "march"])]
        else:
            raise ValueError("The initial LInfoGAIL data adapter expects Neutral and March clips.")
        if group.empty:
            raise ValueError(f"No stride annotations found for trajectory clip {i}.")
        groups.append(group)

    per_transition = []
    for i, group in enumerate(groups):
        start, stop = int(splits[i]), int(splits[i + 1])
        # create_dataset emits frames [start, stop-1) as observations; the clip's final
        # frame is omitted because it has no following transition.
        frame_times = np.arange(stop - start - 1, dtype=np.float64) / target_fps
        row_start = group["start_frame"].to_numpy(dtype=np.float64) / source_fps
        row_end = group["end_frame"].to_numpy(dtype=np.float64) / source_fps
        row_center = (row_start + row_end) / 2.0
        attrs = group[ATTRIBUTE_COLUMNS].to_numpy(dtype=np.float32)
        # Assign each frame its containing stride; uncovered clip edges use the nearest stride.
        indices = np.argmin(np.abs(frame_times[:, None] - row_center[None, :]), axis=1)
        contained = (frame_times[:, None] >= row_start[None, :]) & (frame_times[:, None] < row_end[None, :])
        has_contained = contained.any(axis=1)
        indices[has_contained] = contained[has_contained].argmax(axis=1)
        per_transition.append(attrs[indices])

    conditions = np.concatenate(per_transition, axis=0)
    if conditions.shape[0] != transition_count:
        raise ValueError(
            f"Trajectory has {conditions.shape[0]} labeled observations but expert dataset has "
            f"{transition_count}; check split_points and trajectory cache."
        )
    mean = np.asarray(mapper["attribute_mean"], dtype=np.float32)
    scale = np.asarray(mapper["attribute_scale"], dtype=np.float32)
    conditions = (conditions - mean) / scale
    return conditions.astype(np.float32), mapper
