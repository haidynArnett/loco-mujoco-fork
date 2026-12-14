"""Per-transition CLIP caption conditions for the CLIP-supervision baseline. No gait attributes are read."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "jax_linfogail"))
from style_conditions import encode_texts  # noqa: E402


def build_expert_text_conditions(trajectory_path, labels_path, transition_count, source_fps=30.0,
                                 clip_model="ViT-B/32", condition_dim=None, projection=None):
    """Give every expert transition the frozen CLIP embedding of its stride's caption.

    With condition_dim (or a saved projection) the embedding is compressed with PCA. Returns (conditions, captions,
    projection); projection is None for the raw CLIP embedding.
    """
    labels = pd.read_csv(labels_path)
    missing = {"style", "start_frame", "end_frame", "text"} - set(labels.columns)
    if missing:
        raise ValueError(f"Stride labels are missing columns: {sorted(missing)}")

    captions, caption_ids = np.unique(labels["text"].astype(str).to_numpy(), return_inverse=True)
    embeddings = encode_texts(captions.tolist(), model_name=clip_model)

    rows = stride_rows(trajectory_path, labels, transition_count, source_fps)
    conditions = embeddings[caption_ids[rows]].astype(np.float32)
    if projection is None and condition_dim:
        projection = fit_pca(conditions, condition_dim)
    if projection is not None:
        conditions = project(conditions, projection)
    return conditions, captions.tolist(), projection


def fit_pca(embeddings, condition_dim):
    """PCA of the per-transition caption embeddings, capped at the number of directions the captions span."""
    mean = embeddings.mean(0)
    _, _, vt = np.linalg.svd(embeddings - mean, full_matrices=False)
    k = min(int(condition_dim), len(np.unique(embeddings, axis=0)) - 1)  # n distinct captions span n - 1 directions
    if k < condition_dim:
        print(f"condition_dim {condition_dim} capped at {k}: the captions span only {k} directions")
    return {"mean": mean.tolist(), "components": vt[:k].tolist()}


def project(embeddings, projection):
    """Map CLIP embeddings (..., 512) to the PCA condition (..., k)."""
    mean = np.asarray(projection["mean"], dtype=np.float32)
    components = np.asarray(projection["components"], dtype=np.float32)
    return ((np.asarray(embeddings, dtype=np.float32) - mean) @ components.T).astype(np.float32)


def stride_rows(trajectory_path, labels, transition_count, source_fps):
    """Row of `labels` that each flattened expert transition belongs to (same assignment as LInfoGAIL)."""
    data = np.load(trajectory_path, allow_pickle=False)
    splits = np.asarray(data["split_points"], dtype=np.int64)
    target_fps = float(data["frequency"])
    if len(splits) != 3 or splits[0] != 0 or splits[-1] != len(data["qpos"]):
        raise ValueError("Expected a Neutral clip then a March clip: split_points = [0, n_neutral, n_total].")

    styles = labels["style"].str.lower()
    clip_groups = [labels[styles == "neutral"], labels[styles.isin(["stomp", "march"])]]

    rows = []
    for (start, stop), group in zip(zip(splits[:-1], splits[1:]), clip_groups):
        if group.empty:
            raise ValueError("No stride annotations found for one of the trajectory clips.")
        frame_t = np.arange(stop - start - 1) / target_fps
        row_start = group["start_frame"].to_numpy(dtype=np.float64) / source_fps
        row_end = group["end_frame"].to_numpy(dtype=np.float64) / source_fps

        nearest = np.argmin(np.abs(frame_t[:, None] - (row_start + row_end)[None, :] / 2), axis=1)
        inside = (frame_t[:, None] >= row_start[None, :]) & (frame_t[:, None] < row_end[None, :])
        nearest[inside.any(axis=1)] = inside[inside.any(axis=1)].argmax(axis=1)
        rows.append(labels.index.get_indexer(group.index[nearest]))

    rows = np.concatenate(rows)
    if len(rows) != transition_count:
        raise ValueError(f"{len(rows)} labeled transitions, but the expert dataset has {transition_count}.")
    return rows
