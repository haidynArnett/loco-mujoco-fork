from functools import partial

import jax
import numpy as np
from tqdm import tqdm

_bar = None


def report_progress(update, total, episode_length, episode_return):
    """Call inside a jitted training step: advances one tqdm bar on the host. Safe under vmap over seeds."""
    jax.debug.callback(partial(_update_bar, total=int(total)), update, episode_length, episode_return)


def _update_bar(update, episode_length, episode_return, total):
    global _bar
    update = int(np.max(update))
    if _bar is None or _bar.total != total or update < min(_bar.n, 2):   # a new run starts at update 1
        _bar = tqdm(total=total, desc="training", unit="update", dynamic_ncols=True)
    if update <= _bar.n:
        return

    _bar.update(update - _bar.n)
    _bar.set_postfix(ep_len=f"{np.mean(episode_length):.0f}", ret=f"{np.mean(episode_return):.1f}")
    if _bar.n >= total:
        _bar.close()
