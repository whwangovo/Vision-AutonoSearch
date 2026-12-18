"""Small runtime patches to veRL, installed only inside this trainer's processes.

They were needed with the pinned veRL commit (see README) and are kept narrow: each one asserts the
shape of what it replaces where that can drift.
"""
from contextlib import contextmanager

import numpy as np


def install_position_fix():
    """Qwen mRoPE position_ids are (bs, channels, seq). When every sequence in a micro-batch has the same
    length, torch cannot infer which dimension is ragged; concatenate along the sequence explicitly."""
    from verl.trainer.ppo import ray_trainer
    from verl.utils import tensordict_utils as tu
    from verl.workers.utils.padding import left_right_2_no_padding as original

    if getattr(ray_trainer.left_right_2_no_padding, '_vas', False):
        return

    def left_right_2_no_padding(data):
        positions, mask = data['position_ids'], data['attention_mask']
        output = original(data)
        if positions.dim() == 3 and not positions.is_nested:
            items = [positions[i, :, mask[i].bool()] for i in range(len(positions))]
            output['position_ids'] = tu.nested_tensor_from_tensor_list(items, ragged_idx=2)
        return output

    left_right_2_no_padding._vas = True
    ray_trainer.left_right_2_no_padding = left_right_2_no_padding


def install_empty_loss_guard():
    """Dropped image groups have all-zero masks. Keep a differentiable zero loss when a micro-batch or a
    whole mini-batch has no valid token instead of dividing by zero; valid-token normalization is unchanged."""
    from verl.trainer.ppo import core_algos
    from verl.workers.utils import losses

    original = core_algos.agg_loss
    if getattr(original, '_vas', False):
        return

    def safe(loss_mat, loss_mask, loss_agg_mode, **kwargs):
        for name in ('batch_num_tokens', 'global_batch_size'):
            if kwargs.get(name) is not None and kwargs[name] == 0:
                kwargs[name] = 1
        if kwargs.get('batch_num_tokens') is None and kwargs.get('dp_size', 1) == 1 and not loss_mask.any():
            return (loss_mat * loss_mask).sum()
        return original(loss_mat, loss_mask, loss_agg_mode, **kwargs)

    safe._vas = True
    core_algos.agg_loss = safe
    losses.agg_loss = safe


def install_kept_group_metrics():
    """Report data metrics over trained trajectories only; dropped groups are counted separately."""
    from verl.trainer.ppo import ray_trainer as rt

    original = rt.compute_data_metrics
    if getattr(original, '_vas', False):
        return

    def filtered(batch, use_critic=True):
        keep = batch.non_tensor_batch.get('vas_group_kept')
        if keep is None:
            return original(batch, use_critic)
        keep = np.asarray(keep, dtype=bool)
        metrics = {'vas/kept_trajectories': int(keep.sum()), 'vas/dropped_trajectories': int((~keep).sum())}
        if keep.any():
            metrics.update(original(batch.select_idxs(np.flatnonzero(keep)), use_critic))
        return metrics

    filtered._vas = True
    rt.compute_data_metrics = filtered


def install_gradient_sync_each_micro_batch():
    """FSDP2 memory fix: reduce-scatter gradients after every micro-batch instead of holding unsharded
    gradients across the accumulation (the no_sync path ran out of memory at 32K context). Optimizer steps,
    loss normalization and the effective mini-batch are unchanged; only the reduction order differs."""
    from verl.utils.fsdp_utils import fsdp_version
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    @contextmanager
    def sync_each_micro_batch(engine, *, is_last_micro_batch):
        if fsdp_version(engine.module) != 2:
            raise RuntimeError('Per-micro-batch gradient sync is verified for FSDP2 only')
        engine.module.set_requires_gradient_sync(True)
        yield

    FSDPEngine._gradient_sync_context = sync_each_micro_batch


def install_driver():
    install_position_fix()
    install_empty_loss_guard()
    install_kept_group_metrics()


def install_worker():
    install_empty_loss_guard()
    install_gradient_sync_each_micro_batch()
