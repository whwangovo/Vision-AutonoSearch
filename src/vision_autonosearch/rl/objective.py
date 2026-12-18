"""Per-trajectory advantage scales that turn veRL's token-mean loss into the joint objective

    L = 1/2 L_VAI + 1/2 L_VQA + beta L_KL,   L_k = (1/N_k) sum_{i in B_k, t} m_it l_it.

veRL's token-mean divides the summed clipped loss of an optimizer mini-batch by its Z valid tokens. The
clipped PPO term (including dual clip) is positively homogeneous in the advantage A, so multiplying the
advantages of task k by w_k = Z / (T * N_k), with T the number of tasks present in that mini-batch, gives
exactly sum_k (1/T) L_k for the policy term and leaves the KL term (no advantage) unchanged. With one task
present the weight is 1 and the loss is plain token-mean.

The weights must be computed over the same token sets the optimizer normalizes. `minibatch_ids` reproduces
how veRL splits a rollout batch: contiguous equal chunks per data-parallel rank, then each rank's chunk into
consecutive mini-batches; mini-batch j is the union of every rank's j-th slice.
"""
from collections import defaultdict


def minibatch_ids(n, dp_size, minibatch_trajectories):
    """Optimizer mini-batch index of each trajectory in a rollout batch of n trajectories."""
    if n % dp_size or minibatch_trajectories % dp_size:
        raise ValueError('Batch and mini-batch sizes must divide evenly over data-parallel ranks')
    per_rank, per_rank_mini = n // dp_size, minibatch_trajectories // dp_size
    if per_rank % per_rank_mini:
        raise ValueError('Each rank needs a whole number of mini-batches')
    return [(i % per_rank) // per_rank_mini for i in range(n)]


def task_weights(tasks, tokens, groups):
    """w_i for each trajectory. tasks[i] is its task, tokens[i] its trained tokens (0 if masked), groups[i]
    the normalization set it belongs to (an optimizer mini-batch, or one set for the whole batch)."""
    total, per_task = defaultdict(int), defaultdict(int)
    for task, count, group in zip(tasks, tokens, groups):
        total[group] += count
        per_task[group, task] += count
    present = defaultdict(set)
    for (group, task), count in per_task.items():
        if count:
            present[group].add(task)
    weights = []
    for task, group in zip(tasks, groups):
        count = per_task[group, task]
        weights.append(total[group] / (len(present[group]) * count) if count else 0.0)
    return weights


def balance(tasks, tokens, mode, *, dp_size=None, minibatch_trajectories=None):
    if mode == 'none':
        return [1.0] * len(tasks)
    if mode == 'batch':
        return task_weights(tasks, tokens, [0] * len(tasks))
    if mode == 'minibatch':
        return task_weights(tasks, tokens, minibatch_ids(len(tasks), dp_size, minibatch_trajectories))
    raise ValueError(f'Unknown task balance mode {mode!r}')
