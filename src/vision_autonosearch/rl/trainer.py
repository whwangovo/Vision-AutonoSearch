"""Synchronous GRPO with ECCR on veRL.

Per rollout batch (64 inputs x G=8 trajectories):
  1. the agent loop has produced every trajectory and its S (VAI or VQA);
  2. before the update, each VAI group gets its comparisons P on a random cycle of eligible candidates, R = S + lambda P,
     and A = R - group mean R; VQA groups use R = S. All judgments are frozen before the update;
  3. a group with any unscored trajectory is dropped (zero mask), never zero-filled;
  4. advantages are scaled per task so the optimizer sees 1/2 L_VAI + 1/2 L_VQA (objective.py);
  5. veRL runs the usual two PPO mini-batch updates with KL to the frozen SFT reference.
A batch with no trainable group stops before the optimizer step.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np
import ray
import torch
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer import main_ppo_v0 as legacy
from verl.trainer.ppo import ray_trainer as rt
from verl.workers.engine_workers import ActorRolloutRefWorker

from vision_autonosearch.reward import digest_seed, scoring
from vision_autonosearch.rl import objective, patches, settings


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding='utf-8')
    tmp.replace(path)


def write_advantages(tensors, groups, results):
    """Write R on each trajectory's last generated token and A on all its generated tokens; zero the
    masks of dropped groups. Returns the per-trajectory keep mask."""
    keep = np.zeros(len(tensors['response_mask']), dtype=bool)
    for name in ('token_level_scores', 'token_level_rewards', 'advantages', 'returns'):
        tensors[name].zero_()
    for sid, indices in groups.items():
        result = results[sid]
        if result['discarded']:
            continue
        for k, index in enumerate(indices):
            active = tensors['response_mask'][index].bool()
            if not active.any():
                raise ValueError(f'Scored trajectory of {sid} has no generated tokens')
            last = active.nonzero()[-1].item()
            keep[index] = True
            tensors['token_level_scores'][index, last] = result['R'][k]
            tensors['token_level_rewards'][index, last] = result['R'][k]
            tensors['advantages'][index, active] = result['A'][k]
            tensors['returns'][index, active] = result['A'][k]
    dropped = torch.as_tensor(~keep, device=tensors['response_mask'].device)
    for name in ('response_mask', 'advantages', 'returns'):
        tensors[name][dropped] = 0
    return keep


class VASTrainer(rt.RayPPOTrainer):

    def _dp_size(self):
        actor = self.config.actor_rollout_ref.actor
        world = self.config.trainer.nnodes * self.config.trainer.n_gpus_per_node
        sp = actor.fsdp_config.get('ulysses_sequence_parallel_size', 1) or 1
        return world // sp

    def _score_groups(self, batch, step):
        s = settings.load()
        meta = batch.non_tensor_batch
        groups = defaultdict(list)
        for i, sid in enumerate(meta['sample_id']):
            groups[sid].append(i)
        n = self.config.actor_rollout_ref.rollout.n
        if any(len(v) != n for v in groups.values()):
            raise RuntimeError('Every input needs exactly G trajectories in the batch')
        client = settings.judge_client()

        def score(sid):
            indices = groups[sid]
            folders = [Path(meta['trajectory_path'][i]) for i in indices]
            episodes = [_read(f / 'episode.json') for f in folders]
            scores = [_read(f / 'score.json') for f in folders]
            item = _read(s.run / 'private' / f'{sid}.json')
            seed = digest_seed(s.seed, step, sid)
            return sid, scoring.score_group(client, item['image'], item['task'], episodes, scores,
                                            mode=s.reward_mode, seed=seed, lam=s.lam)

        with ThreadPoolExecutor(max_workers=s.judge_workers) as pool:
            results = dict(pool.map(score, list(groups)))
        return groups, results

    def _update_actor(self, batch):
        s = settings.load()
        step = self.global_steps
        b, meta = batch.batch, batch.non_tensor_batch
        started = time.monotonic()
        groups, results = self._score_groups(batch, step)
        scoring_seconds = time.monotonic() - started
        keep = write_advantages(b, groups, results)

        tasks = [str(t) for t in meta['task']]
        tokens = b['response_mask'].sum(-1).tolist()
        mini = self.config.actor_rollout_ref.actor.ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        weights = objective.balance(tasks, tokens, s.task_balance, dp_size=self._dp_size(),
                                    minibatch_trajectories=mini)
        scale = torch.as_tensor(weights, dtype=b['advantages'].dtype, device=b['advantages'].device).unsqueeze(-1)
        # Non-inplace scaling avoids double-scaling when veRL aliases `advantages` and `returns`.
        scaled = b['advantages'] * scale
        b['advantages'] = scaled
        b['returns'] = scaled.clone()
        if not keep.any():
            raise RuntimeError('No trainable image group in this batch; stopping before the optimizer step')
        meta['vas_group_kept'] = keep

        rows = []
        for sid, indices in groups.items():
            r = results[sid]
            for k, i in enumerate(indices):
                rows.append({'id': sid, 'task': tasks[i], 'trajectory': str(meta['trajectory_path'][i]),
                             'S': r['S'][k], 'P': r['P'][k], 'R': None if r['discarded'] else r['R'][k],
                             'A': None if r['discarded'] else r['A'][k], 'trained': bool(keep[i]),
                             'task_weight': weights[i], 'tokens': int(tokens[i])})
        pair = [r['pair'] for r in results.values() if r['pair']]
        _write(s.run / 'score-traces' / f'{step}.json', {
            'step': step, 'reward_mode': s.reward_mode, 'lambda': s.lam, 'task_balance': s.task_balance,
            'pairs': {sid: r['pair'] for sid, r in results.items() if r['pair']}, 'rows': rows})

        output = super()._update_actor(batch)
        metrics = {
            'vas/scoring_seconds': scoring_seconds,
            'vas/kept_groups': sum(not r['discarded'] for r in results.values()),
            'vas/dropped_groups': sum(r['discarded'] for r in results.values()),
            'vas/pair_planned': sum(p['planned'] for p in pair),
            'vas/pair_usable': sum(p['usable'] for p in pair),
            'vas/pair_decided': sum(p['decided'] for p in pair),
        }
        if metrics['vas/pair_planned']:
            metrics['vas/pair_usable_rate'] = metrics['vas/pair_usable'] / metrics['vas/pair_planned']
            metrics['vas/pair_decided_rate'] = metrics['vas/pair_decided'] / metrics['vas/pair_planned']
        for task in ('vai', 'vqa'):
            valid = [r for r in rows if r['task'] == task and r['trained']]
            metrics[f'vas/{task}/coverage'] = len(valid) / max(1, sum(r['task'] == task for r in rows))
            if valid:
                metrics[f'vas/{task}/S_mean'] = sum(r['S'] for r in valid) / len(valid)
                metrics[f'vas/{task}/tokens'] = sum(r['tokens'] for r in valid)
        output.meta_info.setdefault('metrics', {}).update(metrics)
        return output

    def _validate(self, merged=False):
        s = settings.load()
        step = self.global_steps
        if step not in s.dev_steps:
            return {}
        rows = []
        for raw in self.val_dataloader:
            data = DataProto.from_single_dict(raw)
            gen = self._get_gen_batch(data)
            gen.meta_info = dict(eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
                                 recompute_log_prob=False, do_sample=False, validate=True, global_steps=step)
            size_divisor = self.config.actor_rollout_ref.rollout.agent.num_workers
            gen_padded, pad_size = pad_dataproto_to_divisor(gen, size_divisor)
            output_padded = self.async_rollout_manager.generate_sequences(gen_padded)
            output = unpad_dataproto(output_padded, pad_size=pad_size)
            out = output.non_tensor_batch
            for sid, task, S, path in zip(out['sample_id'], out['task'], out['core_score'], out['trajectory_path']):
                rows.append({'id': str(sid), 'task': str(task), 'S': None if math.isnan(S) else float(S),
                             'trajectory': str(path)})
        metrics = {}
        for task in ('vai', 'vqa'):
            group = [r for r in rows if r['task'] == task]
            valid = [r['S'] for r in group if r['S'] is not None]
            if group:
                metrics[f'dev/{task}/coverage'] = len(valid) / len(group)
            if valid:
                metrics[f'dev/{task}/' + ('S_mean' if task == 'vai' else 'accuracy')] = sum(valid) / len(valid)
        _write(s.run / 'dev-results' / f'{step}.json', {'step': step, 'metrics': metrics, 'rows': rows,
                                                        'counts': dict(Counter(r['task'] for r in rows))})
        return metrics


class VASWorker(ActorRolloutRefWorker):
    def __init__(self, *args, **kwargs):
        patches.install_worker()
        super().__init__(*args, **kwargs)


@ray.remote
class VASTaskRunner(legacy.BaseTaskRunner):
    def add_actor_rollout_worker(self, config):
        from verl.single_controller.ray import RayWorkerGroup
        self.role_worker_mapping[rt.Role.ActorRolloutRef] = ray.remote(VASWorker)
        self.mapping[rt.Role.ActorRolloutRef] = 'global_pool'
        return VASWorker, RayWorkerGroup

    def run(self, config):
        patches.install_driver()
        legacy.RayPPOTrainer = VASTrainer
        return legacy.TaskRunner.__ray_metadata__.modified_class.run(self, config)
