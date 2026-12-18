"""Training data: validate private records and write the actor-visible rollout stream.

A private record (docs/data_format.md, vision_autonosearch.records) holds everything the reward needs.
`prepare` writes, under the run directory:
    private/<id>.json   one private record per image (read only by the reward code)
    train.jsonl         the planned rollout stream, already expanded over epochs (veRL reads it in order)
    dev.jsonl           the development set, when one is given
    plan.json           batch layout, dev and save steps, exposure counts
The actor-visible rows contain the system prompt, the image and the instruction or question only.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

from vision_autonosearch.harness import contract
from vision_autonosearch.records import read_jsonl, validate_item, write_jsonl


def plan_stream(pools, *, seed=42, epochs=2, per_task=32):
    """Rollout batches of per_task VAI + per_task VQA inputs, shuffled within the batch.

    Each task pool is reshuffled per pass (seeded by task) and passes are concatenated, so the inputs of a
    batch are distinct; the stream is cut at a whole batch after `epochs` passes over the larger task, and
    the few inputs of the last partial pass are counted as extra exposures."""
    if set(pools) != {'vai', 'vqa'}:
        raise ValueError('Expected vai and vqa pools')
    if any(len(p) != len(set(p)) or len(p) < per_task for p in pools.values()):
        raise ValueError(f'Each pool needs at least {per_task} unique ids')
    if not set(pools['vai']).isdisjoint(pools['vqa']):
        raise ValueError('An id may belong to one task only')
    total = len(pools['vai']) + len(pools['vqa'])
    steps = math.ceil(total * epochs / (2 * per_task))
    streams = {}
    for task, pool in sorted(pools.items()):
        rng = random.Random(f'{seed}:{task}')
        stream = []
        while len(stream) < steps * per_task:
            order = sorted(pool)
            rng.shuffle(order)
            tail = set(stream[-(len(stream) % per_task):]) if len(stream) % per_task else set()
            need = per_task - len(tail)
            # No repeated input inside one batch at a pass boundary: rotate the new pass until its head
            # avoids the open batch; if no rotation works (small pools), move the first fitting ids forward.
            for _ in range(len(order)):
                if tail.isdisjoint(order[:need]):
                    break
                order = order[1:] + order[:1]
            else:
                head = [x for x in order if x not in tail][:need]
                order = head + [x for x in order if x not in set(head)]
            stream.extend(order)
        streams[task] = stream[:steps * per_task]
    ids, rng = [], random.Random(seed)
    for start in range(0, steps * per_task, per_task):
        batch = streams['vai'][start:start + per_task] + streams['vqa'][start:start + per_task]
        rng.shuffle(batch)
        assert len(set(batch)) == 2 * per_task
        ids.extend(batch)
    return {'train_ids': ids, 'rollout_steps': steps, 'batch_inputs': 2 * per_task,
            'requested_epochs': epochs, 'actual_epochs': len(ids) / total,
            'exposures': dict(sorted(Counter(Counter(ids).values()).items()))}


def actor_row(item, phase, index, private_path):
    question = item.get('question') if item['task'] == 'vqa' else None
    return {'id': item['id'], 'task': item['task'], 'image': item['image'], 'phase': phase, 'index': index,
            'messages': contract.initial_messages(item['task'], item['image'], question),
            'private_path': str(private_path)}


def prepare(train_file, dev_file, run_dir, *, image_root=None, seed=42, epochs=2, per_task=32, dev_every=None,
            save_every=None):
    """Write the rollout stream. Without a dev file there are no dev steps and checkpoints fall every
    ``save_every`` steps (default: quarters of the run) plus the last step."""
    run = Path(run_dir)
    if (run / 'plan.json').exists():
        raise FileExistsError(f'{run}/plan.json exists; use a new run directory')
    train = [validate_item(x, image_root) for x in read_jsonl(train_file)]
    dev = [validate_item(x, image_root) for x in read_jsonl(dev_file)] if dev_file else []
    items = {x['id']: x for x in train + dev}
    if len(items) != len(train) + len(dev):
        raise ValueError('Duplicate ids, or an id shared by train and dev')
    private = run / 'private'
    private.mkdir(parents=True, exist_ok=True)
    for item in items.values():
        (private / f'{item["id"]}.json').write_text(json.dumps(item, ensure_ascii=False), encoding='utf-8')
    plan = plan_stream({t: [x['id'] for x in train if x['task'] == t] for t in ('vai', 'vqa')},
                       seed=seed, epochs=epochs, per_task=per_task)
    write_jsonl(run / 'train.jsonl', [actor_row(items[i], 'train', k, private / f'{i}.json')
                                      for k, i in enumerate(plan['train_ids'])])
    steps = plan['rollout_steps']
    if dev:
        write_jsonl(run / 'dev.jsonl', [actor_row(x, 'dev', k, private / f'{x["id"]}.json')
                                        for k, x in enumerate(dev)])
        every = dev_every or math.ceil(steps / 4)
        dev_steps = [s for s in range(every, steps, every)]
        save_steps = dev_steps + [steps]
    else:
        every = save_every or math.ceil(steps / 4)
        dev_steps, save_steps = [], [s for s in range(every, steps, every)] + [steps]
    plan.update(dev_ids=[x['id'] for x in dev], dev_steps=dev_steps, save_steps=save_steps, seed=seed,
                train_file_sha256=hashlib.sha256((run / 'train.jsonl').read_bytes()).hexdigest())
    (run / 'plan.json').write_text(json.dumps(plan, indent=1), encoding='utf-8')
    return plan


def main():
    parser = argparse.ArgumentParser(description='Validate private records and write the rollout stream.')
    parser.add_argument('--train', required=True)
    parser.add_argument('--dev', help='optional development records, scored at the dev steps')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--image-root')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=float, default=2, help='passes over the training pools; may be fractional')
    parser.add_argument('--per-task', type=int, default=32, help='inputs per task in one rollout batch')
    parser.add_argument('--dev-every', type=int)
    parser.add_argument('--save-every', type=int, help='checkpoint interval when there is no dev file')
    args = parser.parse_args()
    plan = prepare(args.train, args.dev, args.run_dir, image_root=args.image_root, seed=args.seed,
                   epochs=args.epochs, per_task=args.per_task, dev_every=args.dev_every,
                   save_every=args.save_every)
    print(json.dumps({k: plan[k] for k in ('rollout_steps', 'batch_inputs', 'actual_epochs', 'exposures',
                                           'dev_steps', 'save_steps')}))


if __name__ == '__main__':
    main()
