"""Run the harness on a set of private records and score each answer with its rubric score S.

    python -m vision_autonosearch.eval.run --config configs/eval_example.json --data dev.jsonl --out runs/dev

The config holds build() specs (vision_autonosearch.build) for the policy model, the tool environment and
the judge, plus the sampling settings and the budget. Each record gets out/episodes/<id>.json; finished
records are skipped on a rerun. out/summary.json reports, per task, the mean S (VAI, x100) or accuracy
(VQA) over scored episodes, with coverage, forced-final rate and terminations reported separately.
Environment and policy-endpoint failures stay unscored and outside the mean; they are never counted as a
model zero.
"""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path

from vision_autonosearch.build import DEFAULT_MODEL, build
from vision_autonosearch.env.base import EnvironmentFailure
from vision_autonosearch.harness import contract
from vision_autonosearch.harness.budget import Budget
from vision_autonosearch.harness.episode import run_episode
from vision_autonosearch.harness.types import ENVIRONMENT_FAILURE
from vision_autonosearch.records import read_jsonl, validate_item
from vision_autonosearch.reward import scoring
from vision_autonosearch.reward.judge import JudgeClient

from .chat_policy import ChatPolicy, PolicyUnavailable

POLICY_FAILURE = 'policy_failure'


async def run_item(item, policy, environment, judge, budget, folder):
    tools = contract.tools()
    messages = contract.initial_messages(item['task'], item['image'], item.get('question'))
    session = policy.open(messages, tools)
    tools_session = None
    try:
        tools_session = await asyncio.to_thread(environment.open, item['image'], str(folder / 'tool_work'))
        episode = await run_episode(session, tools_session, budget, messages, task=item['task'], tools=tools)
    except EnvironmentFailure as exc:
        episode = {'task': item['task'], 'termination': ENVIRONMENT_FAILURE, 'error': str(exc)[:500]}
    except PolicyUnavailable as exc:
        episode = {'task': item['task'], 'termination': POLICY_FAILURE, 'error': str(exc)[:500]}
    finally:
        session.close()
        if tools_session is not None:
            await asyncio.to_thread(tools_session.close)
    if episode['termination'] in (ENVIRONMENT_FAILURE, POLICY_FAILURE):
        score = {'S': None, 'status': episode['termination']}
    elif item['task'] == 'vai':
        score = await asyncio.to_thread(scoring.score_vai, judge, item['image'], episode, item)
    else:
        score = await asyncio.to_thread(scoring.score_vqa, judge, item['image'], episode, item['question'],
                                        item['answer'])
    return {'id': item['id'], 'episode': episode, 'score': score}


def summarize(results):
    summary = {}
    for task in contract.TASKS:
        rows = [r for r in results if r['episode']['task'] == task]
        if not rows:
            continue
        scored = [r['score']['S'] for r in rows if r['score']['S'] is not None]
        terminations = Counter(r['episode']['termination'] for r in rows)
        entry = {'items': len(rows), 'scored': len(scored), 'coverage': len(scored) / len(rows),
                 'forced_final_rate': terminations['forced_final'] / len(rows),
                 'terminations': dict(terminations)}
        if scored:
            entry['score' if task == 'vai' else 'accuracy'] = 100 * sum(scored) / len(scored)
        summary[task] = entry
    return summary


def _run_fingerprint(config, records):
    payload = {'config': config, 'items': [(r['id'], r['task'], r.get('image')) for r in records]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


async def run(config, records, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = _run_fingerprint(config, records)
    meta_path = out / 'run_meta.json'
    episodes_dir = out / 'episodes'
    if meta_path.exists():
        prev = json.loads(meta_path.read_text(encoding='utf-8')).get('fingerprint')
        if prev != fingerprint:
            raise RuntimeError(
                f'{out} already contains results from a different config or dataset; use a new --out directory'
            )
    elif episodes_dir.exists() and any(episodes_dir.glob('*.json')):
        raise RuntimeError(f'{out} already contains episodes without run_meta.json; use a new --out directory')
    else:
        meta_path.write_text(json.dumps({'fingerprint': fingerprint}, indent=1), encoding='utf-8')

    model = build(config['policy']['model'], DEFAULT_MODEL)
    policy = ChatPolicy(model, **config['policy'].get('sampling', {}))
    environment = build(config['environment'])
    judge_spec = dict(config['judge'])
    if 'target' not in judge_spec:
        judge_spec['cache_dir'] = out / 'judge-cache'
    judge = JudgeClient(build(judge_spec, DEFAULT_MODEL))
    budget = Budget.from_dict(config.get('budget'))
    gate = asyncio.Semaphore(int(config.get('concurrency', 16)))

    async def one(item):
        path = out / 'episodes' / f'{item["id"]}.json'
        if path.exists():
            return json.loads(path.read_text(encoding='utf-8'))
        async with gate:
            result = await run_item(item, policy, environment, judge, budget, out / 'work' / item['id'])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
        return result

    results = await asyncio.gather(*(one(item) for item in records))
    summary = summarize(results)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--data', required=True, help='JSONL private records (docs/data_format.md)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--image-root')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    records = [validate_item(x, args.image_root) for x in read_jsonl(args.data)][:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(asyncio.run(run(config, records, out)), indent=1))


if __name__ == '__main__':
    main()
