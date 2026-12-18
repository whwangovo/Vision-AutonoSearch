"""Rewards for one rollout (S) and one image group (P, R, A).

VAI:
  S_i = -1 if a must item fails (no judge call, no comparison); otherwise
  S_i = clip((met - violated) / K, -1, 1) from the rubric judge, which sees the image, the rubric, the private
  reference and the answer, and marks every positive item met/unmet and every penalty violated/clear.
  P_i: candidates passing the must items form one random cycle (two members -> one comparison, one -> none).
  The comparison judge sees the image and both answers, each with the observations its own [R#] citations
  point to, never the rubric or the reference, and names the better answer or a tie. Both orders are judged; Z_ij = +1 / -1 when both name
  the same candidate, else 0. P_i = (sum of Z_ij) / d_i, d_i = i's scheduled comparisons.
  R_i = S_i + lambda * P_i, lambda = 0.1;  A_i = R_i - mean R (group-centered, no std division).
  P sums to zero over the cycle, so A_i = (S_i - mean S) + lambda * P_i and lambda is the weight of P in
  the expected gradient, independent of how S spreads over the group.
VQA: S_i in {0, 1} from the answer-correctness judge; R_i = S_i.

A rollout whose S cannot be established (environment failure, judge unavailable, judge output incomplete)
has S = None; the whole image group is then dropped from the update rather than zero-filled.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import random
from importlib import resources

from vision_autonosearch.harness.types import FINAL_TERMINATIONS

from . import evidence as e
from .judge import JudgeUnavailable, user_message

LAMBDA = 0.1
MODES = ('grpo', 'eccr')


def prompt(name):
    return resources.files(__package__).joinpath('prompts', name).read_text(encoding='utf-8')


def digest_seed(*parts):
    """A reproducible 64-bit seed for one group's ring, e.g. digest_seed(run_seed, step, sample_id)."""
    return int(hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16], 16)


def side(episode):
    """One rollout for the comparison: its answer and its observations (pair_packet keeps the cited ones)."""
    return {'answer': e.answer_text(episode.get('final_report')), 'observations': e.observations(episode)}

# ---------------------------------------------------------------- S for VAI

def score_vai(client, image, episode, item):
    """S for one VAI rollout; item is its VAI record (records.py). Returns a record with S (float or None) and the judge's verdict.
    `citations` (the [R#] handles the answer cites) and `quoted_unverified` (evidence.fabricated_quotes) are
    monitors; neither changes S."""
    answer = e.answer_text(episode.get('final_report'))
    must = e.must_failures(episode.get('termination'), answer)
    if must:
        return {'S': -1.0, 'eligible': False, 'must_failures': must}
    packet = e.rubric_packet(answer, item)
    messages = [{'role': 'system', 'content': prompt('rubric_judge.txt')}, user_message(image, packet)]
    try:
        _, verdict, _ = client.ask_json(messages)
    except JudgeUnavailable as exc:
        return {'S': None, 'eligible': True, 'status': 'judge_unavailable', 'error': str(exc)}
    met, violated = e.rubric_check(verdict or {}, packet)
    record = {'verdict': verdict, 'citations': e.cited_refs(answer),
              'quoted_unverified': e.fabricated_quotes(answer, e.observations(episode))}
    if met is None:  # the judge did not return a verdict on every item, even after the JSON re-ask
        return dict(record, S=None, eligible=True, status='judge_output_incomplete')
    return dict(record, S=e.signed_core_score(met, violated, len(item['requirements'])), eligible=True,
                met=met, violated=violated, status='valid')

# ---------------------------------------------------------------- S for VQA

def score_vqa(client, image, episode, question, answer):
    """S in {0, 1} for one VQA rollout; None when the judge returns unknown or an invalid verdict."""
    final = e.answer_text(episode.get('final_report'))
    if episode.get('termination') not in FINAL_TERMINATIONS or not final.strip():
        return {'S': 0.0, 'status': 'no_final_answer'}
    packet = {'task': 'vqa', 'question': question, 'reference_answer': answer, 'answer': final}
    messages = [{'role': 'system', 'content': prompt('vqa_judge.txt')}, user_message(image, packet)]
    try:
        _, verdict, _ = client.ask_json(messages)
    except JudgeUnavailable as exc:
        return {'S': None, 'status': 'judge_unavailable', 'error': str(exc)}
    verdict = verdict or {}
    label, span = verdict.get('verdict'), verdict.get('answer_span')
    # The span is matched like every other quotation (evidence.norm), so Markdown emphasis, spacing and
    # punctuation in the answer do not invalidate a verdict.
    valid = (label in ('correct', 'incorrect', 'unknown') and isinstance(span, str) and e.norm(span) in e.norm(final)
             and isinstance(verdict.get('reason'), str) and verdict['reason'].strip()
             and not (label == 'correct' and not e.norm(span)))
    if not valid:
        return {'S': None, 'status': 'judge_output_invalid', 'verdict': verdict}
    return {'S': {'correct': 1.0, 'incorrect': 0.0, 'unknown': None}[label], 'status': label, 'verdict': verdict}

# ---------------------------------------------------------------- P for VAI

def judge_edge(client, image, sides, edge):
    """Judge edge (i, j) in both orders; returns the record with i's result (+1, -1, 0) or None when an
    order is unavailable or malformed."""
    system = prompt('pair_judge.txt')
    i, j = edge
    out = {}
    for order, (a, b) in (('ab', (i, j)), ('ba', (j, i))):
        packet = e.pair_packet(sides[a], sides[b])
        try:
            _, verdict, _ = client.ask_json([{'role': 'system', 'content': system}, user_message(image, packet)])
        except JudgeUnavailable as exc:  # an unavailable comparison is masked, never retried into a label
            out[order] = {'verdict': None, 'winner': None, 'error': str(exc)}
            continue
        out[order] = {'verdict': verdict, 'winner': e.pair_winner(verdict)}
    out['result'] = e.pair_result(out['ab']['winner'], out['ba']['winner'])
    return out


def comparisons(client, image, episodes, eligible, rng, workers=8):
    """P for a group. eligible lists the indices that passed the must items; they are shuffled into one
    random cycle."""
    G = len(episodes)
    order = list(eligible)
    rng.shuffle(order)
    edges = e.pair_ring(order)
    sides = [side(ep) for ep in episodes]
    with ThreadPoolExecutor(max(1, min(workers, len(edges) or 1))) as pool:
        details = list(pool.map(lambda edge: judge_edge(client, image, sides, edge), edges))
    results = [x['result'] for x in details]
    return {'P': e.scheduled_scores(edges, results, G), 'edges': [list(x) for x in edges], 'results': results,
            'planned': len(edges), 'usable': sum(r is not None for r in results),
            'decided': sum(bool(r) for r in results), 'details': details}

# ---------------------------------------------------------------- group aggregation

def group_advantages(S, P=None, lam=LAMBDA):
    """R = S + lam * P and the group-centered advantage A = R - mean R.
    Any unscored rollout drops the whole group (returns discarded=True)."""
    if any(s is None for s in S):
        return {'discarded': True, 'R': None, 'A': None}
    for s in S:
        if not (isinstance(s, (int, float)) and math.isfinite(s) and -1 <= s <= 1):
            raise ValueError(f'Invalid rubric score {s!r}')
    G = len(S)
    if G < 2:
        raise ValueError('A GRPO group needs at least two rollouts')
    P = list(P) if P is not None else [0.0] * G
    R = [s + lam * p for s, p in zip(S, P)]
    mean = sum(R) / G
    return {'discarded': False, 'R': R, 'A': [r - mean for r in R]}


def score_group(client, image, task, episodes, scores, mode='eccr', seed=0, lam=LAMBDA):
    """Group reward for one image. scores holds each rollout's S record (from score_vai / score_vqa or an
    environment-failure record with S=None)."""
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}')
    S = [x['S'] for x in scores]
    result = {'task': task, 'mode': mode, 'S': S, 'P': [0.0] * len(S), 'pair': None}
    if any(s is None for s in S):  # skip comparisons for a group that cannot be trained
        return dict(result, **group_advantages(S))
    if task == 'vai' and mode == 'eccr':
        eligible = [k for k, x in enumerate(scores) if x.get('eligible', True)]
        pair = comparisons(client, image, episodes, eligible, random.Random(seed))
        result.update(P=pair['P'], pair=pair)
    return dict(result, **group_advantages(S, result['P'], lam))
