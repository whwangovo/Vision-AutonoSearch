"""Code checks for the ECCR reward. Standard library only (plus the episode schema in harness.types).

The rollout delivers a final answer and its own tool observations (O0, O1, ...). This module checks the
rollout directly (must items: a final answer with no protocol text), builds what each judge sees, and checks
the form of every judge verdict before it becomes a score:
- S (rubric score): the judge sees the image, the rubric, the private reference and the answer, and marks
  each item; code checks that every item has exactly one valid verdict and a reason.
- P (comparison): the judge sees the image and two answers, each with the observations its own [R#]
  citations point to, never the rubric or the reference, and names the better one or a tie; code keeps a win
  only when both orders agree.
"""
import json
import re
import unicodedata

from vision_autonosearch.harness.types import FINAL_TERMINATIONS

MIN_SNIPPET = 15         # alphanumeric characters a quotation fragment must keep to be checked on its own
MIN_QUOTE = 20           # alphanumeric characters an attributed quotation must keep to be checked

# ---------------------------------------------------------------- normalization and observation text

def norm(text):
    """Lowercase alphanumerics only, so spacing, punctuation, quote styles and JSON escapes do not matter."""
    text = unicodedata.normalize('NFKC', text or '').lower()
    return ''.join(ch for ch in text if ch.isalnum())


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def obs_text(text):
    """Readable text of one observation; visit observations are JSON with escaped quotes and newlines."""
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return text or ''
    return ' '.join(_strings(parsed)) if isinstance(parsed, (dict, list)) else str(parsed)


def obs_index(observations):
    """{observation id: normalized text} for one side's observations."""
    return {o['id']: norm(obs_text(o.get('text', ''))) for o in observations}


def observations(episode, prefix=''):
    """Observation list of one rollout, in tool-call order."""
    return [{'id': f'{prefix}O{i}', 'tool': r.get('tool'), 'text': r['observation'],
             'arguments': r.get('arguments', {}), 'source_refs': r.get('source_refs', [])}
            for i, r in enumerate(episode.get('records', [])) if 'observation' in r]


# ---------------------------------------------------------------- monitoring only: quoted, attributed text
# Not part of the reward. Deciding whether a pair of quotation marks credits a retrieved source takes
# heuristics, and on real rollouts they mostly fire on text copied from the image, on the rollout's own
# search terms and on loose paraphrase inside quotation marks. score_vai records the hits so a run can watch
# the rate; invented sources are judged by the comparisons, which see each side's observations.

QUOTE = re.compile(r'"([^"\n]*)"|“([^”\n]*)”')  # pair every quote in order; filter by length later
# A quotation is checked only when nearby text credits it to a retrieved source, and not when nearby text
# describes writing in the image.
SOURCE = re.compile(r'\[R\d+\]|\baccording to\b|\b(?:source|sources|article|report|website|webpage|page|'
                    r'biography|wikipedia|interview|statement)\b', re.I)
IMAGE_TEXT = re.compile(r'\b(?:reads?|reading|caption(?:ed|s)?|label(?:led|s)?|sign|signs|placard|banner|subtitle|'
                        r'subtitles|written|printed|inscription|panel|text on|tagline|headline|slogan)\b', re.I)
WINDOW = 120
REF = re.compile(r'\bR\d+\b')
TOOL_TEXT = re.compile(r'^\s*\[(?:text_search|visual_search|visit)\b|<tool_call>|</tool_call>|<function=|'
                       r'<tool_response>|<think>|</think>|<response>|</response>', re.M)


def attributed_quotes(answer):
    """Quotations the answer credits to a retrieved source: a citation marker or source wording earlier in
    the same sentence (or a marker right after the quote), and no image-text wording in that sentence.
    Short spans are skipped because they are usually text read off the image. Monitoring only."""
    found, image_text = [], set()
    for m in QUOTE.finditer(answer):
        span = m.group(1) or m.group(2)
        if len(norm(span)) < MIN_QUOTE:
            continue
        before = re.split(r'[.!?。！？\n]\s', answer[max(0, m.start() - WINDOW):m.start()])[-1]  # same sentence only
        after = answer[m.end():m.end() + 40]
        if IMAGE_TEXT.search(before):
            image_text.add(norm(span))  # described as writing in the image anywhere -> never a source quote
        elif SOURCE.search(before) or re.match(r'\s*\[R\d+\]', after):
            found.append(span)
    return [q for q in found if norm(q) not in image_text]


def _has_cjk(text):
    return any('一' <= ch <= '鿿' for ch in text)


def fabricated_quotes(answer, observations):
    """Attributed quotations that occur in none of this rollout's own observations.
    Each fragment around an ellipsis must occur on its own. A quotation in a script absent from all
    observations (e.g. a Chinese rendering of an English source) is a translation and is not checked.
    Monitoring only: the reward never reads this."""
    texts = list(obs_index(observations).values())
    raw = ' '.join(obs_text(o.get('text', '')) for o in observations)
    bad = []
    for quote in attributed_quotes(answer):
        if _has_cjk(quote) and not _has_cjk(raw):
            continue
        fragments = [norm(f) for f in re.split(r'\.\.\.|…', quote)]
        fragments = [f for f in fragments if len(f) >= MIN_SNIPPET] or [norm(quote)]
        if not all(any(f in t for t in texts) for f in fragments):
            bad.append(quote)
    return bad


def answer_text(raw):
    """The answer as the agent loop exposes it: one wrapping <response> block is removed; anything else is
    kept as written, so stray protocol tags fail the format check below."""
    content = (raw or '').strip()
    if content.startswith('<response>') and content.endswith('</response>') and content.count('<response>') == 1:
        return content[len('<response>'):-len('</response>')].strip()
    return content


def ref_map(observations):
    """{R handle: [observation IDs that returned it]}; the policy cites R handles, judges cite O IDs."""
    out = {}
    for o in observations:
        refs = o.get('source_refs') or REF.findall(o.get('text', ''))
        for r in dict.fromkeys(refs):
            out.setdefault(r, []).append(o['id'])
    return out


def cited_refs(answer):
    """R handles inside square-bracket citations, e.g. [R1] or [R2, R5]."""
    return sorted({r for group in re.findall(r'\[([^\]\n]{1,60})\]', answer) for r in REF.findall(group)},
                  key=lambda r: int(r[1:]))


def must_failures(termination, answer):
    """Must items, checked on the rollout before any judge call: a usable final answer. Empty list = all
    passed. Passing earns nothing; a failure sets S = -1 and keeps the rollout out of comparisons.
    Nothing here inspects the sources; a rollout is never sent to -1 over a citation."""
    if termination not in FINAL_TERMINATIONS or not answer.strip():
        return ['no_final_answer']
    return ['format: tool-call text or protocol tags in the answer'] if TOOL_TEXT.search(answer) else []

# ---------------------------------------------------------------- S: rubric judge

def rubric_packet(answer, item):
    """S judge input from a VAI record: positive items, penalty items, the private reference explanation and
    the answer. The rollout's observations are not included: S asks whether the answer gets the image right."""
    return {'task': 'vai', 'requirements': item['requirements'], 'penalties': item['penalties'],
            'private_reference': item['reference'], 'answer': answer}


def _verdicts(value, ids, labels):
    """{id: verdict} when value maps exactly these ids to {'reason': non-empty text, 'verdict': a label}."""
    if not ids and value in (None, {}):
        return {}
    if not isinstance(value, dict) or sorted(value) != sorted(ids):
        return None
    out = {}
    for k, v in value.items():
        if not (isinstance(v, dict) and v.get('verdict') in labels
                and isinstance(v.get('reason'), str) and v['reason'].strip()):
            return None
        out[k] = v['verdict']
    return out


def rubric_check(verdict, packet):
    """Form check of the S judge: (met, violated), or (None, None) unless every rubric item and penalty has
    exactly one valid verdict with a reason."""
    items = _verdicts(verdict.get('items'), [r['id'] for r in packet['requirements']], ('met', 'unmet'))
    pens = _verdicts(verdict.get('penalties'), [p['id'] for p in packet['penalties']], ('violated', 'clear'))
    if items is None or pens is None:
        return None, None
    return sum(v == 'met' for v in items.values()), sum(v == 'violated' for v in pens.values())


def signed_core_score(met, violated, positives):
    """S = clip((met - violated) / K, -1, 1)."""
    return max(-1.0, min(1.0, (met - violated) / positives))

# ---------------------------------------------------------------- P: comparisons on a random cycle
# The rubric covers a closed set of points; the comparison judges everything else. Its judge sees no rubric
# and no reference, only the two answers and the observations each side retrieved, so a point counts only
# when it is visible, common knowledge, or stated in that side's own cited observations, and invented or
# misread content loses. The judge shows a strong preference for whichever answer comes first, so every
# comparison runs in both orders and a win counts only when the two orders agree.

def cited_observations(answer, observations):
    """The observations the answer's [R#] citations point to, and the ref_map of those citations.
    Observation IDs are kept, so A:O# still matches the side's tool-call order."""
    refs = ref_map(observations)
    cited = {r: refs[r] for r in cited_refs(answer) if r in refs}
    keep = {o for ids in cited.values() for o in ids}
    return [o for o in observations if o['id'] in keep], cited


def pair_packet(a, b):
    """Comparison input. a and b are {'answer', 'observations'}; each side shows its answer and the
    observations it cites, under its own prefixed IDs."""
    def side(x, key):
        prefix = key + ':'
        kept, cited = cited_observations(x['answer'], x['observations'])
        return {'answer': x['answer'], 'observations': [dict(o, id=prefix + o['id']) for o in kept],
                'ref_map': {r: [prefix + o for o in v] for r, v in cited.items()}}
    return {'task': 'vai', 'A': side(a, 'A'), 'B': side(b, 'B')}


def pair_winner(verdict):
    """'A', 'B' or 'tie' from one judged order, or None when the output is malformed."""
    if not isinstance(verdict, dict) or not isinstance(verdict.get('reason'), str):
        return None
    winner = verdict.get('winner')
    return winner if winner in ('A', 'B', 'tie') else None


def pair_result(forward, reverse):
    """Result of edge (i, j) for i from the two orders: forward judged with (A, B) = (i, j), reverse with
    (A, B) = (j, i). +1 or -1 when both orders name the same candidate, 0 otherwise (a tie in either order or
    disagreeing orders), None (masked) when either order is missing or malformed."""
    if forward is None or reverse is None:
        return None
    i_wins = forward == 'A' and reverse == 'B'
    j_wins = forward == 'B' and reverse == 'A'
    return int(i_wins) - int(j_wins)


def pair_ring(members):
    """Edges of a comparison cycle over candidates already in random order:
    >= 3 -> a cycle (each candidate meets two opponents), 2 -> one comparison, < 2 -> none."""
    n = len(members)
    if n < 2:
        return []
    if n == 2:
        return [tuple(members)]
    return [(members[i], members[(i + 1) % n]) for i in range(n)]


def scheduled_scores(edges, results, G):
    """P_i = sum of i's edge results divided by its scheduled number of comparisons (2 in a cycle, 1 when only
    two candidates are compared); unscheduled candidates get 0. Masked edges count 0. All candidates on the
    cycle have the same number of comparisons, so the scores sum to zero. results[k] is for edges[k][0]."""
    deg = [0] * G
    for i, j in edges:
        deg[i] += 1
        deg[j] += 1
    P = [0.0] * G
    for (i, j), z in zip(edges, results):
        z = z or 0
        P[i] += z / deg[i]
        P[j] -= z / deg[j]
    return P
