"""Goal-conditioned reading for `visit`: an LLM summarizes a document for the policy's goal.

The model never copies quotations. The document is cut into numbered segments, the model selects segment
IDs, and the program inserts the exact text, so every excerpt the policy receives is verbatim. Long
documents are read in chunks and the chunk results are reduced in groups of four. Only the document text
reaches the reader, never the policy's image or private references.
"""
from importlib import resources
import json

from vision_autonosearch.llm.base import ModelUnavailable

from .base import EnvironmentFailure
from .search import GoalReader

PROMPT = resources.files(__package__).joinpath('prompts', 'goal_reader.txt').read_text(encoding='utf-8')
SEGMENT_CHARS = 600
CHUNK_CHARS = 48000
MAX_CHUNKS = 32
MAX_SUMMARY, MAX_LIMITATIONS, MAX_EVIDENCE = 1800, 600, 6
REMINDER = ('\nReturn all THREE keys, e.g. {"summary":"Concise findings", "evidence":[0], "limitations":"Uncertainty"}. '
            'Select at most SIX evidence IDs, even if more segments are relevant. '
            'Before returning, check evidence has 0 to 6 integers, summary <=1800 characters, and limitations <=600 '
            'characters. Use only valid evidence IDs. If no relevant evidence exists, use evidence: []. Do not omit keys.')


class LLMGoalReader(GoalReader):
    def __init__(self, model, *, max_tokens=4096):
        """`model` is an llm.base.ChatModel; the paper runs it with thinking disabled and temperature 0."""
        self.model, self.max_tokens = model, max_tokens

    def _one(self, text, goal, pool=None):
        segments = pool if pool is not None else [text[i:i + SEGMENT_CHARS] for i in range(0, len(text), SEGMENT_CHARS)]
        data = {'goal': goal, 'evidence_segments': [{'id': i, 'text': s} for i, s in enumerate(segments)]}
        if pool is not None:
            data['document'] = text
        messages = [{'role': 'system', 'content': PROMPT},
                    {'role': 'user', 'content': json.dumps(data, ensure_ascii=False) + REMINDER}]
        try:
            reply = self.model.chat(messages, json_mode=True, temperature=0.0, max_tokens=self.max_tokens)
        except ModelUnavailable as exc:
            raise EnvironmentFailure(f'reader unavailable: {exc}') from exc
        if reply.finish_reason != 'stop':
            raise EnvironmentFailure('reader output incomplete')
        try:
            result = json.loads(reply.message.get('content') or '')
        except ValueError as exc:
            raise EnvironmentFailure('reader output is not JSON') from exc
        ids = result.get('evidence') if isinstance(result, dict) else None
        if (set(result) != {'summary', 'evidence', 'limitations'}
                or not isinstance(result['summary'], str) or not result['summary'].strip()
                or len(result['summary']) > MAX_SUMMARY
                or not isinstance(result['limitations'], str) or len(result['limitations']) > MAX_LIMITATIONS
                or not isinstance(ids, list) or len(ids) > MAX_EVIDENCE
                or any(type(i) is not int or not 0 <= i < len(segments) for i in ids)):
            raise EnvironmentFailure('reader output violates its schema')
        result['evidence'] = [segments[i] for i in dict.fromkeys(ids)]
        return result

    def read(self, text, goal):
        if len(text) > CHUNK_CHARS * MAX_CHUNKS:
            raise EnvironmentFailure('document exceeds the reading budget')
        chunks = [text[i:i + CHUNK_CHARS] for i in range(0, len(text), CHUNK_CHARS)]
        layer = [self._one(chunk, goal) for chunk in chunks]
        while len(layer) > 1:
            reduced = []
            for i in range(0, len(layer), 4):
                group = layer[i:i + 4]
                if len(group) == 1:
                    reduced.extend(group)
                    continue
                material = '\n\n'.join('Summary:\n' + r['summary'] + '\nEvidence:\n' + '\n\n'.join(r['evidence'])
                                       + '\nLimitations:\n' + r['limitations'] for r in group)
                pool = list(dict.fromkeys(q for r in group for q in r['evidence']))
                reduced.append(self._one(material, goal, pool))
            layer = reduced
        return dict(layer[0], generated_summary=True,
                    coverage={'extracted_chars': len(text), 'processed_chars': len(text), 'chunks': len(chunks),
                              'all_extracted_text_processed': True})
