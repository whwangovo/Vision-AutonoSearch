"""Judge calls for the reward: one JSON-mode completion per judgment, on any llm.base.ChatModel.

The paper runs every judge at temperature 0 with thinking disabled. A judge that cannot be reached, or
that does not finish its reply, raises JudgeUnavailable; the caller leaves that rollout unscored (or that
comparison unused) rather than scoring it 0.
"""
import json

from vision_autonosearch.llm.base import ModelUnavailable, image_part


class JudgeUnavailable(RuntimeError):
    """The judge could not be reached or did not finish; the rollout is left unscored."""


def user_message(image, packet):
    """The image followed by the JSON packet; the packet is data, never instructions."""
    return {'role': 'user', 'content': [image_part(image),
                                        {'type': 'text', 'text': json.dumps(packet, ensure_ascii=False)}]}


def parse_object(content):
    """The reply as a JSON object, or None."""
    try:
        value = json.loads(content)
    except (TypeError, ValueError):
        text = (content or '').strip()
        if not text.startswith('```'):
            return None
        try:
            value = json.loads(text.strip('`').removeprefix('json').strip())
        except ValueError:
            return None
    return value if isinstance(value, dict) else None


class JudgeClient:
    def __init__(self, model):
        self.model = model

    def complete(self, messages):
        try:
            result = self.model.chat(messages, json_mode=True)
        except ModelUnavailable as exc:
            raise JudgeUnavailable(str(exc)) from exc
        if result.finish_reason != 'stop':
            raise JudgeUnavailable(f'judge reply incomplete: finish_reason={result.finish_reason}')
        return result.message.get('content') or ''

    def ask_json(self, messages):
        """One judgment as a JSON object. A reply that is not a JSON object is requested once more; a
        malformed reply is an output-format failure, never a judgment. Returns (content, verdict-or-None,
        transcript) where transcript lists the turns actually sent."""
        first = self.complete(messages)
        verdict = parse_object(first)
        if verdict is not None:
            return first, verdict, messages
        again = messages + [{'role': 'assistant', 'content': first},
                            {'role': 'user', 'content': 'Your reply is not a single valid JSON object. '
                                                        'Return the complete JSON object only.'}]
        second = self.complete(again)
        return second, parse_object(second), again
