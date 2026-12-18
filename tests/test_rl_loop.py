"""The token-level backend inside the harness, with veRL, the engine and the tokenizer replaced by stubs."""
import asyncio
from dataclasses import dataclass
import sys
import types
import unittest

# Stub the one veRL module the agent loop imports, so the test runs without veRL.
_stub = types.ModuleType('verl.experimental.agent_loop.agent_loop')


class _Base:
    pass


@dataclass
class _Output:
    prompt_ids: list
    response_ids: list
    response_mask: list
    response_logprobs: list
    multi_modal_data: dict
    reward_score: float
    num_turns: int
    metrics: dict
    mm_processor_kwargs: dict
    extra_fields: dict


_stub.AgentLoopBase, _stub.AgentLoopOutput = _Base, _Output
for name in ('verl', 'verl.experimental', 'verl.experimental.agent_loop'):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules['verl.experimental.agent_loop.agent_loop'] = _stub

from vision_autonosearch.harness.budget import Budget  # noqa: E402
from vision_autonosearch.harness.episode import run_episode  # noqa: E402
from vision_autonosearch.rl.agent_loop import TokenPolicySession  # noqa: E402
from test_harness import Tools  # noqa: E402

EOS = 0


class Tokenizer:
    """Characters as token IDs (offset by one so 0 stays EOS)."""
    eos_token_id = EOS
    chat_template = '<function= <parameter='

    def encode(self, text, add_special_tokens=False):
        return [ord(c) + 1 for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return ''.join('<|im_end|>' if i == EOS else chr(i - 1) for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **_):
        text = ''.join(f'<|im_start|>{m["role"]}\n{m["content"]}<|im_end|>\n' for m in messages)
        return text + ('<|im_start|>assistant\n' if add_generation_prompt else '')


class Engine:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    async def generate(self, request_id, prompt_ids, sampling_params, image_data):
        self.prompts.append(list(prompt_ids))
        ids = Tokenizer().encode(self.replies.pop(0)) + [EOS]
        return types.SimpleNamespace(token_ids=ids, log_probs=[-0.5] * len(ids), stop_reason='stop')


class Loop:
    def __init__(self, replies):
        self.tokenizer, self.processor = Tokenizer(), None
        self.apply_chat_template_kwargs = {}
        self.server_manager = Engine(replies)


CALL = ('<tool_call>\n<function=text_search>\n<parameter=query>\nbridge\n</parameter>\n</function>\n'
        '</tool_call>')


def episode(replies, budget):
    loop = Loop(replies)
    prompt = Tokenizer().encode('PROMPT')
    session = TokenPolicySession(loop, prompt, None, [{'type': 'function', 'function': {
        'name': 'text_search', 'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'}}}}}],
        budget, {'temperature': 1.0})
    tools = session.tools
    result = asyncio.run(run_episode(session, Tools(), budget, [], task='vqa', tools=tools))
    return result, session, loop


class TokenLoop(unittest.TestCase):
    BUDGET = Budget(model_calls=4, tool_calls=4, context_tokens=4096, prompt_tokens=512, per_turn_tokens=512,
                    thinking_tokens=None)

    def test_masks_and_continuation(self):
        result, session, loop = episode([CALL, '<response>Lisbon [R1]</response>'], self.BUDGET)
        self.assertEqual(result['termination'], 'natural_final')
        self.assertEqual(len(session.response), len(session.mask))
        self.assertEqual(len(session.logprobs), len(session.mask))
        first = len(Tokenizer().encode(CALL)) + 1
        self.assertEqual(session.mask[:first], [1] * first)               # sampled tokens train
        observation = len(session.mask) - first - session.lengths[1]
        self.assertGreater(observation, 0)
        self.assertEqual(session.mask[first:first + observation], [0] * observation)  # observation tokens do not
        self.assertEqual(session.logprobs[first:first + observation], [0.0] * observation)
        # The second request extends the first exactly: sampled tokens are never re-rendered.
        self.assertEqual(loop.server_manager.prompts[1][:len(loop.server_manager.prompts[0]) + first],
                         loop.server_manager.prompts[0] + session.response[:first])
        self.assertIn('[Text Search Results] bridge', Tokenizer().decode(session.response))

    def test_context_counts_pending_tokens_exactly(self):
        # The harness budgets with the room the session really has: the response is capped at the
        # continuation budget, so a short prompt counts at its full budget, and pending messages count at
        # the exact length the engine then receives.
        _, session, loop = episode([CALL, '<response>Lisbon [R1]</response>', '<response>z</response>'],
                                   self.BUDGET)
        self.assertEqual(self.BUDGET.context_tokens - session.context_used(), session.remaining())
        pending = [{'role': 'tool', 'tool_call_id': 'c', 'name': 'text_search', 'content': 'x' * 300}]
        added = session.context_used(pending) - session.context_used()
        sent_before = len(session.ids)
        asyncio.run(session.generate(pending, []))
        self.assertEqual(len(loop.server_manager.prompts[-1]) - sent_before, added)

    def test_finalize_notice_enters_tokens(self):
        result, session, _ = episode([CALL, '<response>x</response>'], Budget(
            model_calls=2, tool_calls=4, context_tokens=4096, prompt_tokens=512, per_turn_tokens=512,
            thinking_tokens=None))
        self.assertEqual((result['termination'], result['forced_final']), ('forced_final', 'model_calls'))
        self.assertIn('Budget notice: the model-call budget', Tokenizer().decode(session.response))

    def test_unparseable_turn_becomes_error_observation(self):
        result, session, _ = episode(['<tool_call>\n<function=text_search>', '<response>ok</response>'],
                                     self.BUDGET)
        self.assertEqual(result['records'][0]['agent_error'], 'MALFORMED_TOOL_CALL')
        self.assertIn('MALFORMED_TOOL_CALL', Tokenizer().decode(session.response))


if __name__ == '__main__':
    unittest.main()
