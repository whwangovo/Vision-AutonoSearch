"""The episode rules with scripted policies and tools: no model, no network."""
import asyncio
import json
import unittest

from vision_autonosearch.env.base import EnvironmentFailure, ToolResult, ToolSession
from vision_autonosearch.harness import actions, contract
from vision_autonosearch.harness.budget import Budget
from vision_autonosearch.harness.episode import run_episode
from vision_autonosearch.harness.policy import PolicySession
from vision_autonosearch.harness.types import AssistantTurn


def call(name, i=0, **arguments):
    return {'id': f'call_{i}', 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(arguments)}}


def turn(*calls, content=''):
    message = {'role': 'assistant', 'content': content, 'reasoning_content': 'why'}
    if calls:
        message['tool_calls'] = list(calls)
    return AssistantTurn(message)


class Script(PolicySession):
    def __init__(self, turns, nearly_full=False, base=1000, per_pending=0):
        self.turns, self.seen, self.nearly_full = list(turns), [], nearly_full
        self.base, self.per_pending = base, per_pending

    async def generate(self, new_messages, messages):
        self.seen.append(new_messages)
        return self.turns.pop(0) if self.turns else turn(content='<response>late</response>')

    def context_used(self, pending=()):
        return 60000 if self.nearly_full else self.base + self.per_pending * len(pending)

    def output_used(self):
        return 100 * len(self.seen)


class Tools(ToolSession):
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def text_search(self, query):
        if self.fail:
            raise EnvironmentFailure('index down')
        self.calls.append(query)
        return ToolResult(f'[Text Search Results] {query}\nref_id: R{len(self.calls)}', True, (f'R{len(self.calls)}',))

    def visual_search(self, image, region):
        return ToolResult('[Visual Search Results]', True)

    def visit(self, url, goal):
        return ToolResult('Invalid visit', False)


def run(policy, tools=None, budget=None, task='vai'):
    messages = contract.initial_messages(task, '/x.png', 'Q?' if task == 'vqa' else None)
    return asyncio.run(run_episode(policy, tools or Tools(), budget or Budget(), messages, task=task))


class Episode(unittest.TestCase):
    def test_natural_final(self):
        policy = Script([turn(call('text_search', query='a')), turn(content='<response>A [R1]</response>')])
        episode = run(policy)
        self.assertEqual((episode['termination'], episode['forced_final']), ('natural_final', None))
        self.assertEqual(episode['final_report'], '<response>A [R1]</response>')
        self.assertEqual(episode['records'][0]['source_refs'], ['R1'])
        self.assertEqual((episode['model_calls'], episode['tool_calls']), (2, 1))
        self.assertEqual(json.loads(policy.seen[1][0]['content'])['source_refs'], ['R1'])

    def test_too_many_parallel_calls(self):
        policy = Script([turn(call('text_search', 0, query='a'), call('text_search', 1, query='b')),
                         turn(content='<response>done</response>')])
        tools = Tools()
        episode = run(policy, tools, Budget(tool_calls=4, max_parallel_calls=1))
        self.assertEqual(tools.calls, [])
        self.assertEqual(episode['records'][0]['agent_error'], 'TOO_MANY_CALLS')

    def test_tool_budget_skips_overflow_then_forces_final(self):
        policy = Script([turn(call('text_search', 0, query='a')),
                         turn(call('text_search', 0, query='b'), call('text_search', 1, query='c')),
                         turn(content='<response>done</response>')])
        tools = Tools()
        episode = run(policy, tools, Budget(tool_calls=2, max_parallel_calls=2))
        self.assertEqual(tools.calls, ['a', 'b'])
        skipped = json.loads(policy.seen[2][1]['content'])
        self.assertEqual(skipped['content'], contract.NOT_EXECUTED)
        self.assertEqual(policy.seen[2][-1], contract.finalize_notice('tool_calls'))
        self.assertEqual((episode['termination'], episode['forced_final']), ('forced_final', 'tool_calls'))

    def test_model_call_budget_reserves_final(self):
        policy = Script([turn(call('text_search', i, query=str(i))) for i in range(2)]
                        + [turn(content='<response>x</response>')])
        episode = run(policy, budget=Budget(model_calls=3))
        self.assertEqual(policy.seen[2][-1], contract.finalize_notice('model_calls'))
        self.assertEqual((episode['termination'], episode['forced_final']), ('forced_final', 'model_calls'))
        self.assertEqual(episode['model_calls'], 3)

    def test_tool_call_in_forced_turn(self):
        policy = Script([turn(call('text_search', query='a')), turn(call('text_search', query='b'))])
        episode = run(policy, budget=Budget(model_calls=2))
        self.assertEqual(episode['termination'], 'no_forced_final')
        self.assertEqual(episode['final_report'], '')

    def test_context_nearly_full(self):
        episode = run(Script([turn(content='<response>x</response>')], nearly_full=True))
        self.assertEqual((episode['termination'], episode['forced_final']), ('forced_final', 'context'))

    def test_pending_observations_count_toward_context(self):
        # 56,000 tokens fit the 65,536 context with the 8,192 reserve; the observations about to be appended
        # do not, so the next turn gets the finalize notice instead of overflowing the context.
        policy = Script([turn(call('text_search', query='a')), turn(content='<response>x [R1]</response>')],
                        base=56000, per_pending=2000)
        episode = run(policy)
        self.assertEqual(policy.seen[1][-1], contract.finalize_notice('context'))
        self.assertEqual((episode['termination'], episode['forced_final']), ('forced_final', 'context'))

    def test_invalid_call_is_an_observation(self):
        policy = Script([turn(call('visual_search', image='img_1', region=[5, 5, 6, 6])),
                         turn(content='<response>ok</response>')])
        episode = run(policy)
        self.assertEqual(episode['termination'], 'natural_final')
        self.assertEqual((episode['agent_errors'], episode['tool_calls']), (1, 0))
        error = json.loads(policy.seen[1][0]['content'])
        self.assertEqual((error['error_code'], policy.seen[1][0]['role']), ('INVALID_ARGUMENTS', 'tool'))

    def test_same_invalid_call_twice_stops(self):
        bad = turn(call('lookup', ref='R1'))
        episode = run(Script([bad, bad, bad]))
        self.assertEqual((episode['termination'], episode['agent_errors']), ('repeated_invalid_call', 2))

    def test_agent_error_budget(self):
        episode = run(Script([turn(call('lookup', ref=f'R{i}')) for i in range(10)]), budget=Budget(agent_errors=3))
        self.assertEqual(episode['termination'], 'agent_error_budget')

    def test_unparseable_turn(self):
        policy = Script([AssistantTurn({'role': 'assistant', 'content': '<tool_call>oops'}, error='Incomplete'),
                         turn(content='<response>ok</response>')])
        episode = run(policy)
        self.assertEqual(episode['records'][0]['agent_error'], 'MALFORMED_TOOL_CALL')
        self.assertEqual(policy.seen[1][0]['role'], 'user')

    def test_length_and_empty(self):
        self.assertEqual(run(Script([AssistantTurn({'role': 'assistant', 'content': 'x'}, 'length')]))
                         ['termination'], 'length_censored')
        self.assertEqual(run(Script([turn(content='  ')]))['termination'], 'empty_final')

    def test_repeated_action(self):
        episode = run(Script([turn(call('text_search', query='same')) for _ in range(4)]))
        self.assertEqual(episode['termination'], 'repeated_action')

    def test_environment_failure(self):
        episode = run(Script([turn(call('text_search', query='a'))]), Tools(fail=True))
        self.assertEqual(episode['termination'], 'environment_failure')


class Actions(unittest.TestCase):
    def test_canonical_regions(self):
        self.assertEqual(actions.canonical_action('visual_search', {'image': 'img_1'})['arguments']['region'],
                         [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(actions.canonical_action('visual_search', {'region': '[0.1,0.1,0.5,0.5]'})
                         ['arguments']['region'], [0.1, 0.1, 0.5, 0.5])
        with self.assertRaises(ValueError):
            actions.canonical_action('visual_search', {'image': 'img_1', 'region': [100, 100, 200, 200]})

    def test_schema_violation(self):
        message = {'tool_calls': [call('visit', url='u')]}
        with self.assertRaises(actions.AgentCallError) as caught:
            actions.validate(message, contract.tools(), max_calls=4)
        self.assertEqual(caught.exception.code, 'INVALID_ARGUMENTS')

    def test_batch_rejected_together(self):
        assistant = {'role': 'assistant', 'content': '',
                     'tool_calls': [call('text_search', 0, query='a'), call('visit', 1, url='u')]}
        try:
            actions.validate(assistant, contract.tools(), max_calls=4)
        except actions.AgentCallError as error:
            exchange = actions.error_exchange(assistant, error)
        codes = [json.loads(o['content'])['error_code'] for o in exchange['observations']]
        self.assertEqual(codes, ['BATCH_REJECTED', 'INVALID_ARGUMENTS'])

    def test_repeat_detector(self):
        self.assertEqual(actions.repeated_cycle(['a', 'a', 'a']), 1)
        self.assertEqual(actions.repeated_cycle(['a', 'b'] * 3), 2)
        self.assertIsNone(actions.repeated_cycle(['a', 'b', 'a', 'c']))


class Contract(unittest.TestCase):
    def test_messages(self):
        vai = contract.initial_messages('vai', '/x.png')
        self.assertEqual(vai[1]['content'][1]['text'], 'Help me understand this image.')
        vqa = contract.initial_messages('vqa', '/x.png', 'Which city?')
        self.assertEqual(vai[0], vqa[0])
        self.assertTrue(vqa[1]['content'][1]['text'].endswith('Question:\nWhich city?'))
        with self.assertRaises(ValueError):
            contract.initial_messages('vai', '/x.png', 'leak')
        self.assertEqual(contract.tool_names(), {'text_search', 'visual_search', 'visit'})

    def test_output_budget(self):
        policy = Script([turn(call('text_search', i, query=str(i))) for i in range(3)])
        episode = run(policy, budget=Budget(output_tokens=8350, output_reserve=8192))
        self.assertEqual(policy.seen[2][-1], contract.finalize_notice('output_tokens'))
        self.assertEqual(episode['termination'], 'no_forced_final')
        capped = run(Script([turn(call('text_search', i, query=str(i))) for i in range(3)]),
                     budget=Budget(output_tokens=150, output_reserve=10))
        self.assertEqual(capped['termination'], 'length_censored')

    def test_budget(self):
        b = Budget()
        self.assertEqual((b.model_calls, b.tool_calls, b.max_parallel_calls, b.agent_errors), (24, 32, 4, 6))
        with self.assertRaises(ValueError):
            Budget(model_calls=1)
        evaluation = Budget(model_calls=32, tool_calls=60, reserved_calls=3, context_tokens=131072,
                            context_reserve=16384)
        self.assertEqual(evaluation.finalize_reason(28, 10, 1000), None)
        self.assertEqual(evaluation.finalize_reason(29, 10, 1000), 'model_calls')
        self.assertEqual(evaluation.finalize_reason(5, 10, 120000), 'context')


if __name__ == '__main__':
    unittest.main()
