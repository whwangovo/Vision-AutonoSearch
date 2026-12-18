import json
import math
from pathlib import Path
import tempfile
import unittest

from vision_autonosearch.reward import evidence as e
from vision_autonosearch.reward import scoring as s
from vision_autonosearch.llm.openai_compat import OpenAICompatibleModel
from vision_autonosearch.reward.judge import JudgeClient, JudgeUnavailable, parse_object
from test_evidence import GOOD, ITEM, OBS, rubric_verdict

_IMAGE = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
_IMAGE.write(b'\x89PNG\r\n\x1a\n')
_IMAGE.close()
IMG = _IMAGE.name


def episode(answer=GOOD, termination='natural_final', obs=OBS):
    return {'final_report': answer, 'termination': termination,
            'records': [{'tool': o['tool'], 'observation': o['text'], 'source_refs': o['source_refs']} for o in obs]}


class FakeClient:
    """Answers each judge call from a function of the request's system prompt and packet."""
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def ask_json(self, messages):
        packet = json.loads(messages[1]['content'][1]['text'])
        self.calls.append(messages)
        value = self.reply(messages[0]['content'], packet, messages)
        if isinstance(value, Exception):
            raise value
        return json.dumps(value), value, messages


class VAICore(unittest.TestCase):
    def test_must_failure_skips_judge(self):
        client = FakeClient(lambda *a: self.fail('judge must not be called'))
        out = s.score_vai(client, IMG, episode(termination='turn_cap_censored', answer=''), ITEM)
        self.assertEqual((out['S'], out['eligible']), (-1.0, False))

    def test_valid(self):
        client = FakeClient(lambda *a: rubric_verdict())
        out = s.score_vai(client, IMG, episode(), ITEM)
        self.assertEqual((out['S'], out['status'], len(client.calls)), (0.5, 'valid', 1))
        self.assertEqual(out['citations'], ['R10'])
        packet = json.loads(client.calls[0][1]['content'][1]['text'])
        self.assertNotIn('observations', packet)
        self.assertEqual(packet['private_reference'], ITEM['reference'])

    def test_penalty(self):
        out = s.score_vai(FakeClient(lambda *a: rubric_verdict('met', 'met', 'violated')), IMG, episode(), ITEM)
        self.assertEqual(out['S'], 0.5)

    def test_quotation_monitor_is_recorded_but_not_scored(self):
        client = FakeClient(lambda *a: rubric_verdict())
        invented = GOOD + '\nThe BBC report adds that "Banksy himself sat at the stall and signed every canvas".'
        out = s.score_vai(client, IMG, episode(invented), ITEM)
        self.assertEqual((out['S'], len(out['quoted_unverified'])), (0.5, 1))

    def test_incomplete_output_is_unscored(self):
        out = s.score_vai(FakeClient(lambda *a: {'items': {}}), IMG, episode(), ITEM)
        self.assertEqual((out['S'], out['status']), (None, 'judge_output_incomplete'))

    def test_judge_unavailable_is_unscored(self):
        out = s.score_vai(FakeClient(lambda *a: JudgeUnavailable('down')), IMG, episode(), ITEM)
        self.assertEqual((out['S'], out['status']), (None, 'judge_unavailable'))


class VQA(unittest.TestCase):
    def run_vqa(self, verdict, answer='It is Paris.', termination='natural_final'):
        return s.score_vqa(FakeClient(lambda *a: verdict), IMG,
                           {'final_report': answer, 'termination': termination}, 'Which city?', 'Paris')

    def test_labels(self):
        self.assertEqual(self.run_vqa({'verdict': 'correct', 'answer_span': 'Paris', 'reason': 'r'})['S'], 1.0)
        self.assertEqual(self.run_vqa({'verdict': 'incorrect', 'answer_span': '', 'reason': 'r'})['S'], 0.0)
        self.assertIsNone(self.run_vqa({'verdict': 'unknown', 'answer_span': '', 'reason': 'r'})['S'])

    def test_invalid_span_is_unscored(self):
        self.assertIsNone(self.run_vqa({'verdict': 'correct', 'answer_span': 'London', 'reason': 'r'})['S'])
        # A span copied without the answer's Markdown emphasis still matches.
        self.assertEqual(self.run_vqa({'verdict': 'correct', 'answer_span': '沙勒维尔（Charleville）和梅济耶尔',
                                       'reason': 'r'}, answer='是**沙勒维尔（Charleville）**和**梅济耶尔**。')['S'], 1.0)
        self.assertIsNone(self.run_vqa({'verdict': 'correct', 'answer_span': '**', 'reason': 'r'})['S'])

    def test_no_answer_is_zero(self):
        self.assertEqual(self.run_vqa({}, answer='', termination='token_cap_censored')['S'], 0.0)




RICH = GOOD + '\nThe pop-up sold spray-art canvases on Fifth Avenue [R10].'


def is_pair(packet):
    return 'A' in packet


def prefer_rich(system, packet, messages):
    """The comparison judge prefers the answer with the Fifth Avenue point; the rubric judge gives 0.5."""
    if not is_pair(packet):
        return rubric_verdict()
    rich = ['Fifth Avenue' in packet[k]['answer'] for k in 'AB']
    return {'reason': 'r', 'winner': 'A' if rich == [True, False] else 'B' if rich == [False, True] else 'tie'}


def first_wins(system, packet, messages):
    return {'reason': 'r', 'winner': 'A'} if is_pair(packet) else rubric_verdict()


class Group(unittest.TestCase):
    def test_advantages(self):
        out = s.group_advantages([1, 0, 1, 0], [0.5, 0, -0.5, 0])
        self.assertAlmostEqual(sum(out['A']), 0, places=9)
        self.assertEqual(out['R'], [1.05, 0, 0.95, 0])
        self.assertEqual(s.group_advantages([1, None, 0])['discarded'], True)
        flat = s.group_advantages([0.5] * 8)
        self.assertEqual(flat['A'], [0.0] * 8)

    def test_comparison_weight_is_lambda(self):
        # One decided comparison moves the winner by lam * 1/2 in any group, flat or spread.
        P = [0.5, -0.5] + [0.0] * 6
        for S in ([0.5] * 8, [0.5, 0.5, 1, 1, 0, 0, -1, 0.5]):
            with_p, without = s.group_advantages(S, P)['A'], s.group_advantages(S)['A']
            self.assertAlmostEqual(with_p[0] - without[0], 0.05, places=12)
            self.assertAlmostEqual(with_p[1] - without[1], -0.05, places=12)

    def test_mean_reward_equals_mean_rubric(self):
        out = s.group_advantages([0.2, 0.4, 0.6, 0.8], e.scheduled_scores([(0, 1), (1, 2), (2, 3), (3, 0)],
                                                                           [1, 0, -1, None], 4))
        self.assertAlmostEqual(sum(out['R']) / 4, 0.5)

    def group(self, client, mode='eccr', seed=3):
        episodes = [episode(RICH), episode(), episode(RICH), episode(), episode(), episode(),
                    episode(termination='turn_cap_censored', answer='')]
        scores = [s.score_vai(client, IMG, ep, ITEM) for ep in episodes]
        self.assertEqual([x['S'] for x in scores], [0.5] * 6 + [-1.0])
        return s.score_group(client, IMG, 'vai', episodes, scores, mode=mode, seed=seed)

    def test_eccr_group(self):
        client = FakeClient(prefer_rich)
        out = self.group(client)
        self.assertEqual(out['pair']['planned'], 6)          # one cycle over the six eligible rollouts
        self.assertEqual(out['P'][6], 0.0)                   # the must-failure stays out of comparisons
        self.assertAlmostEqual(sum(out['P']), 0.0)
        self.assertGreater(min(out['P'][0], out['P'][2]), 0)
        self.assertTrue(all(p <= 0 for p in out['P'][1:6:2] + out['P'][4:6]))
        pairs = [json.loads(m[1]['content'][1]['text']) for m in client.calls]
        pairs = [p for p in pairs if is_pair(p)]
        self.assertEqual(len(pairs), 12)                     # both orders of every edge
        self.assertTrue(all('observations' in p['A'] and 'private_reference' not in p for p in pairs))
        self.assertTrue(all(math.isfinite(a) for a in out['A']))

    def test_position_preference_alone_decides_nothing(self):
        out = self.group(FakeClient(first_wins))
        self.assertEqual((out['pair']['decided'], out['P']), (0, [0.0] * 7))

    def test_grpo_mode_has_no_comparisons(self):
        client = FakeClient(lambda *a: rubric_verdict())
        episodes = [episode(), episode()]
        scores = [s.score_vai(client, IMG, ep, ITEM) for ep in episodes]
        n = len(client.calls)
        out = s.score_group(client, IMG, 'vai', episodes, scores, mode='grpo')
        self.assertEqual((len(client.calls), out['P']), (n, [0.0, 0.0]))

    def test_unscored_group_skips_comparisons(self):
        client = FakeClient(lambda *a: self.fail('no comparisons for a dropped group'))
        out = s.score_group(client, IMG, 'vai', [episode()] * 2, [{'S': 0.5}, {'S': None}], mode='eccr')
        self.assertTrue(out['discarded'])

    def test_unavailable_comparison_is_masked(self):
        def reply(system, packet, messages):
            return JudgeUnavailable('down') if is_pair(packet) else rubric_verdict()
        client = FakeClient(reply)
        episodes = [episode()] * 3
        scores = [s.score_vai(client, IMG, ep, ITEM) for ep in episodes]
        out = s.score_group(client, IMG, 'vai', episodes, scores, mode='eccr')
        self.assertEqual((out['pair']['usable'], out['P']), (0, [0.0, 0.0, 0.0]))
        self.assertFalse(out['discarded'])

    def test_unequal_scores_are_compared(self):
        def reply(system, packet, messages):
            if is_pair(packet):
                return prefer_rich(system, packet, messages)
            return rubric_verdict('met', 'met') if 'Fifth Avenue' in packet['answer'] else rubric_verdict()
        client = FakeClient(reply)
        episodes = [episode(RICH), episode()]
        scores = [s.score_vai(client, IMG, ep, ITEM) for ep in episodes]
        out = s.score_group(client, IMG, 'vai', episodes, scores, mode='eccr')
        self.assertEqual(([x['S'] for x in scores], out['pair']['planned'], out['P']), ([1.0, 0.5], 1, [1.0, -1.0]))


class Response:
    def __init__(self, status, payload=None):
        self.status_code, self._payload, self.text = status, payload, json.dumps(payload)

    def json(self):
        return self._payload


class Session:
    def __init__(self, responses):
        self.responses = responses

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def post(self, url, json, timeout, headers):
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


def ok(content):
    return Response(200, {'model': 'm', 'usage': {'prompt_tokens': 3, 'completion_tokens': 2},
                          'choices': [{'finish_reason': 'stop', 'message': {'content': content}}]})


class Client(unittest.TestCase):
    def setUp(self):
        import os
        os.environ['VAS_TEST_KEY'] = 'k'
        self.cfg = {'base_url': 'http://judge', 'model': 'm', 'api_key_env': 'VAS_TEST_KEY'}
        s_mod = __import__('vision_autonosearch.llm.openai_compat', fromlist=['time'])
        s_mod.time.sleep = lambda _: None

    def judge(self, responses, **kwargs):
        return JudgeClient(OpenAICompatibleModel(self.cfg, session_factory=lambda: Session(responses), **kwargs))

    def test_cache_and_reask(self):
        with tempfile.TemporaryDirectory() as tmp:
            responses = [ok('not json'), ok('{"decision": "tie"}')]
            client = self.judge(responses, cache_dir=tmp)
            content, verdict, _ = client.ask_json([{'role': 'user', 'content': 'x'}])
            self.assertEqual(verdict, {'decision': 'tie'})
            self.assertEqual(len(list(Path(tmp).glob('*.json'))), 2)
            again = self.judge([], cache_dir=tmp)
            self.assertEqual(again.ask_json([{'role': 'user', 'content': 'x'}])[1], {'decision': 'tie'})
            self.assertEqual(again.model.usage['cached'], 2)

    def test_transient_then_success(self):
        responses = [Response(503, {}), ConnectionError('reset'), ok('{"a": 1}')]
        client = self.judge(responses)
        self.assertEqual(client.ask_json([{'role': 'user', 'content': 'x'}])[1], {'a': 1})

    def test_permanent_error(self):
        client = self.judge([Response(400, {'error': 'bad'})])
        with self.assertRaises(JudgeUnavailable):
            client.complete([{'role': 'user', 'content': 'x'}])

    def test_request_shape(self):
        model = OpenAICompatibleModel(dict(self.cfg, extra_body={'thinking': {'type': 'disabled'}}))
        body = model.request([], json_mode=True)
        self.assertEqual(body['response_format'], {'type': 'json_object'})
        self.assertEqual((body['temperature'], body['thinking']), (0.0, {'type': 'disabled'}))

    def test_incomplete_reply_is_unavailable(self):
        cut = Response(200, {'choices': [{'finish_reason': 'length', 'message': {'content': '{"a"'}}]})
        with self.assertRaises(JudgeUnavailable):
            self.judge([cut]).complete([{'role': 'user', 'content': 'x'}])

    def test_parse_object(self):
        self.assertEqual(parse_object('```json\n{"a": 1}\n```'), {'a': 1})
        self.assertIsNone(parse_object('[1]'))


if __name__ == '__main__':
    unittest.main()
