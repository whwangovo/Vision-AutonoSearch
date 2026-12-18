"""End to end through eval.run with scripted model, tools and judge."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from vision_autonosearch.env.base import EnvironmentFailure, ToolEnvironment, ToolResult, ToolSession
from vision_autonosearch.eval import run as runner
from vision_autonosearch.llm.base import ChatModel, ChatResult


class PolicyModel(ChatModel):
    def __init__(self, **_):
        pass

    def chat(self, messages, *, tools=None, json_mode=False, **sampling):
        assert sampling == {'temperature': 0.6}
        if messages[-1]['role'] == 'tool':
            return ChatResult({'role': 'assistant', 'content': '<response>Lisbon [R1]</response>'}, 'stop')
        call = {'id': 'c0', 'type': 'function', 'function': {'name': 'text_search', 'arguments': '{"query": "q"}'}}
        return ChatResult({'role': 'assistant', 'content': '', 'tool_calls': [call]}, 'tool_calls')


class Session(ToolSession):
    def text_search(self, query):
        return ToolResult('[Text Search Results]\nref_id: R1', True, ('R1',))

    def visual_search(self, image, region):
        raise NotImplementedError

    def visit(self, url, goal):
        raise NotImplementedError


class Environment(ToolEnvironment):
    def open(self, image, work_dir):
        if 'broken' in image:
            raise EnvironmentFailure('cannot open')
        return Session()


class Judge(ChatModel):
    def __init__(self, **_):
        pass

    def chat(self, messages, *, tools=None, json_mode=False, **sampling):
        verdict = {'verdict': 'correct', 'answer_span': 'Lisbon', 'reason': 'matches'}
        return ChatResult({'role': 'assistant', 'content': json.dumps(verdict)}, 'stop')


class Run(unittest.TestCase):
    def test_vqa(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name in ('ok.png', 'broken.png'):
                (tmp / name).write_bytes(b'x')
            records = [{'id': 'q1', 'task': 'vqa', 'image': str(tmp / 'ok.png'), 'question': 'Where?', 'answer': 'Lisbon'},
                       {'id': 'q2', 'task': 'vqa', 'image': str(tmp / 'broken.png'), 'question': 'Where?',
                        'answer': 'Lisbon'}]
            config = {'policy': {'model': {'target': 'test_eval:PolicyModel'}, 'sampling': {'temperature': 0.6}},
                      'environment': {'target': 'test_eval:Environment'}, 'judge': {'target': 'test_eval:Judge'}}
            summary = asyncio.run(runner.run(config, records, tmp / 'out'))
            self.assertEqual(summary['vqa']['accuracy'], 100.0)
            self.assertEqual((summary['vqa']['scored'], summary['vqa']['coverage']), (1, 0.5))
            self.assertEqual(summary['vqa']['terminations'], {'natural_final': 1, 'environment_failure': 1})
            saved = json.loads((tmp / 'out' / 'episodes' / 'q1.json').read_text())
            self.assertEqual(saved['episode']['final_report'], '<response>Lisbon [R1]</response>')
            # Re-running with a different config against the same output directory must fail.
            other = {'policy': {'model': {'target': 'test_eval:PolicyModel'}, 'sampling': {'temperature': 0.2}},
                     'environment': {'target': 'test_eval:Environment'}, 'judge': {'target': 'test_eval:Judge'}}
            with self.assertRaises(RuntimeError):
                asyncio.run(runner.run(other, records, tmp / 'out'))

    def test_openai_config_preserves_explicit_nulls(self):
        from vision_autonosearch.llm.openai_compat import OpenAICompatibleConfig, OpenAICompatibleModel
        cfg = OpenAICompatibleConfig.from_dict({
            'base_url': 'http://localhost:8000/v1',
            'model': 'Vision-AutonoSearch-9B',
            'api_key_env': None,
            'seed': None,
        })
        self.assertIsNone(cfg.api_key_env)
        self.assertIsNone(cfg.seed)
        model = OpenAICompatibleModel(cfg)
        self.assertEqual(model._headers(), {})
        body = model.request([{'role': 'user', 'content': 'hi'}])
        self.assertNotIn('seed', body)


if __name__ == '__main__':
    unittest.main()
