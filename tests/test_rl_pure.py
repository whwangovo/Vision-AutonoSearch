"""Tests for the parts of the RL stack that need no GPU, veRL or vLLM."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from vision_autonosearch import records
from vision_autonosearch.harness import contract
from vision_autonosearch.rl import data, objective, qwen_codec as codec


class Objective(unittest.TestCase):
    def test_minibatch_layout(self):
        # 16 trajectories over 4 ranks, mini-batches of 8: each rank holds 4, two per mini-batch.
        self.assertEqual(objective.minibatch_ids(16, 4, 8), [0, 0, 1, 1] * 4)
        with self.assertRaises(ValueError):
            objective.minibatch_ids(16, 3, 8)

    def test_weights_reproduce_equal_task_means(self):
        tasks = ['vai', 'vai', 'vqa', 'vqa']
        tokens = [300, 100, 50, 50]
        w = objective.task_weights(tasks, tokens, [0] * 4)
        # token-mean of w*l over Z = 500 tokens equals 1/2 mean_VAI + 1/2 mean_VQA for any per-token loss.
        losses = [2.0, 4.0, 1.0, 3.0]  # per-token loss, constant within each trajectory
        token_mean = sum(wi * li * ti for wi, li, ti in zip(w, losses, tokens)) / sum(tokens)
        vai = (2.0 * 300 + 4.0 * 100) / 400
        vqa = (1.0 * 50 + 3.0 * 50) / 100
        self.assertAlmostEqual(token_mean, 0.5 * vai + 0.5 * vqa)

    def test_single_task_and_masked(self):
        self.assertEqual(objective.task_weights(['vai', 'vai'], [10, 30], [0, 0]), [1.0, 1.0])
        self.assertEqual(objective.task_weights(['vai', 'vqa'], [10, 0], [0, 0]), [1.0, 0.0])

    def test_balance_modes(self):
        tasks, tokens = ['vai', 'vqa'] * 4, [10, 20] * 4
        self.assertEqual(objective.balance(tasks, tokens, 'none'), [1.0] * 8)
        per_mini = objective.balance(tasks, tokens, 'minibatch', dp_size=2, minibatch_trajectories=4)
        self.assertEqual(per_mini, objective.balance(tasks, tokens, 'batch'))


class Stream(unittest.TestCase):
    def test_plan(self):
        pools = {'vai': [f'a{i}' for i in range(70)], 'vqa': [f'q{i}' for i in range(70)]}
        plan = data.plan_stream(pools, seed=42, epochs=2, per_task=32)
        ids = plan['train_ids']
        self.assertEqual(plan['rollout_steps'], 5)  # ceil(140 * 2 / 64)
        for start in range(0, len(ids), 64):
            batch = ids[start:start + 64]
            self.assertEqual(len(set(batch)), 64)
            self.assertEqual(Counter(x[0] for x in batch), {'a': 32, 'q': 32})
        self.assertEqual(data.plan_stream(pools, seed=42)['train_ids'], ids)
        self.assertNotEqual(data.plan_stream(pools, seed=7)['train_ids'], ids)

    def test_paper_recipe_size(self):
        pools = {'vai': [f'a{i}' for i in range(1900)], 'vqa': [f'q{i}' for i in range(1900)]}
        plan = data.plan_stream(pools)
        self.assertEqual(plan['rollout_steps'], 119)
        self.assertEqual(len(plan['train_ids']), 119 * 64)

    def test_prepare_writes_actor_rows_without_private_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'img.png').write_bytes(b'x')
            vai = [{'id': f'a{i}', 'image': 'img.png', 'requirements': [{'id': 'C1', 'text': 'c'}],
                    'penalties': [{'id': 'B1', 'text': 'b'}], 'reference': 'secret explanation'} for i in range(34)]
            vqa = [{'id': f'q{i}', 'image': 'img.png', 'question': f'Who {i}?', 'answer': 'secret'}
                   for i in range(34)]
            records.write_jsonl(tmp / 'train.jsonl', vai[:32] + vqa[:32])
            records.write_jsonl(tmp / 'dev.jsonl', vai[32:] + vqa[32:])
            plan = data.prepare(tmp / 'train.jsonl', tmp / 'dev.jsonl', tmp / 'run', image_root=tmp)
            self.assertEqual((plan['rollout_steps'], plan['dev_steps'], plan['save_steps']), (2, [1], [1, 2]))
            text = (tmp / 'run' / 'train.jsonl').read_text()
            self.assertNotIn('secret', text)
            row = json.loads(text.splitlines()[0])
            self.assertEqual(row['messages'][0]['content'], contract.SYSTEM_PROMPT)
            self.assertEqual(len(list((tmp / 'run' / 'private').glob('*.json'))), 68)
            with self.assertRaises(FileExistsError):
                data.prepare(tmp / 'train.jsonl', tmp / 'dev.jsonl', tmp / 'run', image_root=tmp)

    def test_prepare_without_dev_saves_every_n_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'img.png').write_bytes(b'x')
            vai = [{'id': f'a{i}', 'image': 'img.png', 'requirements': [{'id': 'C1', 'text': 'c'}],
                    'penalties': [], 'reference': 'r'} for i in range(32)]
            vqa = [{'id': f'q{i}', 'image': 'img.png', 'question': f'Who {i}?', 'answer': 'a'} for i in range(32)]
            records.write_jsonl(tmp / 'train.jsonl', vai + vqa)
            plan = data.prepare(tmp / 'train.jsonl', None, tmp / 'run', image_root=tmp, epochs=5, per_task=8,
                                save_every=5)
            self.assertEqual((plan['rollout_steps'], plan['dev_steps'], plan['save_steps'], plan['dev_ids']),
                             (20, [], [5, 10, 15, 20], []))
            self.assertFalse((tmp / 'run' / 'dev.jsonl').exists())

    def test_validate_item(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'img.png').write_bytes(b'x')
            good = {'id': 'a', 'image': 'img.png', 'reference': 'r', 'requirements': [{'id': 'C1', 'text': 'c'}],
                    'penalties': []}
            self.assertEqual(records.validate_item(good, tmp)['task'], 'vai')
            for change in ({'requirements': [{'id': 'X1', 'text': 'c'}]}, {'requirements': [{'id': 'C1', 'claim': 'c'}]},
                           {'reference': {}}):
                with self.assertRaises(ValueError):
                    records.validate_item(dict(good, **change), tmp)


class Codec(unittest.TestCase):
    TOOLS = contract.tools()

    def test_decode_qwen35_call(self):
        text = ('<think>\nCheck the caption.\n</think>\n\n<tool_call>\n<function=text_search>\n'
                '<parameter=query>\n1984 poster\n</parameter>\n</function>\n</tool_call><|im_end|>')
        message = codec.decode_turn(text, family='qwen35', tools=self.TOOLS)
        self.assertEqual(message['reasoning_content'], 'Check the caption.')
        call = message['tool_calls'][0]['function']
        self.assertEqual((call['name'], json.loads(call['arguments'])), ('text_search', {'query': '1984 poster'}))

    def test_region_is_json_inside_xml(self):
        text = ('<tool_call>\n<function=visual_search>\n<parameter=image>\nimg_1\n</parameter>\n'
                '<parameter=region>\n[0.1, 0.2, 0.5, 0.6]\n</parameter>\n</function>\n</tool_call>')
        message = codec.decode_turn(text, tools=self.TOOLS, prefill='<think>\nx\n</think>\n')
        self.assertEqual(json.loads(message['tool_calls'][0]['function']['arguments'])['region'], [0.1, 0.2, 0.5, 0.6])

    def test_malformed_call_rejected(self):
        with self.assertRaises(ValueError):
            codec.decode_turn('<tool_call>\n<function=visit>\n<parameter=url>\nu\n</tool_call>', tools=self.TOOLS)
        with self.assertRaises(ValueError):
            codec.decode_turn('<think>\nno end', tools=self.TOOLS)

    def test_final_turn(self):
        message = codec.decode_turn('<think>\ndone\n</think>\n<response>\nAnswer [R1].\n</response><|im_end|>',
                                    tools=self.TOOLS)
        self.assertEqual(message['content'], '<response>\nAnswer [R1].\n</response>')
        self.assertNotIn('tool_calls', message)


if __name__ == '__main__':
    unittest.main()
