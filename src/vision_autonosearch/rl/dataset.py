"""veRL dataset over the rows written by vision_autonosearch.rl.data (set as data.custom_cls).

veRL imports this file by path, so it uses absolute imports only."""
import copy

from torch.utils.data import Dataset

from vision_autonosearch.records import read_jsonl

AGENT_NAME = 'vas'


class VASDataset(Dataset):
    """Rows are returned in file order; the stream is already expanded over epochs (data.shuffle=False)."""

    def __init__(self, data_files, tokenizer=None, config=None, processor=None, max_samples=-1):
        files = [data_files] if isinstance(data_files, str) else list(data_files)
        self.rows = [r for f in files for r in read_jsonl(f)]
        if max_samples and max_samples > 0:
            self.rows = self.rows[:max_samples]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch
        r = copy.deepcopy(self.rows[index])
        return {'raw_prompt': r['messages'], 'dummy_tensor': torch.tensor([0], dtype=torch.uint8),
                'agent_name': AGENT_NAME, 'data_source': 'vision_autonosearch', 'index': index,
                'tools_kwargs': {}, 'interaction_kwargs': {}, 'reward_model': {'ground_truth': '', 'style': 'rule'},
                'extra_info': {'sample_id': r['id'], 'task': r['task'], 'image_path': r['image'],
                               'phase': r['phase'], 'index': r['index'], 'private_path': r['private_path']}}

    @classmethod
    async def process_vision_info(cls, messages, image_patch_size, config):
        """Image extraction for the agent loop: veRL's own, so images are resized exactly as in veRL."""
        from verl.utils.dataset.rl_dataset import RLHFDataset
        return await RLHFDataset.process_vision_info(messages, image_patch_size=image_patch_size, config=config)

    def __getstate__(self):
        return self.__dict__.copy()

    def resume_dataset_state(self):
        pass
