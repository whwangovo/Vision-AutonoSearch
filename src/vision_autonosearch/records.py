"""Private records: one JSON object per image, read by the reward and never shown to the policy.

    VAI: {"id", "image", "reference", "requirements": [{"id", "text"}], "penalties": [{"id", "text"}]}
    VQA: {"id", "image", "question", "answer"}

`task` ("vai" or "vqa") may be given; otherwise it follows from the fields. docs/data_format.md describes them.
"""
import json
from pathlib import Path

REQUIRED = {'vai': ('id', 'image', 'reference', 'requirements', 'penalties'),
            'vqa': ('id', 'image', 'question', 'answer')}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def task_of(item):
    if item.get('task'):
        return item['task']
    return 'vai' if 'requirements' in item else 'vqa' if 'question' in item else None


def validate_item(item, root=None):
    task = task_of(item)
    if task not in REQUIRED:
        raise ValueError(f'{item.get("id")}: task must be vai or vqa')
    missing = [k for k in REQUIRED[task] if k not in item]
    if missing:
        raise ValueError(f'{item["id"]}: missing {missing}')
    image = Path(item['image'])
    if root is not None and not image.is_absolute():
        image = Path(root) / image
    if not image.is_file():
        raise ValueError(f'{item["id"]}: image not found: {image}')
    if task == 'vai':
        for key, prefix in (('requirements', 'C'), ('penalties', 'B')):
            entries = item[key]
            ids = [x.get('id') for x in entries]
            if key == 'requirements' and not ids:
                raise ValueError(f'{item["id"]}: a rubric needs at least one positive item')
            if len(set(ids)) != len(ids) or not all(isinstance(i, str) and i.startswith(prefix) for i in ids):
                raise ValueError(f'{item["id"]}: {key} need unique {prefix}# ids')
            if not all(isinstance(x.get('text'), str) and x['text'].strip() for x in entries):
                raise ValueError(f'{item["id"]}: every {key} entry needs a text')
        if not isinstance(item['reference'], str) or not item['reference'].strip():
            raise ValueError(f'{item["id"]}: reference must be the reference explanation text')
    return dict(item, task=task, image=str(image.resolve()))
