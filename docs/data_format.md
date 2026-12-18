# Training data format

Training and development sets are JSONL files with one private record per image. The reward code reads
these records. The actor only ever sees the image and either the shared instruction (VAI) or the question (VQA).

## VAI record

```json
{
  "id": "vai_0123",
  "image": "images/<sha256 of the image file>.jpg",
  "reference": "A reference explanation of the image ...",
  "requirements": [
    {"id": "C1", "text": "Identifies the painting as Seurat's Bathers at Asnières; other Seurat works are not enough."},
    {"id": "C2", "text": "Explains that the subject is riverside leisure set against an industrial suburb of Paris."}
  ],
  "penalties": [
    {"id": "B1", "text": "Asserts that the whole painting was executed in the pointillist technique."}
  ]
}
```

- `requirements`: the K positive items (`C1`, `C2`, ...). Each one checks a single point and is met when the
  answer makes that point about this image.
- `penalties`: the L penalty items (`B1`, ...), possibly none. Each is a claim the answer must not assert about
  this image.
- `reference`: the reference explanation. The rubric judge uses it as the factual standard for checking
  what the answer says. The comparison judge never sees it or the rubric.

In the released data, VAI ids run from `vai_0001` to `vai_2000` and each image file is named by its SHA-256.
Other fields (for example `scene`, `source`, `image_sha256`) are carried along and ignored. `task` may be
given as `"vai"`; otherwise a record with `requirements` is a VAI record.

Rubric-writing rules used for the RL data:

1. Split a compound item only when each part can be right or wrong on its own and matters to the explanation.
2. When an item names a specific attribute (a title, a flavor, a place), state which coarser or different
   names do not count.
3. Turn each interpretation boundary into a penalty item that names its object.

## VQA record

```json
{"id": "vqa_000045", "image": "images/vqa_000045.jpg",
 "question": "Which city hosted the event shown on the banner?", "answer": "Lisbon"}
```

The answer-correctness judge accepts aliases, equivalent wording and equivalent units. Partial numerical
credit is never given.

## Preparing a run

```bash
python -m vision_autonosearch.rl.data --train train.jsonl --dev dev.jsonl --image-root /data/vas --run-dir runs/vas-9b-eccr
```

This command validates every record, writes one private file per image, and writes the planned rollout
stream. In the paper's setting the pools are 1,900 VAI and 1,900 VQA records, giving 119 rollout batches
of 32 VAI and 32 VQA inputs over about two passes. Development and checkpoint steps fall at quarters of the
run (30, 60, 90), with a final checkpoint at step 119. Ids must be unique across train and dev. `--dev` is
optional: without it no development pass runs and checkpoints fall every `--save-every` steps (default: quarters
of the run) plus the last step.
