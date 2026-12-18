# Vision-AutonoSearch

[![ICLR 2027](https://img.shields.io/badge/ICLR%202027-Accepted-brightgreen.svg)](https://openreview.net/forum?id=59uNH95GLP)

Official code for **Vision-AutonoSearch: Learning to Investigate Images** (**ICLR 2027**). A policy learns Visual Autonomous
Investigation (VAI): given only an image, it decides what to investigate, searches with real tools, and
writes an evidence-grounded explanation. It is trained jointly with search-enabled VQA, using GRPO and the
**Evidence-Constrained Comparative Reward (ECCR)**.

## Released artifacts

- **Models:** [`whwangovo/Vision-AutonoSearch-9B`](https://huggingface.co/whwangovo/Vision-AutonoSearch-9B), [`whwangovo/Vision-AutonoSearch-35B-A3B`](https://huggingface.co/whwangovo/Vision-AutonoSearch-35B-A3B)
- **Datasets (annotations + image SHA-256 checksums):** [`whwangovo/VAI-SFT`](https://huggingface.co/datasets/whwangovo/VAI-SFT), [`whwangovo/VAI-RL`](https://huggingface.co/datasets/whwangovo/VAI-RL), [`whwangovo/VAIBench`](https://huggingface.co/datasets/whwangovo/VAIBench)

## Layout

The package has six modules with one-way dependencies. Only `rl` imports veRL.

| Module | Role | Depends on |
|---|---|---|
| `harness/` | The episode contract shared by data generation, RL and evaluation: prompt and tools (`contract`), budgets, action validation and error observations (`actions`), the episode loop (`episode`), the policy-backend interface (`policy`) | `env.base` |
| `env/` | Tool environments: the abstract `ToolEnvironment` / `ToolSession` (`base`), a search stack assembled from pluggable backends (`search`, `reader`), and an HTTP service and client (`http`) | `llm.base` |
| `llm/` | The abstract `ChatModel` and an OpenAI-compatible client, used by judges, the visit reader and API-served policies | |
| `reward/` | ECCR: code checks (`evidence`), judge calls (`judge`), S / P / R / A (`scoring`), judge prompts | `llm.base`, `harness.types` |
| `rl/` | veRL integration: the token-level policy backend and agent loop, trainer, joint objective, runtime patches, data stream, launcher | everything above, `third_party/verl` |
| `eval/` | Runs the harness with a chat-served policy and reports rubric scores | `harness`, `env`, `llm`, `reward` |

`third_party/verl` is veRL pinned at the commit the training stack targets. `rl/patches.py` applies the few
runtime patches it needs, so veRL itself stays unmodified.

## The episode

Every stage runs the same harness (`harness/episode.py`). The policy sees the system prompt, the three tools
(`text_search`, `visual_search`, `visit`) and one user turn: the image with "Help me understand this
image." for VAI, or the image with the wrapped question for VQA. Rubrics and answers never reach it.

- **Finishing.** A turn without tool calls is the final answer (`natural_final`). When a budget runs low
  (no tool calls left, only the reserved model calls left, the context or the output budget nearly used),
  the harness appends one notice asking for the answer from the evidence already gathered, and the next
  turn must answer (`forced_final`).
- **Invalid calls.** An unknown tool, bad arguments or unparseable output costs a model call but no tool
  call. It returns as a structured error observation (`error_code`, `message`, `expected_schema`) that the
  policy can correct. The same invalid call twice in a row, or six in one episode, ends the episode.
- **Environment failures.** A failing backend raises `EnvironmentFailure`. The episode is left unscored,
  and in RL its whole image group is dropped from the update. It is never scored as the policy's mistake.

Budgets are `harness.budget.Budget`. The RL rollout budget is 24 model calls, 32 tool calls, a context of
65,536 tokens, 8,192 tokens per turn and 4,096 thinking tokens. The evaluation budget is 32 model calls,
60 tool calls and a context of 131,072 tokens (`configs/eval_example.json`).

## The reward

For each image, the policy samples G = 8 investigations.

1. **Must items (code, no judge).** The rollout must deliver a final answer, and the answer must be well
   formed, with no tool-call text or protocol tags. A failure sets S = −1 and keeps that rollout out of
   comparisons.
2. **Rubric score S (judge).** The judge sees the image, the K positive items, the L penalty items, the
   private reference explanation and the answer. It marks each positive item met or unmet and each penalty
   violated or clear, with a one-sentence reason; code checks that every item has exactly one valid
   verdict. S = clip((met − violated)/K, −1, 1). S asks whether the answer gets the image right.
3. **Comparisons P (judge plus code).** The eligible rollouts form one random cycle, so each meets two
   opponents. The comparison judge sees the image and both answers, each with the observations its own
   [R#] citations point to, and never the rubric or the reference. It names the better answer (more correct, more
   informative about the image, better supported by its own sources) or a tie. Only visible content,
   common knowledge and the answer's own cited observations can make an answer better; a claim its own
   observations do not state makes it worse. Every comparison runs in both orders: Z_ij = +1 when both
   orders pick i, −1 when both pick j, and 0 otherwise. P_i = Σ_j Z_ij / d_i.
4. **R = S + 0.1·P.** A = R − mean R over the group, without dividing by the group's standard deviation.
   P sums to zero over the cycle, so A = (S − mean S) + 0.1·P: the weight of P is 0.1 in every group,
   whatever the spread of S. For VQA, R = S ∈ {0, 1}, from an answer-correctness judge.
5. **Joint objective.** L = ½ L_VAI + ½ L_VQA + β L_KL, where each task's loss is a token mean over that
   task's own tokens (`rl/objective.py`).

`reward_mode` selects the reward: `grpo` (R = S) or `eccr`.

## Plugging in your own environment and models

**Tools.** Subclass `env.base.ToolSession` and `ToolEnvironment`, or assemble a session from search
backends:

```python
from vision_autonosearch.env.search import SearchEnvironment, TextSearchBackend, VisualSearchBackend, DocumentStore
from vision_autonosearch.env.reader import LLMGoalReader
from vision_autonosearch.llm.openai_compat import OpenAICompatibleModel

env = SearchEnvironment(text=MyTextIndex(), visual=MyImageIndex(), documents=MyDocuments(),
                        reader=LLMGoalReader(OpenAICompatibleModel(base_url=..., model=..., api_key_env=...)))
```

The session assigns the episode-local `R#` handles, renders observations and runs `visit` as
fetch-then-read. The reader selects passages by ID and the program copies them verbatim, so a quotation in
an observation is always source text. Serve any environment to the RL workers with
`python -m vision_autonosearch.env.http --env mypkg.tools:build`. `docs/tool_api.md` gives the contract.

The paper's training corpus is an offline search world built on the SearchEyes corpus (entity-centric text
and image retrieval). Its evaluation uses online search: Tavily for text search and Google Lens via Serper
for visual search.

**Models.** Judges, the visit reader and API-served policies take any `llm.base.ChatModel`. Configs build
components from `{"target": "module:Class", ...kwargs}` (`vision_autonosearch/build.py`). Without a
`target`, `OpenAICompatibleModel` is used. API keys are read from environment variables.

**Policies.** `harness.policy.PolicySession` is the backend interface. `rl.agent_loop.TokenPolicySession`
keeps exact sampled token IDs and log-probs for training. `eval.chat_policy.ChatPolicy` talks to any
OpenAI-compatible endpoint, such as vLLM serving a released checkpoint.

## Install

```bash
git clone --recursive https://github.com/whwangovo/Vision-AutonoSearch.git
cd Vision-AutonoSearch
pip install -e .                                          # harness, env, llm, reward, eval
```

RL training uses the stack it was run with: Python 3.11, PyTorch 2.11 (CUDA 13.0), vLLM 0.24.0, the pinned
veRL submodule, flash-attn and causal-conv1d built from source, and every other package pinned in
`requirements/train-lock.txt`. vLLM and FlashInfer compile kernels at start-up, so `ninja`, `nvcc` and the
cuRAND headers must be visible to every worker (`scripts/env.sh`). `docs/environment.md` gives the steps.

## Data

Training and evaluation use JSONL private records, one per image (`docs/data_format.md`). VAI records
carry a rubric (positive items and penalty items) and a reference explanation. VQA records carry the question
and the answer. The initial policy is the SFT checkpoint, which is also the KL reference.

## Evaluate

```bash
vllm serve <checkpoint> --served-model-name Vision-AutonoSearch-9B --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
python -m vision_autonosearch.env.http --env mypkg.tools:build --port 18997
VAS_JUDGE_API_KEY=... python -m vision_autonosearch.eval.run --config configs/eval_example.json \
    --data dev.jsonl --image-root /data --out runs/dev
```

`summary.json` reports, for each task, the mean S (VAI, ×100) or the accuracy (VQA) over scored episodes.
Coverage, the forced-final rate and terminations are reported separately. Environment and endpoint
failures stay outside the mean.

## Train

```bash
python -m vision_autonosearch.rl.data --train train.jsonl --dev dev.jsonl --image-root /data --run-dir runs/vas-9b-eccr
RUN_DIR=runs/vas-9b-eccr MODEL=/models/vas-9b-sft TOOL_URL=http://tools:18997 \
JUDGE_URL=https://api.example.com/v1 JUDGE_MODEL=judge-model bash scripts/train.sh eccr
```

The recipe (`configs/vas_9b_32gpu.yaml`) uses:

- **Batches:** 64 inputs per rollout batch (32 VAI + 32 VQA), G = 8, and two AdamW updates per batch
  (mini-batch of 32 inputs), for 119 batches.
- **Optimization:** lr 1e-6 (constant), clip 0.2, KL 0.01 (low-var) against the SFT policy, and gradient
  clipping 1.0.
- **Parallelism:** FSDP2 with Ulysses SP 2 for training; vLLM with TP 2 for rollouts, colocated and
  synchronous.

Each run writes:

- `trajectories/`: episodes, tool work and per-rollout scores
- `score-traces/<step>.json`: S, P, R, A, task weights and every comparison
- `dev-results/<step>.json`: development scores
- `checkpoints/`: FSDP checkpoints

## Tests

```bash
pytest
```

The tests need no GPU, model or network. They cover:

- the harness rules, with scripted policies and tools;
- the search environment, the goal reader and the HTTP service;
- the reward code and the judge client;
- the joint-objective weights, the data stream and the Qwen codec;
- an end-to-end evaluation run.

The veRL agent loop and trainer need GPUs.

## License

The code is released under the MIT License (`LICENSE`).

## Citation

```bibtex
@inproceedings{wang2027visionautonosearch,
  title     = {Vision-AutonoSearch: Learning to Investigate Images},
  author    = {Weihang Wang and Kainan Tu and Run Yang and Boheng Sheng and Yuchen He and Jielei Zhang and Jiahao Liu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
