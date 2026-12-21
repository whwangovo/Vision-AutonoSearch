<div align="center">

<h1>Vision-AutonoSearch: Learning to Investigate Images</h1>

<p>
  <a href="https://openreview.net/forum?id=59uNH95GLP"><img src="https://img.shields.io/badge/ICLR%202027-Accepted-2ea44f.svg" alt="ICLR 2027"></a>
  <a href="https://huggingface.co/whwangovo/Vision-AutonoSearch-9B"><img src="https://img.shields.io/badge/%F0%9F%A4%97-VAS--9B-blue.svg" alt="VAS-9B"></a>
  <a href="https://huggingface.co/whwangovo/Vision-AutonoSearch-35B-A3B"><img src="https://img.shields.io/badge/%F0%9F%A4%97-VAS--35B--A3B-blue.svg" alt="VAS-35B-A3B"></a>
  <a href="https://huggingface.co/datasets/whwangovo/VAIBench"><img src="https://img.shields.io/badge/%F0%9F%A4%97-VAIBench%20%26%20Data-orange.svg" alt="Datasets"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-lightgrey.svg" alt="License"></a>
</p>

<p>
  Official implementation of <strong>Vision-AutonoSearch (VAS)</strong>.<br>
  Given only an image and a general request, the agent decides what visual clues to investigate, searches with real tools, and produces an evidence-grounded explanation—trained jointly with search-augmented VQA using GRPO and <strong>Evidence-Constrained Comparative Reward (ECCR)</strong>.
</p>

<img src="assets/teaser.png" alt="Visual Question Answering vs. Visual Autonomous Investigation" width="96%">

</div>

---

## News

- **`[2026-12]`** **Vision-AutonoSearch** has been accepted to **ICLR 2027** ([OpenReview](https://openreview.net/forum?id=59uNH95GLP)).
- **`[2026-12]`** Released full training & evaluation code, **Vision-AutonoSearch-9B** and **Vision-AutonoSearch-35B-A3B** weights, and curated **VAI-SFT**, **VAI-RL**, and **VAIBench** annotations.

## Highlights

1. **Visual Autonomous Investigation (VAI):** Unlike question-directed VQA, the agent receives only an image and `"Help me understand this image."` It identifies visual clues worth pursuing, invokes `text_search`, `visual_search`, and `visit`, and decides when its explanation is complete.
2. **Strong VAI & VQA performance under one protocol:** `Vision-AutonoSearch-9B` averages **66.2** across four VAI benchmarks (vs. **37.1–45.9** for specialized multimodal search agents) while reaching **56.6** on VQA. Scaling to `Vision-AutonoSearch-35B-A3B` (~3B active parameters) reaches **73.6** VAI average (**79.5** on VAIBench) and **63.7** VQA average, exceeding tool-enabled Gemini-2.5-Pro (**68.3**) and Claude-4-Sonnet (**57.2**) on VAI.
3. **Evidence-Constrained Comparative Reward (ECCR):** Pairing rubric scores with evidence-verified within-group comparisons raises VAIBench from **69.9** to **73.6** while cutting the unsupported claim rate (UCR) from **10.6%** to **7.3%**, corroborated by an independent judge and blinded human raters.
4. **VAI supervision transfers to VQA:** Under a matched RL budget, adding VAI supervision improves all three search-augmented VQA benchmarks (MMSearch, FactualVQA, and BrowseComp-VL).

<div align="center">
  <img src="assets/overview.png" alt="Main Results Overview" width="94%">
</div>

---

## Models & Datasets

### Models

| Model | Backbone (Active Params) | VAI Avg | VAIBench | VQA Avg | License | Download |
|---|---|---:|---:|---:|---|---|
| **Vision-AutonoSearch-9B** | Qwen3.5-9B (9B) | 66.2 | 73.6 | 56.6 | Apache-2.0 | [🤗 HuggingFace](https://huggingface.co/whwangovo/Vision-AutonoSearch-9B) |
| **Vision-AutonoSearch-35B-A3B** | Qwen3.5-35B-A3B (35B / ~3B) | **73.6** | **79.5** | **63.7** | Apache-2.0 | [🤗 HuggingFace](https://huggingface.co/whwangovo/Vision-AutonoSearch-35B-A3B) |

### Datasets

All dataset repositories distribute **annotations and image SHA-256 checksums only** (third-party images are not redistributed).

| Dataset | Purpose | Size | Contents | Download |
|---|---|---|---|---|
| **VAI-SFT** | SFT trajectories (refined unified release) | 1,773 VAI + 2,377 VQA (4,150 total) | Multi-turn tool trajectories + `images.sha256` | [🤗 HuggingFace](https://huggingface.co/datasets/whwangovo/VAI-SFT) |
| **VAI-RL** | RL rubrics & splits | 1,900 train / 100 dev VAI; 1,900 train / 100 dev VQA | Private rubrics, references, VQA splits + `images.sha256` | [🤗 HuggingFace](https://huggingface.co/datasets/whwangovo/VAI-RL) |
| **VAIBench** | VAI evaluation benchmark | 100 cases (`SL001`–`SL100`) | Criteria (`Q`), grounding checks (`E`), claim ledger + `images.sha256` | [🤗 HuggingFace](https://huggingface.co/datasets/whwangovo/VAIBench) |

```bash
# Download checkpoints with HuggingFace CLI
hf download whwangovo/Vision-AutonoSearch-9B --local-dir ./checkpoints/Vision-AutonoSearch-9B
hf download whwangovo/Vision-AutonoSearch-35B-A3B --local-dir ./checkpoints/Vision-AutonoSearch-35B-A3B
```

---

## Quick Start

### 1. Install

```bash
git clone --recursive https://github.com/whwangovo/Vision-AutonoSearch.git
cd Vision-AutonoSearch
pip install -e .                                          # harness, env, llm, reward, eval
```

RL training uses the pinned stack: Python 3.11, PyTorch 2.11 (CUDA 13.0), vLLM 0.24.0, the pinned `third_party/verl` submodule, `flash-attn` and `causal-conv1d` built from source, and the packages in `requirements/train-lock.txt`. vLLM and FlashInfer compile kernels at start-up, so `ninja`, `nvcc`, and the cuRAND headers must be visible to every worker (`scripts/env.sh`). See [`docs/environment.md`](docs/environment.md) for full setup steps.

### 2. Data format

Training and evaluation use JSONL private records, one per image ([`docs/data_format.md`](docs/data_format.md)). VAI records carry a rubric (positive items and penalty items) and a reference explanation; VQA records carry the question and reference answer. The initial RL policy is the SFT checkpoint, which is also the KL reference.

### 3. Evaluate

```bash
vllm serve ./checkpoints/Vision-AutonoSearch-9B \
  --served-model-name Vision-AutonoSearch-9B \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3

python -m vision_autonosearch.env.http --env mypkg.tools:build --port 18997

VAS_JUDGE_API_KEY=... python -m vision_autonosearch.eval.run \
  --config configs/eval_example.json \
  --data dev.jsonl --image-root /data --out runs/dev
```

`summary.json` reports the mean `S` (VAI, ×100) or accuracy (VQA) over scored episodes. Coverage, forced-final rate, and terminations are reported separately; environment and endpoint failures stay outside the mean.

### 4. Train (Joint RL with ECCR)

```bash
python -m vision_autonosearch.rl.data \
  --train train.jsonl --dev dev.jsonl --image-root /data --run-dir runs/vas-9b-eccr

RUN_DIR=runs/vas-9b-eccr MODEL=/models/vas-9b-sft TOOL_URL=http://tools:18997 \
JUDGE_URL=https://api.example.com/v1 JUDGE_MODEL=judge-model \
bash scripts/train.sh eccr
```

`reward_mode` selects `grpo` (`R = S`) or `eccr` (`R = S + 0.1·P`). The default recipe (`configs/vas_9b_32gpu.yaml`) uses:

- **Batches:** 64 inputs per rollout batch (32 VAI + 32 VQA), `G = 8`, two AdamW updates per batch (mini-batch of 32 inputs), for 119 batches.
- **Optimization:** lr `1e-6` (constant), clip `0.2`, KL `0.01` (low-var) against the SFT policy, gradient clipping `1.0`.
- **Parallelism:** FSDP2 with Ulysses SP 2 for training; vLLM with TP 2 for rollouts, colocated and synchronous.

Each run writes `trajectories/`, `score-traces/<step>.json`, `dev-results/<step>.json`, and `checkpoints/`.

### 5. Offline Tests

```bash
pytest
```

The test suite requires no GPU, model, or network access. It covers the harness rules, search environment, goal reader, HTTP service, ECCR reward code and judge client, joint-objective weights, data stream, Qwen codec, and an end-to-end scripted evaluation run.

---

## Architecture & Method Details

The package has six modules with one-way dependencies. Only `rl` imports veRL (`third_party/verl` stays unmodified via runtime patches in `rl/patches.py`).

| Module | Role | Depends on |
|---|---|---|
| `harness/` | Episode contract shared by data generation, RL, and evaluation: prompt & tools (`contract`), budgets, action validation & error observations (`actions`), episode loop (`episode`), policy backend interface (`policy`) | `env.base` |
| `env/` | Tool environments: abstract `ToolEnvironment` / `ToolSession` (`base`), pluggable search & reader stack (`search`, `reader`), HTTP service & client (`http`) | `llm.base` |
| `llm/` | Abstract `ChatModel` and an OpenAI-compatible client for judges, visit reader, and API-served policies | — |
| `reward/` | ECCR: code checks (`evidence`), judge calls (`judge`), `S / P / R / A` scoring (`scoring`), judge prompts | `llm.base`, `harness.types` |
| `rl/` | veRL integration: token-level policy backend and agent loop, trainer, joint objective, runtime patches, data stream, launcher | everything above, `third_party/verl` |
| `eval/` | Runs the harness with a chat-served policy and reports rubric scores | `harness`, `env`, `llm`, `reward` |

<details>
<summary><strong>Episode contract, budgets, and failure handling</strong></summary>

Every stage runs the same harness (`harness/episode.py`). The policy sees the system prompt, three tools (`text_search`, `visual_search`, `visit`), and one user turn: the image with `"Help me understand this image."` for VAI, or the image with the wrapped question for VQA. Rubrics and answers never reach it.

- **Finishing:** A turn without tool calls is the final answer (`natural_final`). When a budget runs low (no tool calls left, only reserved model calls left, or context/output budget nearly used), the harness appends one notice asking for the answer from gathered evidence, and the next turn must answer (`forced_final`).
- **Invalid calls:** An unknown tool, bad arguments, or unparseable output costs a model call (no tool call) and returns a structured error observation (`error_code`, `message`, `expected_schema`) so the policy can self-correct. Two identical invalid calls in a row, or six in one episode, end the episode.
- **Environment failures:** A failing backend raises `EnvironmentFailure`. The episode is left unscored, and in RL its entire image group is dropped from the update—never scored as a policy mistake.

Budgets are configured in `harness.budget.Budget`:
- **RL rollout:** 24 model calls, 32 tool calls, 65,536 context tokens, 8,192 output tokens/turn, 4,096 thinking tokens.
- **Evaluation:** 32 model calls, 60 tool calls, 131,072 context tokens (`configs/eval_example.json`).

</details>

<details>
<summary><strong>ECCR reward formulation</strong></summary>

For each image, the policy samples `G = 8` investigations:

1. **Must items (code, no judge):** The rollout must deliver a well-formed final answer with no tool-call text or protocol tags. Failure sets `S = -1` and excludes the rollout from comparisons.
2. **Rubric score `S` (judge):** The judge sees the image, `K` positive items, `L` penalty items, private reference explanation, and candidate answer. Code verifies one valid verdict per item, and `S = clip((met - violated) / K, -1, 1)`.
3. **Evidence-constrained comparisons `P` (judge + code):** Eligible rollouts form one random cycle (two opponents each). The comparison judge sees the image and both answers, each paired only with the observations its own `[R#]` citations point to (never the rubric or reference). Only visible content, common knowledge, and an answer's own cited observations can justify a preference; unsupported claims penalize it. Each pair runs in both orders: `Z_ij = +1` when both orders pick `i`, `-1` when both pick `j`, and `0` otherwise, giving `P_i = Σ_j Z_ij / d_i`.
4. **Combined reward & advantage:** `R = S + 0.1·P`, with `A = R - mean(R)` over the group (no std division). Since `P` sums to zero over the cycle, `A = (S - mean(S)) + 0.1·P`. For VQA, `R = S ∈ {0, 1}` from an answer-correctness judge.
5. **Joint objective:** `L = ½ L_VAI + ½ L_VQA + β L_KL`, where each task's loss is a token mean over that task's own tokens (`rl/objective.py`).

</details>

<details>
<summary><strong>Plugging in custom tools, models, and policies</strong></summary>

**Tools:** Subclass `env.base.ToolSession` and `ToolEnvironment`, or assemble a session from pluggable search backends:

```python
from vision_autonosearch.env.search import SearchEnvironment, TextSearchBackend, VisualSearchBackend, DocumentStore
from vision_autonosearch.env.reader import LLMGoalReader
from vision_autonosearch.llm.openai_compat import OpenAICompatibleModel

env = SearchEnvironment(
    text=MyTextIndex(),
    visual=MyImageIndex(),
    documents=MyDocuments(),
    reader=LLMGoalReader(OpenAICompatibleModel(base_url=..., model=..., api_key_env=...)),
)
```

The session assigns episode-local `R#` handles, renders observations, and runs `visit` as fetch-then-read (selecting passage IDs and copying verbatim source text). Serve any environment over HTTP with `python -m vision_autonosearch.env.http --env mypkg.tools:build` (contract in [`docs/tool_api.md`](docs/tool_api.md)). In the paper, RL training runs on an offline search world built on the SearchEyes corpus, and evaluation uses online Tavily text search + Google Lens via Serper.

**Models:** Judges, the visit reader, and API-served policies accept any `llm.base.ChatModel`. Configs instantiate components via `{"target": "module:Class", ...kwargs}` (`vision_autonosearch/build.py`), defaulting to `OpenAICompatibleModel` with API keys read from environment variables.

**Policies:** `harness.policy.PolicySession` defines the backend interface. `rl.agent_loop.TokenPolicySession` retains exact sampled token IDs and log-probs for RL, while `eval.chat_policy.ChatPolicy` talks to any OpenAI-compatible server such as vLLM.

</details>

---

## Acknowledgements

This work builds on open-source contributions from [Qwen3.5](https://huggingface.co/Qwen), [veRL](https://github.com/volcengine/verl), [vLLM](https://github.com/vllm-project/vllm), and the [SearchEyes](https://arxiv.org/abs/2607.05943) corpus.

## License

- **Code:** Released under the [MIT License](LICENSE).
- **Model weights:** Released under the Apache-2.0 License (inherited from Qwen3.5).

## Citation

If you find Vision-AutonoSearch, VAIBench, or ECCR useful in your research, please cite:

```bibtex
@inproceedings{wang2027visionautonosearch,
  title     = {Vision-AutonoSearch: Learning to Investigate Images},
  author    = {Weihang Wang and Kainan Tu and Run Yang and Boheng Sheng and Yuchen He and Jielei Zhang and Jiahao Liu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
