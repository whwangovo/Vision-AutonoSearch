# Training environment

The harness, environments, reward and evaluation need only `pip install -e .`. RL training needs the stack
below; it is the environment the training code was run with end to end (rollouts with tools, judge calls,
ECCR comparisons, updates, development and checkpoints).

## Tested stack

| Component | Version |
|---|---|
| GPU / driver | H800 80 GB (sm90), NVIDIA driver 580.95, CUDA 13.0 |
| OS | Linux x86_64, glibc 2.35 |
| Python | 3.11.11 |
| PyTorch | 2.11.0+cu130 |
| vLLM | 0.24.0 |
| Transformers | 5.5.3 |
| FlashInfer | 0.6.12 |
| flash-attn | 2.8.3, built from source for CUDA 13.0 / sm90 |
| flash-linear-attention / fla-core | 0.5.2 (Qwen3.5 gated delta-net layers) |
| causal-conv1d | 1.6.2.post1, built from source |
| Ray | 2.57.0 |
| veRL | `third_party/verl` (pinned submodule, unmodified) |

`requirements/train-lock.txt` lists every other package at the exact version used.

## Install

```bash
git clone --recursive <this repo> && cd vision-autonosearch
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements/train-lock.txt
pip install -e third_party/verl --no-deps
export CUDA_HOME=/usr/local/cuda-13.0          # a CUDA 13.0 toolkit with nvcc
source scripts/env.sh
pip install --no-build-isolation flash-attn==2.8.3 causal-conv1d==1.6.2.post1
pip install -e '.[train]' --no-deps
```

## System requirements at run time

vLLM and FlashInfer compile some kernels on first use (FlashInfer all-reduce, gated delta-net prefill).
Each process that starts a rollout engine therefore needs:

- `ninja` and `nvcc` on `PATH`. Run from the activated virtual environment, which provides `ninja`.
- The CUDA 13.0 toolkit headers and the cuRAND headers on `CPATH`, and the toolkit libraries on
  `LIBRARY_PATH`. Add only the cuRAND headers (for example the `curand*.h` files of the `nvidia-curand`
  wheel, copied into their own directory). Adding the wheel's whole `include` directory mixes CUDA runtime
  headers of a different version into the build.

`scripts/env.sh` sets these and checks them. Source it in the shell that starts training, or in the shell that starts
each Ray node, so every worker inherits it. Without `ninja`, vLLM fails at start-up with
`Flashinfer allreduce workspace must be initialized when using flashinfer`.
