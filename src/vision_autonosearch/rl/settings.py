"""Run settings shared by the driver, the trainer and the agent-loop workers.

The `vas:` section of the training config is written to <run_dir>/vas.json by the launcher and its path is
exported to every Ray worker as VAS_RUN_CONFIG, so the agent loop reads the same settings as the trainer.
"""
from dataclasses import asdict, dataclass, field
import functools
import json
import os
from pathlib import Path

from vision_autonosearch.build import DEFAULT_MODEL, build
from vision_autonosearch.harness.budget import Budget

ENV = 'VAS_RUN_CONFIG'
TASK_BALANCE = ('minibatch', 'batch', 'none')


@dataclass
class Settings:
    run_dir: str
    environment: dict                   # build() spec of a ToolEnvironment, e.g. env.http:HTTPToolEnvironment
    judge: dict                         # build() spec of a ChatModel; OpenAICompatibleModel when no target
    reward_mode: str = 'eccr'           # grpo | eccr (VAI only; VQA always uses answer correctness)
    lam: float = 0.1
    seed: int = 42
    task_balance: str = 'minibatch'     # 1/2 L_VAI + 1/2 L_VQA per optimizer mini-batch
    budget: dict = field(default_factory=dict)
    rollouts_per_worker: int = 32       # concurrent trajectories per agent-loop worker
    judge_workers: int = 32             # concurrent image groups scored before each update
    dev_steps: list = field(default_factory=list)

    def __post_init__(self):
        if self.reward_mode not in ('grpo', 'eccr'):
            raise ValueError('reward_mode must be grpo or eccr')
        if self.task_balance not in TASK_BALANCE:
            raise ValueError(f'task_balance must be one of {TASK_BALANCE}')
        Budget.from_dict(self.budget)

    @property
    def run(self):
        return Path(self.run_dir)

    def budget_obj(self):
        return Budget.from_dict(self.budget)

    def write(self):
        self.run.mkdir(parents=True, exist_ok=True)
        path = self.run / 'vas.json'
        path.write_text(json.dumps(asdict(self), indent=1), encoding='utf-8')
        return path


@functools.lru_cache(maxsize=1)
def load():
    path = os.environ.get(ENV)
    if not path:
        raise RuntimeError(f'{ENV} is not set; launch through vision_autonosearch.rl.main')
    return Settings(**json.loads(Path(path).read_text(encoding='utf-8')))


@functools.lru_cache(maxsize=1)
def judge_client():
    from vision_autonosearch.reward.judge import JudgeClient
    s = load()
    spec = dict(s.judge)
    if 'target' not in spec:  # the default client caches finished judgments under the run directory
        spec['cache_dir'] = s.run / 'judge-cache'
    return JudgeClient(build(spec, DEFAULT_MODEL))


@functools.lru_cache(maxsize=1)
def environment():
    return build(load().environment)
