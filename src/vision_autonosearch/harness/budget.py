"""Per-episode budgets. Data generation, RL and evaluation run the same rules; only the numbers differ.

Before every model call the harness checks what is left. Once no tool calls remain, `reserved_calls` or
fewer model calls remain, fewer than `context_reserve` context tokens remain, or fewer than
`output_reserve` cumulative output tokens remain, it appends one finalize notice and the next turn must
answer. The reserved calls are part of `model_calls`, never extra.

The defaults are the RL rollout budget; `configs/eval_example.json` holds the paper's evaluation budget.
"""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Budget:
    model_calls: int = 24             # generations per episode, including the reserved final turn(s)
    tool_calls: int = 32              # executed tool calls per episode
    max_parallel_calls: int = 4       # tool calls one turn may carry
    agent_errors: int = 6             # invalid calls per episode before it stops
    repeated_invalid: int = 2         # identical invalid calls in a row before it stops
    reserved_calls: int = 1           # model calls left when the finalize notice is sent
    context_tokens: int = 65536
    context_reserve: int | None = None    # context tokens left when the notice is sent; None = per_turn_tokens
    output_tokens: int | None = None      # cumulative generated tokens per episode; None = unlimited
    output_reserve: int = 8192
    # Read by the token-level backend only (rl.agent_loop); chat backends take max_tokens from sampling.
    prompt_tokens: int = 8192
    per_turn_tokens: int = 8192
    thinking_tokens: int | None = 4096    # per assistant turn; None leaves thinking unbounded

    def __post_init__(self):
        if not 1 <= self.reserved_calls < self.model_calls:
            raise ValueError('model_calls must exceed reserved_calls, and at least one call is reserved')
        if not 1 <= self.max_parallel_calls <= self.tool_calls:
            raise ValueError('max_parallel_calls must be between 1 and tool_calls')
        if self.prompt_tokens + self.per_turn_tokens > self.context_tokens:
            raise ValueError('context_tokens must fit the prompt and one turn')

    @property
    def continuation_tokens(self):
        """Everything after the prompt: generations and observations."""
        return self.context_tokens - self.prompt_tokens

    def finalize_reason(self, model_calls, tool_calls, context_used=None, output_used=None):
        if tool_calls >= self.tool_calls:
            return 'tool_calls'
        if self.model_calls - model_calls <= self.reserved_calls:
            return 'model_calls'
        reserve = self.per_turn_tokens if self.context_reserve is None else self.context_reserve
        if context_used is not None and self.context_tokens - context_used < reserve:
            return 'context'
        if output_used is not None and self.output_tokens is not None \
                and self.output_tokens - output_used < self.output_reserve:
            return 'output_tokens'
        return None

    @classmethod
    def from_dict(cls, value):
        return cls(**dict(value or {}))

    def as_dict(self):
        return asdict(self)
