"""The data passed between the harness, policy backends, tool environments and the reward.

Standard library only, so the reward code can read episodes without importing a backend.

An episode (the dict `run_episode` returns) has:
    task, termination, forced_final (the budget that forced the final turn, or None), final_report,
    messages (the full conversation), records (one per tool call or agent error, in order),
    model_calls, tool_calls, agent_errors, budget.
A tool record carries `tool`, `arguments`, `observation`, `source_refs` and `valid`; the reward reads these.
"""
from dataclasses import dataclass, field

# Terminations that delivered a final answer.
FINAL_TERMINATIONS = ('natural_final', 'forced_final')
# The episode measures the policy and gets a score; anything else is an environment failure and stays
# unscored (its whole GRPO group is dropped from the update).
GRADED_TERMINATIONS = FINAL_TERMINATIONS + (
    'empty_final',              # a turn without tool calls and without text
    'length_censored',          # a turn hit the generation or context limit
    'no_forced_final',       # the forced final turn did not answer (a tool call or unparseable output)
    'repeated_action',          # the same tool calls repeated in a cycle
    'repeated_invalid_call',    # the same invalid call twice in a row
    'agent_error_budget',       # too many invalid calls in one episode
)
ENVIRONMENT_FAILURE = 'environment_failure'


@dataclass
class AssistantTurn:
    """One generation. `message` is an assistant chat message (content, optional reasoning_content and
    tool_calls). `finish` is 'stop' or 'length'. `error` is set when the backend could not decode the
    output into a message; `message['content']` then holds the raw text."""
    message: dict | None
    finish: str = 'stop'
    error: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict
