"""The policy side of an episode, as the harness sees it.

A backend only translates: it renders messages for its model and turns the model's output back into an
assistant message. Everything that decides what happens next (budgets, tool execution, error handling,
termination) stays in the harness, so every backend runs under the same rules.

Two backends ship with the package:
    rl.agent_loop.TokenPolicySession   veRL rollout engine, exact sampled token IDs and log-probs
    eval.chat_policy.ChatPolicy        any OpenAI-compatible chat endpoint (vLLM, SGLang, an API model)
"""
from abc import ABC, abstractmethod


class PolicySession(ABC):
    """One episode's conversation with the policy."""

    @abstractmethod
    async def generate(self, new_messages, messages):
        """Generate one assistant turn. `new_messages` are the messages added since the last turn (tool
        results, error observations, the finalize notice; empty on the first turn) and `messages` is the
        whole conversation including them. Token-level backends append `new_messages` to their sampled
        tokens; chat backends send `messages`. Returns harness.types.AssistantTurn."""

    def context_used(self, pending=()):
        """Tokens the conversation will hold once `pending` (the messages not yet sent: tool results, error
        observations) is appended, or None when the backend cannot tell. The harness decides whether to
        finalize from this number, so pending observations must be counted."""
        return None

    def output_used(self):
        """Tokens generated in this episode so far, or None when the backend cannot tell."""
        return None

    def close(self):
        pass


def estimate_tokens(messages):
    """A conservative token count for backends without a tokenizer: one token per CJK character and one per
    three other characters of the serialized messages."""
    import json
    text = json.dumps(list(messages), ensure_ascii=False)
    cjk = sum(1 for ch in text if '⺀' <= ch <= '鿿' or '가' <= ch <= '힯' or '豈' <= ch <= '﫿')
    return cjk + (len(text) - cjk + 2) // 3


class Policy(ABC):
    @abstractmethod
    def open(self, messages, tools):
        """Start an episode from its initial messages (contract.initial_messages). Returns a PolicySession."""
