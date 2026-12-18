"""Harness policy backend for any chat model behind llm.base.ChatModel.

Serve a released checkpoint with an OpenAI-compatible server that parses Qwen tool calls and reasoning,
for example:

    vllm serve <checkpoint> --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3

then point an OpenAICompatibleModel at it. API models work the same way.
"""
import asyncio

from vision_autonosearch.harness.policy import Policy, PolicySession, estimate_tokens
from vision_autonosearch.harness.types import AssistantTurn
from vision_autonosearch.llm.base import ModelUnavailable


class PolicyUnavailable(RuntimeError):
    """The policy endpoint failed; the episode is not a measurement of the model."""


class ChatPolicySession(PolicySession):
    def __init__(self, model, tools, sampling):
        self.model, self.tools, self.sampling = model, tools, sampling
        self.context, self.output = None, 0

    def context_used(self, pending=()):
        if self.context is None:
            return None
        return self.context + (estimate_tokens(pending) if pending else 0)

    def output_used(self):
        return self.output

    async def generate(self, new_messages, messages):
        try:
            result = await asyncio.to_thread(self.model.chat, messages, tools=self.tools, **self.sampling)
        except ModelUnavailable as exc:
            raise PolicyUnavailable(str(exc)) from exc
        message = result.message
        usage = result.usage or {}
        if usage.get('prompt_tokens') is not None:
            self.context = int(usage['prompt_tokens']) + int(usage.get('completion_tokens') or 0)
        self.output += int(usage.get('completion_tokens') or 0)
        finish = 'length' if result.finish_reason == 'length' else 'stop'
        return AssistantTurn(message, finish=finish, metadata={'usage': result.usage})


class ChatPolicy(Policy):
    def __init__(self, model, **sampling):
        """`sampling` overrides the model's defaults per request, e.g. temperature=0.6, max_tokens=8192."""
        self.model, self.sampling = model, sampling

    def open(self, messages, tools):
        return ChatPolicySession(self.model, tools, self.sampling)
