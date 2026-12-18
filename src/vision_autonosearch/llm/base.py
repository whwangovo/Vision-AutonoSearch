"""Calling a chat model: the judges, the visit reader and API-served policies all go through `ChatModel`.

Messages use the OpenAI chat format. An image part may be given as {'type': 'image', 'image': path} or as
an OpenAI `image_url` part; implementations convert it to whatever their endpoint takes.
"""
from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass, field
import mimetypes
from pathlib import Path


class ModelUnavailable(RuntimeError):
    """The model could not be reached or refused the request; nothing usable came back."""


@dataclass
class ChatResult:
    message: dict                  # {'role': 'assistant', 'content', 'reasoning_content'?, 'tool_calls'?}
    finish_reason: str             # 'stop', 'length', 'tool_calls', ...
    model: str = ''
    usage: dict = field(default_factory=dict)


class ChatModel(ABC):
    @abstractmethod
    def chat(self, messages, *, tools=None, json_mode=False, **sampling) -> ChatResult:
        """One completion. `sampling` overrides the configured defaults (temperature, max_tokens, seed, ...).
        Transport failures are retried inside; raise ModelUnavailable when they persist."""


def image_part(path):
    mime = mimetypes.guess_type(str(path))[0] or 'image/jpeg'
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{data}'}}


def openai_messages(messages):
    """Messages with every {'type': 'image'} part turned into an inline image_url part."""
    out = []
    for message in messages:
        content = message.get('content')
        if isinstance(content, list):
            content = [image_part(p['image']) if isinstance(p, dict) and p.get('type') == 'image' else p
                       for p in content]
            message = dict(message, content=content)
        out.append(message)
    return out
