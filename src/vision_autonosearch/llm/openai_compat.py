"""`ChatModel` for any OpenAI-compatible /chat/completions endpoint (vLLM, SGLang, hosted APIs).

Completed responses can be cached on disk by a hash of the full request, so a restarted step reuses
finished judgments instead of paying for them again. Connection errors and HTTP 408/429/5xx are retried
with backoff; other HTTP errors raise ModelUnavailable at once. The API key is read from an environment
variable and never stored in a config.
"""
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
import threading
import time

from .base import ChatModel, ChatResult, ModelUnavailable, openai_messages


@dataclass
class OpenAICompatibleConfig:
    base_url: str                      # e.g. https://api.example.com/v1 (the /chat/completions suffix is added)
    model: str
    api_key_env: str | None = 'VAS_API_KEY'
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 4096
    seed: int | None = 42
    timeout_seconds: float = 180.0
    max_attempts: int = 6
    max_concurrency: int = 16
    # Provider-specific fields merged into every request body, e.g. {'thinking': {'type': 'disabled'}}.
    extra_body: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value):
        data = dict(value)
        nullable = {'api_key_env', 'seed'}
        cleaned = {}
        for k, v in data.items():
            if v is None:
                if k in nullable:
                    cleaned[k] = None
                elif k == 'extra_body':
                    cleaned[k] = {}
            else:
                cleaned[k] = v
        return cls(**cleaned)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


class OpenAICompatibleModel(ChatModel):
    def __init__(self, config=None, *, cache_dir=None, session_factory=None, **kwargs):
        config = config if config is not None else kwargs
        self.config = config if isinstance(config, OpenAICompatibleConfig) else OpenAICompatibleConfig.from_dict(config)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._gate = threading.BoundedSemaphore(self.config.max_concurrency)
        self._session_factory = session_factory
        self._lock = threading.Lock()
        self.usage = {'calls': 0, 'cached': 0, 'prompt_tokens': 0, 'completion_tokens': 0}

    def _headers(self):
        env = self.config.api_key_env
        if not env:
            return {}
        key = os.environ.get(env, '')
        if not key:
            raise ModelUnavailable(f'Set {env} to the API key for {self.config.base_url}')
        return {'Authorization': 'Bearer ' + key}

    def _session(self):
        if self._session_factory is not None:
            return self._session_factory()
        import requests
        session = requests.Session()
        session.trust_env = False
        return session

    def request(self, messages, *, tools=None, json_mode=False, **sampling):
        c = self.config
        body = {'model': c.model, 'messages': openai_messages(messages), 'max_tokens': c.max_tokens,
                'temperature': c.temperature, 'top_p': c.top_p}
        if c.seed is not None:
            body['seed'] = c.seed
        if tools:
            body['tools'] = tools
        if json_mode:
            body['response_format'] = {'type': 'json_object'}
        body.update(c.extra_body or {})
        body.update({k: v for k, v in sampling.items() if v is not None})
        return body

    def chat(self, messages, *, tools=None, json_mode=False, **sampling):
        body = self.request(messages, tools=tools, json_mode=json_mode, **sampling)
        path = self.cache_dir / f'{digest(body)}.json' if self.cache_dir else None
        if path is not None and path.exists():
            with self._lock:
                self.usage['cached'] += 1
            return ChatResult(**json.loads(path.read_text()))
        url = self.config.base_url.rstrip('/') + '/chat/completions'
        error = None
        for attempt in range(self.config.max_attempts):
            try:
                with self._gate, self._session() as session:
                    response = session.post(url, json=body, timeout=self.config.timeout_seconds,
                                            headers=self._headers())
            except ModelUnavailable:
                raise
            except Exception as exc:  # connection reset, timeout: the answer is unknown, ask again
                error = f'{type(exc).__name__}: {exc}'
            else:
                if response.status_code == 200:
                    payload = response.json()
                    choice = payload['choices'][0]
                    message = {'role': 'assistant', 'content': choice['message'].get('content') or ''}
                    for key in ('reasoning_content', 'tool_calls'):
                        if choice['message'].get(key):
                            message[key] = choice['message'][key]
                    if 'reasoning_content' not in message and choice['message'].get('reasoning'):
                        message['reasoning_content'] = choice['message']['reasoning']
                    result = ChatResult(message=message, finish_reason=choice.get('finish_reason') or '',
                                        model=payload.get('model') or '', usage=payload.get('usage') or {})
                    with self._lock:
                        self.usage['calls'] += 1
                        for k in ('prompt_tokens', 'completion_tokens'):
                            self.usage[k] += int(result.usage.get(k) or 0)
                    if path is not None and result.finish_reason in ('stop', 'tool_calls'):
                        path.parent.mkdir(parents=True, exist_ok=True)
                        tmp = path.with_suffix(f'.{os.getpid()}.{threading.get_ident()}.tmp')
                        tmp.write_text(json.dumps(result.__dict__, ensure_ascii=False))
                        tmp.replace(path)
                    return result
                if response.status_code in (408, 429) or response.status_code >= 500:
                    error = f'HTTP {response.status_code}'
                else:
                    raise ModelUnavailable(f'HTTP {response.status_code}: {response.text[:200]}')
            if attempt + 1 < self.config.max_attempts:
                time.sleep(min(30.0, 2.0 ** attempt + random.uniform(0, 1)))
        raise ModelUnavailable(f'{self.config.model} failed after {self.config.max_attempts} attempts: {error}')
