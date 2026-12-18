"""Build a pluggable component from a config entry.

    {"target": "vision_autonosearch.env.http:HTTPToolEnvironment", "url": "http://tools:18997"}

`target` names a class or factory as module:attribute; every other key is passed as a keyword argument.
Configs use this for the tool environment, the judge model and the evaluated policy, so a custom search
stack or model client plugs in without code changes.
"""
import importlib

DEFAULT_MODEL = 'vision_autonosearch.llm.openai_compat:OpenAICompatibleModel'


def build(spec, default_target=None, **extra):
    spec = dict(spec)
    target = spec.pop('target', default_target)
    if not target:
        raise ValueError(f'No target in {spec}')
    module, _, name = target.partition(':')
    return getattr(importlib.import_module(module), name)(**spec, **extra)
