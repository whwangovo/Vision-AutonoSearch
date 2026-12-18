"""Tool-call wire format for Qwen3.5 / Qwen3-VL chat templates.

The token-level backend keeps the engine's sampled token IDs untouched; this module only decodes them into
an assistant message (reasoning, content, tool calls) and serializes the messages that follow (tool results,
error observations, the finalize notice) into continuation tokens with the same chat template. Validating
the calls is the harness's job (harness.actions).
"""
import json
import re


def template_family(processor):
    template = processor.chat_template
    if not isinstance(template, str):
        raise ValueError('Select one explicit checkpoint chat template')
    if '<function=' in template and '<parameter=' in template:
        return 'qwen35'
    if 'args-json-object' in template and '<tool_call>' in template:
        return 'qwen3vl'
    raise ValueError('Unsupported tool template; do not guess a parser')


def generation_prefill(processor, **kwargs):
    """Text the template appends after '<|im_start|>assistant\\n' (e.g. an opening <think>)."""
    anchor = [{'role': 'user', 'content': 'template-anchor'}]
    prefix = processor.apply_chat_template(anchor, tokenize=False, add_generation_prompt=True, **kwargs)
    return prefix.rsplit('<|im_start|>assistant\n', 1)[1]


def continuation_ids(processor, messages, **kwargs):
    """Serialize tool and user messages without re-rendering or altering sampled assistant tokens.

    The Qwen3.5 template needs a real user turn before tool messages; a removable local anchor supplies that
    context, and none of its tokens enter the rollout."""
    if not messages or any(m['role'] not in ('tool', 'user') for m in messages):
        raise ValueError('Only tool and user messages may follow a generated turn')
    anchor = [{'role': 'user', 'content': 'template-anchor'}]
    base = processor.apply_chat_template(anchor, tokenize=False, add_generation_prompt=False, **kwargs)
    full = processor.apply_chat_template(anchor + messages, tokenize=False, add_generation_prompt=True, **kwargs)
    if not full.startswith(base):
        raise ValueError('Template changed anchor prefix')
    # Assistant generations end with <|im_end|>; the following newline belongs to the environment.
    tokenizer = getattr(processor, 'tokenizer', processor)
    return tokenizer.encode('\n' + full[len(base):], add_special_tokens=False)


def _xml_call(body, schemas):
    match = re.fullmatch(r'\s*<function=([A-Za-z_][\w]*)>\n?(.*?)\n?</function>\s*', body, re.S)
    if not match:
        raise ValueError('Malformed function block')
    name, parameters = match.groups()
    if name not in schemas:
        raise ValueError('Unknown function')
    arguments, end = {}, 0
    for parameter in re.finditer(r'<parameter=([A-Za-z_][\w]*)>\n?(.*?)\n?</parameter>', parameters, re.S):
        if parameters[end:parameter.start()].strip():
            raise ValueError('Unparsed parameter content')
        key, value = parameter.groups()
        props = schemas[name].get('properties', {})
        if key in arguments or key not in props:
            raise ValueError('Duplicate or unknown parameter')
        # Keep strings (including numeric-looking queries) exactly; structured values are JSON.
        if props[key].get('type') != 'string':
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
        arguments[key] = value
        end = parameter.end()
    if parameters[end:].strip():
        raise ValueError('Incomplete parameter block')
    return name, arguments


def decode_turn(text, *, family='qwen35', tools=None, prefill=''):
    """Decoded assistant message: {'role', 'content', 'reasoning_content'?, 'tool_calls'?}."""
    if family not in {'qwen3vl', 'qwen35'}:
        raise ValueError('Unsupported tool family')
    schemas = {t['function']['name']: t['function']['parameters'] for t in tools or []}
    if family == 'qwen35' and not schemas:
        raise ValueError('Qwen3.5 argument types require the advertised schemas')
    for eos in ('<|im_end|>', '<|endoftext|>'):
        if text.endswith(eos):
            text = text[:-len(eos)]
            break
    content = prefill + text
    reasoning = None
    if content.lstrip().startswith('<think>'):
        opening, separator, content = content.lstrip()[len('<think>'):].partition('</think>')
        if not separator:
            raise ValueError('Unclosed thinking block')
        reasoning = opening.strip()
    matches = list(re.finditer(r'<tool_call>(.*?)</tool_call>', content, re.S))
    if content.count('<tool_call>') != len(matches) or content.count('</tool_call>') != len(matches):
        raise ValueError('Incomplete tool call')
    calls = []
    for i, match in enumerate(matches):
        if family == 'qwen35':
            name, arguments = _xml_call(match[1], schemas)
        else:
            data = json.loads(match[1])
            if set(data) != {'name', 'arguments'}:
                raise ValueError('Expected name and arguments')
            name, arguments = data['name'], data['arguments']
        if not isinstance(arguments, dict):
            raise ValueError('Arguments must be an object')
        calls.append(dict(id=f'call_{i}', type='function',
                          function=dict(name=name, arguments=json.dumps(arguments, ensure_ascii=False))))
    message = dict(role='assistant', content=re.sub(r'<tool_call>.*?</tool_call>', '', content, flags=re.S).strip())
    if reasoning is not None:
        message['reasoning_content'] = reasoning
    if calls:
        message['tool_calls'] = calls
    return message

