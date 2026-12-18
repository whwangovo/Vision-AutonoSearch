"""Turning an assistant message into tool actions, and invalid calls into observations.

Only unambiguous argument forms are normalized (named regions, a bbox serialized as a string). Anything
else is the policy's own error: it goes back into the conversation as a structured observation the policy
can correct, and it is never repaired by guessing what the policy meant.
"""
from copy import deepcopy
import hashlib
import json

from jsonschema import Draft202012Validator

from .types import ToolCall

NAMED_REGIONS = {
    'full': [0.0, 0.0, 1.0, 1.0],
    'center': [0.2, 0.2, 0.8, 0.8],
    'top_half': [0.0, 0.0, 1.0, 0.55],
    'bottom_half': [0.0, 0.45, 1.0, 1.0],
    'left_half': [0.0, 0.0, 0.55, 1.0],
    'right_half': [0.45, 0.0, 1.0, 1.0],
}


class AgentCallError(ValueError):
    """An invalid call written by the policy. The error code and the expected schema go back to it."""

    def __init__(self, message, *, code, expected_schema=None, call_id=''):
        super().__init__(message)
        self.code, self.expected_schema, self.call_id = code, expected_schema, call_id


def parse_tool_calls(message, *, max_calls):
    calls = message.get('tool_calls') or []
    if not calls:
        return []
    if not isinstance(calls, list) or len(calls) > max_calls:
        raise AgentCallError(f'one turn carries 1 to {max_calls} tool calls', code='TOO_MANY_CALLS')
    parsed, ids = [], set()
    for call in calls:
        function = call.get('function') if isinstance(call, dict) else None
        if not isinstance(function, dict):
            raise AgentCallError('tool call.function must be an object', code='MALFORMED_TOOL_CALL')
        raw = function.get('arguments', {})
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except (TypeError, ValueError) as exc:
            raise AgentCallError(f'tool arguments are not a JSON object: {exc}', code='MALFORMED_TOOL_CALL') from exc
        if not isinstance(arguments, dict):
            raise AgentCallError('tool arguments must decode to an object', code='MALFORMED_TOOL_CALL')
        call_id = str(call.get('id') or '')
        if not call_id or call_id in ids:
            raise AgentCallError('parallel tool calls need unique non-empty ids', code='MALFORMED_TOOL_CALL')
        ids.add(call_id)
        parsed.append(ToolCall(call_id=call_id, name=str(function.get('name') or ''), arguments=arguments))
    return parsed


def canonical_action(name, arguments):
    """The canonical action a tool environment executes: {'tool', 'arguments'}."""
    normalized = deepcopy(dict(arguments))
    if name == 'visual_search':
        region = normalized.get('region', 'full')
        if isinstance(region, str):
            region = region.strip()
            if region in NAMED_REGIONS:
                region = list(NAMED_REGIONS[region])
            else:  # a bbox serialized twice, e.g. "[0.1, 0.2, 0.5, 0.6]"
                try:
                    region = json.loads(region)
                except json.JSONDecodeError as error:
                    raise ValueError(f'unsupported visual_search region: {region}') from error
        if (not isinstance(region, list) or len(region) != 4
                or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 1 for x in region)
                or not (region[0] < region[2] and region[1] < region[3])):
            raise ValueError('visual_search region must be an ordered bbox normalized to 0-1')
        normalized['region'] = [float(x) for x in region]
    return {'tool': name, 'arguments': normalized}


def validate(message, tools, *, max_calls):
    """(calls, canonical actions) for one assistant message. The whole batch is validated before anything
    runs, so an invalid call never leaves half a batch executed. Raises AgentCallError."""
    calls = parse_tool_calls(message, max_calls=max_calls)
    schemas = {t['function']['name']: t['function'].get('parameters') for t in tools}
    unknown = sorted({c.name for c in calls if c.name not in schemas})
    if unknown:
        raise AgentCallError('unknown tool(s): ' + ', '.join(unknown), code='UNKNOWN_TOOL',
                             expected_schema=sorted(schemas))
    actions = []
    for call in calls:
        schema = schemas[call.name]
        try:
            if schema is not None and next(Draft202012Validator(schema).iter_errors(call.arguments), None):
                raise ValueError('arguments violate the advertised schema')
            actions.append(canonical_action(call.name, call.arguments))
        except ValueError as error:
            raise AgentCallError(str(error), code='INVALID_ARGUMENTS', expected_schema=deepcopy(schema),
                                 call_id=call.call_id) from error
    return calls, actions


def error_exchange(assistant, error):
    """The invalid turn kept as written, plus structured error observations.

    Returns {'assistant', 'observations', 'payload', 'fingerprint'}; the fingerprint identifies the batch so
    the harness can notice the same invalid call repeated."""
    payload = {'status': 'error', 'error_code': getattr(error, 'code', 'MALFORMED_TOOL_CALL'),
               'message': str(error), 'expected_schema': getattr(error, 'expected_schema', None)}
    failed_id = getattr(error, 'call_id', '')
    raw_calls = list(assistant.get('tool_calls') or [])
    call_ids = [str(c.get('id') or '') for c in raw_calls if isinstance(c, dict)]
    answerable = bool(raw_calls) and len(call_ids) == len(raw_calls) and all(call_ids) \
        and len(set(call_ids)) == len(call_ids)
    shown = deepcopy(dict(assistant))
    if failed_id:
        payload['failed_tool_call_id'] = failed_id
    observations = []
    if answerable:
        for call_id, call in zip(call_ids, raw_calls):
            body = payload
            if failed_id and call_id != failed_id:  # valid itself, rejected with its batch
                body = {'status': 'error', 'error_code': 'BATCH_REJECTED',
                        'message': 'not executed: another call in the same batch was invalid; '
                                   'reissue this call with the batch',
                        'expected_schema': None, 'failed_tool_call_id': failed_id}
            observations.append({'role': 'tool', 'tool_call_id': call_id,
                                 'name': str((call.get('function') or {}).get('name') or ''),
                                 'content': json.dumps(body, ensure_ascii=False)})
    else:  # calls that cannot be answered one by one: show the policy what it wrote
        shown.pop('tool_calls', None)
        payload['rejected_tool_calls'] = deepcopy(raw_calls)
        observations.append({'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)})
    fingerprint = hashlib.sha256(json.dumps([raw_calls, assistant.get('content') if not raw_calls else None],
                                            ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()
    return {'assistant': shown, 'observations': observations, 'payload': payload, 'fingerprint': fingerprint}


def repeated_cycle(actions, *, repeat_limit=3, max_cycle_length=4):
    """Shortest exactly repeated suffix period (A,A,A or A,B,A,B,A,B), or None."""
    for period in range(1, max_cycle_length + 1):
        width = period * repeat_limit
        if len(actions) >= width:
            suffix = list(actions[-width:])
            if suffix == suffix[:period] * repeat_limit:
                return period
    return None
