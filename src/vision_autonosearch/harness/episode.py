"""One investigation: the policy alternates between thinking, tool calls and observations, then answers.

Two ways to finish:
- natural_final: a turn without tool calls and with text. That text is the final answer.
- forced_final: when a budget runs low (harness.budget.Budget.finalize_reason), the harness appends one
  notice asking for the answer from the evidence already gathered, and the next turn must answer.

Invalid calls (unknown tool, bad arguments, unparseable output) are the policy's own errors. They cost a
model call but no tool call, and go back as a structured error observation the policy can correct; the same
invalid call twice in a row, or Budget.agent_errors in total, ends the episode. A tool environment failure
is not the policy's error: the episode ends as environment_failure and is never scored.
"""
import asyncio
from copy import deepcopy
import json

from vision_autonosearch.env.base import EnvironmentFailure

from . import actions as act
from . import contract
from .types import ENVIRONMENT_FAILURE


def _tool_message(call, result):
    return {'role': 'tool', 'tool_call_id': call.call_id, 'name': call.name,
            'content': json.dumps({'valid': result.valid, 'source_refs': list(result.source_refs),
                                   'content': result.observation}, ensure_ascii=False)}


async def run_episode(policy, tools_session, budget, messages, *, task, tools=None):
    """Run one episode. `policy` is a harness.policy.PolicySession already opened on `messages`;
    `tools_session` an env.base.ToolSession. Returns the episode dict described in harness.types."""
    tools = contract.tools() if tools is None else tools
    messages = deepcopy(messages)
    records, executed = [], []
    model_calls = tool_calls = agent_errors = repeats = 0
    last_error = None
    pending, finalizing = [], None
    termination, final = None, ''

    while termination is None:
        output_used = policy.output_used()
        if output_used is not None and budget.output_tokens is not None and output_used >= budget.output_tokens:
            termination = 'length_censored'
            break
        if finalizing is None:
            # Count the pending observations: they enter the context before the next turn is generated.
            finalizing = budget.finalize_reason(model_calls, tool_calls, policy.context_used(pending), output_used)
            if finalizing:
                pending.append(contract.finalize_notice(finalizing))
                records.append({'turn': model_calls, 'finalize_notice': finalizing})
        messages += pending
        turn = await policy.generate(pending, deepcopy(messages))
        pending = []
        model_calls += 1
        if turn.finish != 'stop' or turn.message is None:
            termination = 'length_censored'
            break
        assistant = turn.message
        try:
            if turn.error:
                raise act.AgentCallError(f'could not parse the turn: {turn.error}', code='MALFORMED_TOOL_CALL')
            calls, canonical = act.validate(assistant, tools, max_calls=budget.max_parallel_calls)
        except act.AgentCallError as error:
            messages.append(assistant)
            if finalizing:
                termination = 'no_forced_final'
                break
            exchange = act.error_exchange(assistant, error)
            messages[-1] = exchange['assistant']
            pending = exchange['observations']
            agent_errors += 1
            repeats = repeats + 1 if exchange['fingerprint'] == last_error else 1
            last_error = exchange['fingerprint']
            records.append({'turn': model_calls - 1, 'agent_error': exchange['payload']['error_code'],
                            'message': str(error)})
            if repeats >= budget.repeated_invalid:
                termination = 'repeated_invalid_call'
            elif agent_errors >= budget.agent_errors:
                termination = 'agent_error_budget'
            continue
        messages.append(assistant)
        if not calls:
            final = str(assistant.get('content') or '').strip()
            termination = ('forced_final' if finalizing else 'natural_final') if final else 'empty_final'
            break
        if finalizing:
            termination = 'no_forced_final'
            break
        last_error, repeats = None, 0
        for call, action in zip(calls, canonical):
            if tool_calls >= budget.tool_calls:
                pending.append({'role': 'tool', 'tool_call_id': call.call_id, 'name': call.name,
                                'content': json.dumps({'valid': False, 'source_refs': [],
                                                       'content': contract.NOT_EXECUTED})})
                records.append({'turn': model_calls - 1, 'tool': call.name, 'arguments': call.arguments,
                                'executed': False})
                continue
            try:
                result = await asyncio.to_thread(tools_session.execute, action)
            except EnvironmentFailure as exc:
                records.append({'turn': model_calls - 1, 'tool': call.name, 'arguments': call.arguments,
                                'environment_error': str(exc)[:500]})
                termination = ENVIRONMENT_FAILURE
                break
            tool_calls += 1
            executed.append(json.dumps(action, sort_keys=True))
            records.append({'turn': model_calls - 1, 'tool': call.name, 'arguments': call.arguments,
                            'observation': result.observation, 'source_refs': list(result.source_refs),
                            'valid': result.valid, 'executed': True})
            pending.append(_tool_message(call, result))
        if termination is None and act.repeated_cycle(executed) is not None:
            termination = 'repeated_action'
        if termination is not None:
            messages += pending

    return {'task': task, 'termination': termination, 'forced_final': finalizing if termination == 'forced_final'
            else None, 'final_report': final, 'messages': messages, 'records': records,
            'model_calls': model_calls, 'tool_calls': tool_calls, 'agent_errors': agent_errors,
            'budget': budget.as_dict()}
