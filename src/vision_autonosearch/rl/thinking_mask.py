"""The loss mask for vLLM's thinking-token budget.

When a turn's thinking reaches its budget, vLLM forces the end-of-thinking token. That token was chosen by
the sampler, not the policy, so it gets loss mask 0. The mask is recovered by replaying vLLM's own
thinking-budget state machine over the exact prompt and generated IDs; nothing is inferred from text.
"""
from types import SimpleNamespace


def _holder(start_ids, end_ids, prompt, budget):
    import torch
    from vllm.v1.sample.thinking_budget_state import ThinkingBudgetStateHolder
    holder = ThinkingBudgetStateHolder(SimpleNamespace(reasoning_start_token_ids=start_ids,
                                                       reasoning_end_token_ids=end_ids), 1, 0,
                                       torch.device('cpu'), False)
    holder._state[0] = holder._init_state_entry(list(prompt), budget)
    return holder


def replay_mask(prompt, generated, start_ids, end_ids, budget):
    """(mask, forced): mask[k] = 0 where vLLM forced generated[k], else 1.

    Replays the pinned scheduler's state before each token. Speculative decoding must be off. The boundary
    lookup is made incremental (the audit prefix only grows); state transitions are vLLM's own."""
    if not (len(start_ids) == len(end_ids) == 1 and start_ids != end_ids):
        raise ValueError('Expected single-token thinking boundaries')
    holder = _holder(start_ids, end_ids, prompt, budget)
    prefix, cursors = [], {}
    original = holder._find_last_sequence_index

    def find_last(tokens, boundary):
        if tokens is not prefix or len(boundary) != 1:
            return original(tokens, boundary)
        key = boundary[0]
        scanned, last = cursors.get(key, (0, -1))
        for index in range(scanned, len(tokens)):
            if tokens[index] == key:
                last = index
        cursors[key] = (len(tokens), last)
        return last

    holder._find_last_sequence_index = find_last
    mask, forced = [], []
    for index, token in enumerate(generated):
        holder.update_state([prefix], None)
        state = holder._state[0]
        controlled = bool(state['in_end'] and not state['bonus_token_forced'] and 0 in state['force_index']
                          and state['end_count'] < len(end_ids))
        if controlled:
            if token != end_ids[state['end_count']]:
                raise AssertionError('Thinking budget engine mismatch')
            forced.append(index)
        mask.append(0 if controlled else 1)
        prefix.append(token)
    return mask, forced


def thinking_boundaries(tokenizer):
    """Single-token IDs of <think> and </think> for the actor's tokenizer."""
    start = tokenizer.encode('<think>', add_special_tokens=False)
    end = tokenizer.encode('</think>', add_special_tokens=False)
    if len(start) != 1 or len(end) != 1:
        raise ValueError('The thinking budget needs single-token <think> boundaries')
    return start, end
