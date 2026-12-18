"""veRL agent loop: one harness episode on the rollout engine, then its rubric score S.

The loop is a thin adapter. `TokenPolicySession` is the harness's policy backend on veRL's server manager;
`harness.episode.run_episode` decides everything else, exactly as in evaluation.

Token provenance: the response is the exact sequence of engine-sampled IDs and template-serialized
messages (tool results, error observations, the finalize notice). Sampled tokens have loss mask 1, except
end-of-thinking tokens forced by the thinking budget; serialized tokens have mask 0 and log-prob 0.
Nothing is re-rendered or re-tokenized after sampling.

S needs only this trajectory, so it is computed here. P needs the whole group and is computed by the
trainer before the update. An environment failure leaves the trajectory unscored (S = None); its tokens are
kept for inspection but fully masked, and the trainer drops the whole image group.
"""
import asyncio
import json
import math
from pathlib import Path
import time
import uuid
import weakref

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput

from vision_autonosearch.env.base import EnvironmentFailure
from vision_autonosearch.harness import contract
from vision_autonosearch.harness.episode import run_episode
from vision_autonosearch.harness.policy import PolicySession
from vision_autonosearch.harness.types import ENVIRONMENT_FAILURE, AssistantTurn
from vision_autonosearch.reward import scoring
from vision_autonosearch.rl import qwen_codec, settings
from vision_autonosearch.rl.thinking_mask import replay_mask, thinking_boundaries

_gates = weakref.WeakKeyDictionary()


def _gate(limit):
    loop = asyncio.get_running_loop()
    if loop not in _gates:
        _gates[loop] = asyncio.Semaphore(limit)
    return _gates[loop]


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


class IntegrityError(RuntimeError):
    """A token/log-prob/budget inconsistency. Never converted into a dropped trajectory."""


class TokenPolicySession(PolicySession):
    """Harness policy backend on the veRL rollout engine; keeps ids, loss mask and log-probs."""

    def __init__(self, loop, prompt_ids, images, tools, budget, sampling_params):
        self.loop, self.budget, self.tools, self.images = loop, budget, tools, images
        self.sampling_params = sampling_params
        self.processor = loop.processor if loop.processor is not None else loop.tokenizer
        self.family = qwen_codec.template_family(self.processor)
        self.prefill = qwen_codec.generation_prefill(self.processor, **loop.apply_chat_template_kwargs)
        self.think = thinking_boundaries(loop.tokenizer) if budget.thinking_tokens is not None else None
        self.prompt, self.ids = list(prompt_ids), list(prompt_ids)
        self.mask, self.logprobs, self.lengths = [], [], []
        self.request_id = uuid.uuid4().hex
        self.seconds = 0.0
        self._cached = None

    @property
    def response(self):
        return self.ids[len(self.prompt):]

    def remaining(self):
        return self.budget.continuation_tokens - len(self.mask)

    def _continuation(self, messages):
        """Template-serialized token IDs of messages appended after the sampled tokens (cached once)."""
        key = json.dumps(messages, sort_keys=True, ensure_ascii=False)
        if self._cached is None or self._cached[0] != key:
            self._cached = (key, qwen_codec.continuation_ids(self.processor, messages,
                                                             **self.loop.apply_chat_template_kwargs))
        return self._cached[1]

    def context_used(self, pending=()):
        # The response is capped at budget.continuation_tokens (veRL's fixed response length) whatever the
        # prompt's actual length, so the prompt counts at its full budget: the harness then sees exactly the
        # room this session has left.
        return self.budget.context_tokens - self.remaining() \
            + (len(self._continuation(list(pending))) if pending else 0)

    def output_used(self):
        return sum(self.lengths)

    async def generate(self, new_messages, messages):
        tokenizer = self.loop.tokenizer
        if new_messages:
            continuation = list(self._continuation(list(new_messages)))
            if len(continuation) >= self.remaining():
                return AssistantTurn(None, finish='length')
            self.ids += continuation
            self.mask += [0] * len(continuation)
            self.logprobs += [0.0] * len(continuation)
        params = dict(self.sampling_params, max_tokens=min(self.budget.per_turn_tokens, self.remaining()))
        if self.budget.thinking_tokens is not None:
            params['thinking_token_budget'] = self.budget.thinking_tokens
        started = time.monotonic()
        output = await self.loop.server_manager.generate(request_id=self.request_id, prompt_ids=list(self.ids),
                                                         sampling_params=params, image_data=self.images)
        self.seconds += time.monotonic() - started
        generated = list(output.token_ids)
        if not generated or len(generated) > self.remaining() or output.stop_reason == 'aborted':
            raise IntegrityError('Engine returned an empty, over-budget or aborted turn')
        if output.log_probs is None or len(output.log_probs) != len(generated) \
                or not all(math.isfinite(x) for x in output.log_probs):
            raise IntegrityError('Missing or non-finite rollout log probabilities')
        if self.budget.thinking_tokens is not None:
            try:
                turn_mask, _ = replay_mask(self.ids, generated, *self.think, self.budget.thinking_tokens)
            except AssertionError as exc:
                raise IntegrityError(str(exc)) from exc
        else:
            turn_mask = [1] * len(generated)
        self.ids += generated
        self.mask += turn_mask
        self.logprobs += list(output.log_probs)
        self.lengths.append(len(generated))
        text = tokenizer.decode(generated, skip_special_tokens=False)
        if generated[-1] != tokenizer.eos_token_id:  # stopped by length, not EOS
            return AssistantTurn({'role': 'assistant', 'content': text}, finish='length')
        try:
            return AssistantTurn(qwen_codec.decode_turn(text, family=self.family, tools=self.tools,
                                                        prefill=self.prefill))
        except (ValueError, KeyError, TypeError) as exc:
            return AssistantTurn({'role': 'assistant', 'content': text}, error=str(exc))


class VASAgentLoop(AgentLoopBase):

    async def run(self, sampling_params, **kwargs):
        s = settings.load()
        async with _gate(s.rollouts_per_worker):
            return await self._run(s, sampling_params, **kwargs)

    def _check_prompt(self, messages, info, item):
        # The actor sees exactly the public contract: no rubric, reference or answer.
        expected = contract.initial_messages(item['task'], item['image'], item.get('question'))
        if info['task'] != item['task'] or list(messages) != expected:
            raise IntegrityError(f'Actor prompt for {info["sample_id"]} differs from the public contract')
        if self.apply_chat_template_kwargs.get('enable_thinking') is not True:
            raise IntegrityError('The actor runs with thinking enabled')

    async def _run(self, s, sampling_params, **kwargs):
        budget = s.budget_obj()
        info = kwargs['extra_info']
        item = json.loads(Path(info['private_path']).read_text(encoding='utf-8'))
        folder = s.run / 'trajectories' / info['phase'] / info['sample_id'] / uuid.uuid4().hex
        messages = list(kwargs['raw_prompt'])
        self._check_prompt(messages, info, item)
        mm = await self.process_vision_info(messages)
        tools = contract.tools()
        prompt = await self.apply_chat_template(messages, tools=tools, images=mm.get('images'))
        if len(prompt) > budget.prompt_tokens:
            raise IntegrityError('Prompt over budget; never silently truncated')
        if self.rollout_config.response_length != budget.continuation_tokens:
            raise IntegrityError('rollout.response_length must equal the budget continuation tokens')

        policy = TokenPolicySession(self, prompt, mm.get('images'), tools, budget, sampling_params)
        timing = {'tool_calls': 0.0, 'compute_score': 0.0}
        tools_session = None
        try:
            tools_session = await asyncio.to_thread(settings.environment().open, item['image'],
                                                    str(folder / 'tool_work'))
            started = time.monotonic()
            episode = await run_episode(policy, tools_session, budget, messages, task=item['task'], tools=tools)
            timing['tool_calls'] = time.monotonic() - started - policy.seconds
        except EnvironmentFailure as exc:  # the session could not even be opened
            episode = {'task': item['task'], 'termination': ENVIRONMENT_FAILURE, 'final_report': '',
                       'messages': messages, 'records': [{'environment_error': str(exc)[:500]}]}
        finally:
            if tools_session is not None:
                try:
                    await asyncio.to_thread(tools_session.close)
                except EnvironmentFailure as exc:  # a close error cannot invalidate observed tokens
                    _write(folder / 'cleanup-error.json', {'error': str(exc)})
        episode.update(sample_id=info['sample_id'], phase=info['phase'], generation_lengths=policy.lengths)
        _write(folder / 'episode.json', episode)

        response, mask, logprobs = policy.response, policy.mask, policy.logprobs
        if episode['termination'] == ENVIRONMENT_FAILURE:
            score = {'S': None, 'status': ENVIRONMENT_FAILURE}
            if not response:  # a zero-loss placeholder token, not an actor token
                response = [self.tokenizer.eos_token_id]
            mask, logprobs = [0] * len(response), [0.0] * len(response)
        else:
            started = time.monotonic()
            client = settings.judge_client()
            if item['task'] == 'vai':
                score = await asyncio.to_thread(scoring.score_vai, client, item['image'], episode, item)
            else:
                score = await asyncio.to_thread(scoring.score_vqa, client, item['image'], episode,
                                                item['question'], item['answer'])
            timing['compute_score'] = time.monotonic() - started
        _write(folder / 'score.json', score)
        S = score['S']
        return AgentLoopOutput(
            prompt_ids=list(prompt), response_ids=response, response_mask=mask, response_logprobs=logprobs,
            multi_modal_data=mm, reward_score=0.0 if S is None else float(S), num_turns=len(policy.lengths),
            metrics=dict(timing, generate_sequences=policy.seconds), mm_processor_kwargs=self.mm_processor_kwargs,
            extra_fields={'trajectory_path': str(folder), 'sample_id': info['sample_id'], 'task': item['task'],
                          'core_score': math.nan if S is None else float(S),
                          'eligible': bool(score.get('eligible', True)),
                          'reward_extra_info': {'core_score': S}})
