"""What the policy sees: the system prompt, the three tool schemas and the first user message.

VAI and VQA share the system prompt and the tools; they differ only in the user message. A VQA question is
itself an information-need hint, so it is never shown for VAI. Rubrics, references and answers never enter
the policy's messages.
"""
from copy import deepcopy
from importlib import resources
import json


def _asset(name):
    return resources.files('vision_autonosearch').joinpath('assets', name).read_text(encoding='utf-8')


SYSTEM_PROMPT = _asset('system_prompt.txt')
VAI_INSTRUCTION = _asset('vai_instruction.txt')
VQA_TEMPLATE = _asset('vqa_template.txt')
TOOLS = json.loads(_asset('tools.json'))
TASKS = ('vai', 'vqa')
MAX_PIXELS = 262144            # image resolution cap given to the Qwen processor

# The notice that starts a forced final turn. The model may say what stays unresolved, so the notice never
# pushes it to invent an answer.
FINALIZE_REASONS = {
    'tool_calls': 'the tool-call budget is used up',
    'model_calls': 'the model-call budget is nearly used up',
    'context': 'the context window is nearly full',
    'output_tokens': 'the generation budget is nearly used up',
}
FINALIZE_NOTICE = ('Budget notice: {reason}. Do not call any more tools. Using only the evidence '
                   'already gathered, write your final answer now as one complete '
                   '<response>...</response>. If the evidence is insufficient, say what remains '
                   'unresolved.')
NOT_EXECUTED = 'Not executed: the tool-call budget is used up.'


def tools():
    return deepcopy(TOOLS)


def tool_names():
    return {t['function']['name'] for t in TOOLS}


def user_text(task, question=None):
    if task == 'vai':
        if question is not None:
            raise ValueError('VAI never receives a question')
        return VAI_INSTRUCTION
    if task == 'vqa':
        if not isinstance(question, str) or not question.strip():
            raise ValueError('VQA needs the original question')
        return VQA_TEMPLATE.format(question=question)
    raise ValueError(f'Unknown task {task!r}')


def initial_messages(task, image, question=None):
    """System prompt, then one user turn with the image and the instruction or the wrapped question."""
    return [{'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': [{'type': 'image', 'image': str(image), 'max_pixels': MAX_PIXELS},
                                         {'type': 'text', 'text': user_text(task, question)}]}]


def finalize_notice(reason):
    return {'role': 'user', 'content': FINALIZE_NOTICE.format(reason=FINALIZE_REASONS[reason])}
