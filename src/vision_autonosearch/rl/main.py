"""Launch GRPO / GRPO+ECCR training.

    python -m vision_autonosearch.rl.main --config configs/vas_9b_32gpu.yaml [dotted.key=value ...]

The YAML holds veRL overrides plus a `vas:` section (Settings). Data must already be prepared with
`python -m vision_autonosearch.rl.data`, which fixes the stream, dev steps and save steps in plan.json.
"""
import argparse
import json
from pathlib import Path

from vision_autonosearch.rl.settings import ENV, Settings

# Settings the paper's recipe depends on; launching with anything else is refused.
CONTRACT = {
    'algorithm.adv_estimator': 'grpo',
    'algorithm.norm_adv_by_std_in_grpo': False,
    'algorithm.use_kl_in_reward': False,
    'actor_rollout_ref.actor.use_kl_loss': True,
    'actor_rollout_ref.actor.loss_agg_mode': 'token-mean',
    'actor_rollout_ref.actor.ppo_epochs': 1,
    'actor_rollout_ref.rollout.n': 8,
    'data.apply_chat_template_kwargs.enable_thinking': True,
    'data.shuffle': False,
    'trainer.total_epochs': 1,
    'trainer.use_v1': False,
}


def build(config_path, overrides=()):
    import verl.trainer
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    user = OmegaConf.merge(OmegaConf.load(config_path), OmegaConf.from_dotlist(list(overrides)))
    vas = OmegaConf.to_container(user.pop('vas'), resolve=True)
    with initialize_config_dir(config_dir=str(Path(verl.trainer.__file__).parent / 'config'), version_base=None):
        cfg = compose(config_name='ppo_trainer')
    OmegaConf.set_struct(cfg, False)
    cfg = OmegaConf.merge(cfg, user)

    run = Path(vas['run_dir']).resolve()
    plan = json.loads((run / 'plan.json').read_text())
    settings = Settings(**dict(vas, run_dir=str(run), dev_steps=plan['dev_steps']))
    budget = settings.budget_obj()
    from vision_autonosearch.rl import dataset
    agent_yaml = run / 'agent_loop.yaml'
    agent_yaml.write_text('- name: vas\n  _target_: vision_autonosearch.rl.agent_loop.VASAgentLoop\n')
    per_task = plan['batch_inputs'] // 2
    set_ = {
        'data.train_files': str(run / 'train.jsonl'),
        # veRL builds a validation loader even when it never validates; without a dev split it reads the
        # training stream and test_freq stays -1.
        'data.val_files': str(run / ('dev.jsonl' if plan['dev_ids'] else 'train.jsonl')),
        'data.train_batch_size': plan['batch_inputs'],
        'data.val_batch_size': len(plan['dev_ids']) or plan['batch_inputs'],
        'data.custom_cls.path': dataset.__file__,
        'data.custom_cls.name': 'VASDataset',
        'data.max_prompt_length': budget.prompt_tokens,
        'data.max_response_length': budget.continuation_tokens,
        'actor_rollout_ref.rollout.max_model_len': budget.context_tokens,
        'actor_rollout_ref.rollout.multi_turn.max_assistant_turns': budget.model_calls,
        'actor_rollout_ref.rollout.agent.default_agent_loop': 'vas',
        'actor_rollout_ref.rollout.agent.agent_loop_config_path': str(agent_yaml),
        'trainer.total_training_steps': plan['rollout_steps'],
        'trainer.save_freq': plan['save_steps'][0],
        'trainer.test_freq': plan['dev_steps'][0] if plan['dev_steps'] else -1,
        'trainer.default_local_dir': str(run / 'checkpoints'),
        'ray_kwargs.ray_init.runtime_env.env_vars.' + ENV: str(settings.write()),
    }
    for key, value in set_.items():
        OmegaConf.update(cfg, key, value, force_add=True)
    for key, value in CONTRACT.items():
        if OmegaConf.select(cfg, key) != value:
            raise ValueError(f'{key} must be {value!r} for this recipe')
    if per_task < 1 or plan['batch_inputs'] % cfg.actor_rollout_ref.actor.ppo_mini_batch_size:
        raise ValueError('ppo_mini_batch_size must divide the rollout batch')
    if cfg.trainer.resume_mode == 'disable':
        existing = [
            name for name in ('checkpoints', 'score-traces', 'dev-results')
            if (run / name).exists() and any((run / name).iterdir())
        ]
        if existing:
            raise RuntimeError(
                f'{run} already has training outputs ({", ".join(existing)}) while trainer.resume_mode=disable; '
                'use a new run_dir or enable resume_mode'
            )
    return cfg, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--print-config', action='store_true', help='print the resolved config and exit')
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_args()
    cfg, settings = build(args.config, args.overrides)
    if args.print_config:
        from omegaconf import OmegaConf
        print(OmegaConf.to_yaml(cfg))
        return
    from verl.trainer.main_ppo import run_ppo
    from vision_autonosearch.rl.trainer import VASTaskRunner
    run_ppo(cfg, task_runner_class=VASTaskRunner)


if __name__ == '__main__':
    main()
