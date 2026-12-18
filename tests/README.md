# Tests

`pytest` from the repository root. No GPU, model or network is needed: policies, tools and judges are
scripted. `test_evidence.py` and `test_scoring.py` cover the reward, `test_harness.py` the episode rules,
`test_env.py` the search environment and the HTTP service, `test_rl_pure.py` the GPU-free parts of the RL
stack, and `test_eval.py` an end-to-end evaluation run.
