"""K-shot baselines of ver1 (ReAct, Reflexion, EvoTest, AWM, JitRL) on the ver1 infrastructure.

Every baseline uses the same environment wrappers (boost/envs), task plans, seeds, demonstrations D (the first K of the
group's pool, as ver1's fewshot arm), hidden evaluator and vLLM server as ver1, and solves each test task once.
See docs/BASELINES.md.
"""
