"""
Entry point for essay grading environment.

This module is discovered by the verifiers framework when running:
    vf-eval essay_grading_env
"""

from src.environments.essay_grading_env import load_environment

__all__ = ["load_environment"]
