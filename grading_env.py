"""
Top-level wrapper for grading environment.
This allows verifiers to import it directly as 'grading_env'.
"""

from src.environments.grading_env import GradingEnv, load_environment

__all__ = ["GradingEnv", "load_environment"]
