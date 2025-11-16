"""
Grading Environment - Entry point for Prime Intellect verifiers.

This module registers the GradingEnv environment so it can be loaded
by the verifiers library using: prime env eval grading_env
"""

from src.environments.grading_env import load_environment

__all__ = ["load_environment"]
