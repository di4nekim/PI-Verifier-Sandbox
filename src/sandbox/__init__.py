"""
Sandbox abstraction layer for executing code in isolated environments.

Provides a unified interface for both Prime Intellect Cloud sandboxes and local Docker containers.
"""

from .provider import SandboxProvider
from .prime_provider import PrimeIntellectProvider
from .docker_provider import LocalDockerProvider
from .factory import create_sandbox_provider

__all__ = [
    "SandboxProvider",
    "PrimeIntellectProvider",
    "LocalDockerProvider",
    "create_sandbox_provider",
]
