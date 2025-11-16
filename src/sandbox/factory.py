"""Factory for creating sandbox providers based on configuration."""

import os
from typing import Optional
from .provider import SandboxProvider
from .prime_provider import PrimeIntellectProvider
from .docker_provider import LocalDockerProvider


def create_sandbox_provider(
    provider_type: Optional[str] = None,
    image: str = "python:3.11-slim",
    timeout: int = 300,
) -> SandboxProvider:
    """
    Create a sandbox provider based on configuration.

    Provider selection priority:
    1. Explicit provider_type argument
    2. SANDBOX_PROVIDER environment variable
    3. Default to 'local' (Docker)

    Args:
        provider_type: Provider type ('prime' or 'local'). If None, reads from env.
        image: Docker image to use for sandboxes
        timeout: Command execution timeout in seconds

    Returns:
        SandboxProvider: Configured sandbox provider instance

    Raises:
        ValueError: If provider_type is invalid

    Environment Variables:
        SANDBOX_PROVIDER: Set to 'prime' or 'local' to select backend

    Examples:
        # Use environment variable
        export SANDBOX_PROVIDER=prime
        provider = create_sandbox_provider()

        # Explicit selection
        provider = create_sandbox_provider(provider_type='local')

        # With custom configuration
        provider = create_sandbox_provider(
            provider_type='local',
            image='python:3.10',
            timeout=600
        )
    """
    # Determine provider type
    if provider_type is None:
        provider_type = os.getenv("SANDBOX_PROVIDER", "local").lower()

    provider_type = provider_type.lower()

    # Create appropriate provider
    if provider_type == "prime":
        return PrimeIntellectProvider(image=image, timeout=timeout)
    elif provider_type == "local":
        return LocalDockerProvider(image=image, timeout=timeout)
    else:
        raise ValueError(
            f"Invalid provider type: {provider_type}. "
            f"Must be 'prime' or 'local'."
        )
