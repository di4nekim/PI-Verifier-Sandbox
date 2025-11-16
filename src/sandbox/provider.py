"""Abstract base class for sandbox providers."""

from abc import ABC, abstractmethod


class SandboxProvider(ABC):
    """
    Abstract interface for sandbox execution backends.

    Implementations must support both Prime Intellect Cloud sandboxes
    and local Docker containers, allowing transparent backend switching.
    """

    @abstractmethod
    async def create(self) -> str:
        """
        Create a new sandbox instance.

        Returns:
            str: Sandbox ID that can be used for subsequent operations
        """
        pass

    @abstractmethod
    async def execute(self, sandbox_id: str, command: str) -> str:
        """
        Execute a command in the specified sandbox.

        Args:
            sandbox_id: The sandbox identifier returned by create()
            command: Shell command to execute

        Returns:
            str: Command output (stdout + stderr)
        """
        pass

    @abstractmethod
    async def write_file(self, sandbox_id: str, path: str, content: str) -> None:
        """
        Write content to a file in the sandbox.

        Args:
            sandbox_id: The sandbox identifier
            path: File path within the sandbox
            content: File content to write
        """
        pass

    @abstractmethod
    async def read_file(self, sandbox_id: str, path: str) -> str:
        """
        Read a file from the sandbox.

        Args:
            sandbox_id: The sandbox identifier
            path: File path within the sandbox

        Returns:
            str: File content
        """
        pass

    @abstractmethod
    async def cleanup(self, sandbox_id: str) -> None:
        """
        Clean up and destroy the sandbox.

        Args:
            sandbox_id: The sandbox identifier to cleanup
        """
        pass
