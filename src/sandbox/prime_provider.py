"""Prime Intellect Cloud sandbox provider implementation."""

import asyncio
import uuid
from typing import Optional
from .provider import SandboxProvider


class PrimeIntellectProvider(SandboxProvider):
    """
    Sandbox provider using Prime Intellect's cloud sandboxes.

    Uses the prime-sandboxes SDK for managed cloud execution,
    enabling rapid prototyping and demonstration.
    """

    def __init__(self, image: str = "python:3.11-slim", timeout: int = 300):
        """
        Initialize Prime Intellect provider.

        Args:
            image: Docker image to use for sandboxes
            timeout: Command execution timeout in seconds
        """
        try:
            from prime_sandboxes import AsyncSandboxClient, CreateSandboxRequest
            self.AsyncSandboxClient = AsyncSandboxClient
            self.CreateSandboxRequest = CreateSandboxRequest
        except ImportError:
            raise ImportError(
                "prime-sandboxes is required for Prime Intellect provider. "
                "Install with: pip install prime-sandboxes"
            )

        self.image = image
        self.timeout = timeout
        self._client: Optional[AsyncSandboxClient] = None
        self._sandboxes: dict[str, str] = {}  # Maps our IDs to Prime sandbox IDs

    async def _get_client(self):
        """Lazy initialize async client."""
        if self._client is None:
            self._client = self.AsyncSandboxClient()
        return self._client

    async def create(self) -> str:
        """Create a new Prime Intellect cloud sandbox."""
        client = await self._get_client()

        # Generate unique name for sandbox
        sandbox_name = f"grading-env-{uuid.uuid4().hex[:8]}"

        # Create sandbox request
        request = self.CreateSandboxRequest(
            name=sandbox_name,
            docker_image=self.image,
            cpu_cores=1,
            memory_gb=2,
            disk_size_gb=5,
            timeout_minutes=self.timeout // 60,
        )

        # Create sandbox
        sandbox = await client.create(request)

        # Wait for sandbox to be running
        await client.wait_for_creation(sandbox.id, max_attempts=60)

        # Store mapping
        local_id = str(uuid.uuid4())
        self._sandboxes[local_id] = sandbox.id

        return local_id

    async def execute(self, sandbox_id: str, command: str) -> str:
        """Execute a command in the Prime Intellect sandbox."""
        if sandbox_id not in self._sandboxes:
            raise ValueError(f"Sandbox {sandbox_id} not found")

        client = await self._get_client()
        prime_sandbox_id = self._sandboxes[sandbox_id]

        # Execute command
        response = await client.execute_command(
            sandbox_id=prime_sandbox_id,
            command=command,
            timeout=self.timeout,
        )

        # Combine stdout and stderr
        output = ""
        if response.stdout:
            output += response.stdout
        if response.stderr:
            output += response.stderr

        return output

    async def write_file(self, sandbox_id: str, path: str, content: str) -> None:
        """Write a file to the Prime Intellect sandbox."""
        if sandbox_id not in self._sandboxes:
            raise ValueError(f"Sandbox {sandbox_id} not found")

        client = await self._get_client()
        prime_sandbox_id = self._sandboxes[sandbox_id]

        # Upload file content as bytes
        content_bytes = content.encode('utf-8')
        await client.upload_bytes(
            sandbox_id=prime_sandbox_id,
            file_path=path,
            file_bytes=content_bytes,
            filename=path.split('/')[-1],
            timeout=self.timeout,
        )

    async def read_file(self, sandbox_id: str, path: str) -> str:
        """Read a file from the Prime Intellect sandbox."""
        if sandbox_id not in self._sandboxes:
            raise ValueError(f"Sandbox {sandbox_id} not found")

        client = await self._get_client()
        prime_sandbox_id = self._sandboxes[sandbox_id]

        # Use cat command to read file
        response = await client.execute_command(
            sandbox_id=prime_sandbox_id,
            command=f"cat {path}",
            timeout=self.timeout,
        )

        if response.exit_code != 0:
            raise FileNotFoundError(f"File not found or error reading: {path}")

        return response.stdout

    async def cleanup(self, sandbox_id: str) -> None:
        """Clean up the Prime Intellect sandbox."""
        if sandbox_id not in self._sandboxes:
            return  # Already cleaned up or never existed

        client = await self._get_client()
        prime_sandbox_id = self._sandboxes[sandbox_id]

        try:
            await client.delete(prime_sandbox_id)
        except Exception as e:
            print(f"Warning: Error deleting sandbox {prime_sandbox_id}: {e}")

        del self._sandboxes[sandbox_id]

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit - cleanup all sandboxes."""
        if self._client:
            await self._client.aclose()
