"""Local Docker sandbox provider implementation."""

import asyncio
import tempfile
import os
from pathlib import Path
from typing import Optional
from .provider import SandboxProvider


class LocalDockerProvider(SandboxProvider):
    """
    Sandbox provider using local Docker containers.

    Uses local Docker for self-hosted execution, allowing customers
    to run training on their own infrastructure without code changes.
    """

    def __init__(self, image: str = "python:3.11-slim", timeout: int = 300):
        """
        Initialize local Docker provider.

        Args:
            image: Docker image to use for containers
            timeout: Command execution timeout in seconds
        """
        try:
            import docker
            self.docker = docker
        except ImportError:
            raise ImportError(
                "docker is required for local Docker provider. "
                "Install with: pip install docker"
            )

        self.image = image
        self.timeout = timeout
        self._client = None
        self._containers: dict[str, any] = {}

    def _get_client(self):
        """Lazy initialize Docker client."""
        if self._client is None:
            self._client = self.docker.from_env()
        return self._client

    async def create(self) -> str:
        """Create a new local Docker container."""
        def _create():
            client = self._get_client()

            # Pull image if needed
            try:
                client.images.get(self.image)
            except self.docker.errors.ImageNotFound:
                print(f"Pulling Docker image: {self.image}")
                client.images.pull(self.image)

            # Create container with a persistent shell
            container = client.containers.run(
                self.image,
                command="sleep infinity",  # Keep container alive
                detach=True,
                remove=False,  # We'll remove manually in cleanup
            )

            return container.id

        loop = asyncio.get_event_loop()
        container_id = await loop.run_in_executor(None, _create)

        # Store container reference
        client = self._get_client()
        self._containers[container_id] = client.containers.get(container_id)

        return container_id

    async def execute(self, sandbox_id: str, command: str) -> str:
        """Execute a command in the Docker container."""
        if sandbox_id not in self._containers:
            raise ValueError(f"Container {sandbox_id} not found")

        container = self._containers[sandbox_id]

        def _exec():
            # Execute command and capture output
            exit_code, output = container.exec_run(
                cmd=["sh", "-c", command],
                stdout=True,
                stderr=True,
            )

            # Decode bytes to string
            if isinstance(output, bytes):
                output = output.decode('utf-8', errors='replace')

            return output

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _exec)

    async def write_file(self, sandbox_id: str, path: str, content: str) -> None:
        """Write a file to the Docker container."""
        if sandbox_id not in self._containers:
            raise ValueError(f"Container {sandbox_id} not found")

        container = self._containers[sandbox_id]

        def _write():
            # Write content to a temporary file
            with tempfile.NamedTemporaryFile(mode='w', delete=False) as tmp:
                tmp.write(content)
                tmp_path = tmp.name

            try:
                # Copy file into container
                with open(tmp_path, 'rb') as f:
                    # Create directory if needed
                    dir_path = os.path.dirname(path)
                    if dir_path:
                        container.exec_run(["sh", "-c", f"mkdir -p {dir_path}"])

                    # Use tar to copy file
                    import tarfile
                    import io

                    tar_stream = io.BytesIO()
                    tar = tarfile.TarFile(fileobj=tar_stream, mode='w')

                    # Add file to tar
                    tarinfo = tarfile.TarInfo(name=os.path.basename(path))
                    tarinfo.size = os.path.getsize(tmp_path)
                    with open(tmp_path, 'rb') as file_data:
                        tar.addfile(tarinfo, file_data)
                    tar.close()

                    tar_stream.seek(0)
                    container.put_archive(
                        os.path.dirname(path) or '/',
                        tar_stream.getvalue()
                    )
            finally:
                # Clean up temp file
                os.unlink(tmp_path)

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, _write)

    async def read_file(self, sandbox_id: str, path: str) -> str:
        """Read a file from the Docker container."""
        if sandbox_id not in self._containers:
            raise ValueError(f"Container {sandbox_id} not found")

        container = self._containers[sandbox_id]

        def _read():
            # Use cat command to read file
            exit_code, output = container.exec_run(
                cmd=["cat", path],
                stdout=True,
                stderr=True,
            )

            if exit_code != 0:
                raise FileNotFoundError(f"File not found: {path}")

            # Decode bytes to string
            if isinstance(output, bytes):
                output = output.decode('utf-8', errors='replace')

            return output

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _read)

    async def cleanup(self, sandbox_id: str) -> None:
        """Clean up the Docker container."""
        if sandbox_id not in self._containers:
            return  # Already cleaned up or never existed

        container = self._containers[sandbox_id]

        def _cleanup():
            try:
                container.stop(timeout=5)
                container.remove()
            except Exception as e:
                print(f"Warning: Error cleaning up container {sandbox_id}: {e}")

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, _cleanup)

        del self._containers[sandbox_id]
