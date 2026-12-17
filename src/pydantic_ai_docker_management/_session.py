"""Docker resources owned by one ordinary, in-process agent run."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from secrets import token_hex
from typing import Any

import anyio

from ._cli import DockerCLI, DockerError, DockerTimeoutError, ExecResult

LABEL = "io.pydantic-ai-docker-management.run"
ID = re.compile(r"[0-9a-f]{64}")
STATE = "{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}} {{.State.ExitCode}}"


@dataclass(frozen=True)
class Service:
    """An operator-selected local image. The original CMD and ENTRYPOINT are preserved."""

    image: str
    memory_mb: int = 256
    cpus: float = 1.0
    pids: int = 128

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9:@/._-]{0,511}", self.image):
            raise ValueError("Invalid Docker image reference")
        if not 0.01 <= self.cpus <= 1024:
            raise ValueError("Invalid CPU limit")
        if type(self.memory_mb) is not int or self.memory_mb < 6:
            raise ValueError("Set memory_mb to at least 6")
        if type(self.pids) is not int or self.pids < 1:
            raise ValueError("Set a positive PID limit")


class Session:
    """Only generated handles reach the model. Docker operations use immutable IDs."""

    def __init__(self, docker: DockerCLI, network: str | None) -> None:
        self.docker = docker
        self.scope = token_hex(16)
        self.label = f"{LABEL}={self.scope}"
        self.primary = network
        self.networks: dict[str, str] = {}
        self.containers: dict[str, str] = {}
        self.lock = asyncio.Lock()
        self.closed = False

    def owned(self, handle: str) -> str:
        if handle not in self.containers:
            raise DockerError("Unknown container. Use docker_list_containers for this run.")
        return self.containers[handle]

    async def _create(self, kind: str, *options: str) -> str:
        registry = self.containers if kind == "container" else self.networks
        name = f"pai-{kind[0]}-{token_hex(10)}"
        args = ["--name", name, *options] if kind == "container" else [*options, name]
        try:
            identity = (await self.docker.run(kind, "create", "--label", self.label, *args)).strip()
            if not ID.fullmatch(identity):
                raise DockerError("Docker did not return a full resource ID")
            registry[name] = identity
        except BaseException as error:
            # The daemon can have accepted create before the client saw the ID.
            # A matching name alone is never sufficient authority for cleanup.
            with anyio.CancelScope(shield=True):
                try:
                    found = await self.docker.run(
                        kind,
                        "ls",
                        *(["--all"] if kind == "container" else []),
                        "--quiet",
                        "--no-trunc",
                        "--filter",
                        f"label={self.label}",
                        "--filter",
                        f"name={name}",
                    )
                    if ID.fullmatch(found.strip()):
                        registry[name] = found.strip()
                except DockerError:
                    error.add_note(f"Check Docker for resources with label {self.label}")
            raise
        return name

    async def create_network(self, maximum: int) -> str:
        if len(self.networks) >= maximum:
            raise DockerError("Network limit reached")
        name = await self._create("network", "--internal")
        if self.primary is None:
            self.primary = name
        return name

    async def create(self, spec: Service, max_containers: int, max_networks: int) -> dict[str, str]:
        if len(self.containers) >= max_containers:
            raise DockerError("Container limit reached. Remove an unused container first.")
        network = self.primary or await self.create_network(max_networks)
        name = await self._create(
            "container",
            "--pull=never",
            "--network",
            self.networks.get(network, network),
            "--memory",
            f"{spec.memory_mb}m",
            "--cpus",
            str(spec.cpus),
            "--pids-limit",
            str(spec.pids),
            "--security-opt",
            "no-new-privileges",
            spec.image,
        )
        try:
            await self.docker.run("start", self.owned(name))
        except BaseException as error:
            with anyio.CancelScope(shield=True):
                try:
                    await self.remove(name)
                except DockerError:
                    error.add_note("Failed to roll back start. Cleanup will retry.")
            raise
        return {"container": name, "network": network}

    async def remove(self, name: str) -> None:
        await self.docker.run("rm", "--force", "--volumes", self.owned(name))
        del self.containers[name]

    async def connect(self, name: str, network: str) -> None:
        if network not in self.networks:
            raise DockerError("Choose a network created in this run")
        await self.docker.run("network", "connect", self.networks[network], self.owned(name))

    async def inspect(self, name: str) -> dict[str, Any]:
        value = await self.docker.run("container", "inspect", "--format", STATE, self.owned(name))
        try:
            status, health, code = value.split()
            return {"status": status, "health": health, "exit_code": int(code)}
        except ValueError:
            raise DockerError("Invalid container state returned by Docker") from None

    async def wait(self, name: str, timeout: float) -> dict[str, Any]:
        try:
            async with asyncio.timeout(timeout):
                while True:
                    state = await self.inspect(name)
                    if state["status"] != "running":
                        raise DockerError("Container is not running")
                    if state["health"] == "none":
                        raise DockerError("Image has no HEALTHCHECK. Running does not imply ready.")
                    if state["health"] == "healthy":
                        return state
                    if state["health"] != "starting":
                        raise DockerError("Container is unhealthy")
                    await asyncio.sleep(0.25)
        except TimeoutError:
            raise DockerError("Health check timed out") from None

    async def execute(self, name: str, argv: list[str], timeout: float, limit: int) -> ExecResult:
        identity = self.owned(name)
        if not argv or not argv[0] or len(argv) > 128 or any("\x00" in arg for arg in argv):
            raise DockerError("Supply 1 to 128 arguments without NUL bytes")
        if sum(len(arg.encode()) + 1 for arg in argv) > 32768:
            raise DockerError("Command exceeds 32 KiB")
        try:
            return await self.docker.execute(identity, argv, timeout=timeout, limit=limit)
        except (DockerTimeoutError, asyncio.CancelledError) as error:
            # Killing docker exec locally does not stop its command inside a container.
            with anyio.CancelScope(shield=True):
                try:
                    await self.remove(name)
                except DockerError:
                    error.add_note(f"Check Docker for resources with label {self.label}")
            raise

    async def close(self) -> None:
        async with self.lock:
            self.closed = True
            failures = []
            for name in list(self.containers):
                try:
                    await self.remove(name)
                except DockerError as error:
                    failures.append(error)
            for name, identity in list(self.networks.items()):
                try:
                    await self.docker.run("network", "rm", identity)
                    del self.networks[name]
                except DockerError as error:
                    failures.append(error)
            if failures:
                raise DockerError(
                    f"Cleanup incomplete. Inspect Docker label {self.label}"
                ) from failures[0]
