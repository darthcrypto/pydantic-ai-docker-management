"""Agent-facing tools and per-run lifecycle."""

from __future__ import annotations

import math
import re
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import anyio
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapRunHandler
from pydantic_ai.run import AgentRunResult
from pydantic_ai.toolsets import FunctionToolset

from ._cli import DockerCLI, DockerError
from ._session import Service, Session


@dataclass(kw_only=True)
class DockerManagement(AbstractCapability[Any]):
    """Request operator-approved services without replacing the agent's workspace.

    Use an explicit trusted Docker context. Only enable execution for containers
    in which the model may run arbitrary code. Each run owns its resources.
    """

    docker: DockerCLI
    services: Mapping[str, Service]
    network: str | None = None
    max_containers: int = 4
    max_networks: int = 2
    allow_exec: bool = False
    allow_logs: bool = False
    exec_timeout: float = 30.0
    health_timeout: float = 30.0
    output_bytes: int = 8192
    id: str | None = "docker_management"
    _session: Session | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.services or any(
            not re.fullmatch(r"[a-z][a-z0-9_-]{0,62}", k) or not isinstance(v, Service)
            for k, v in self.services.items()
        ):
            raise ValueError("Provide a nonempty mapping of simple names to Service objects")
        self.services = MappingProxyType(dict(self.services))
        if self.network is not None and (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.network)
            or self.network in {"host", "bridge", "none", "default"}
        ):
            raise ValueError("Provide a user-defined network name")
        for value in self.max_containers, self.max_networks, self.output_bytes:
            if type(value) is not int or value < 1:
                raise ValueError("Resource and output limits must be positive integers")
        for seconds in self.exec_timeout, self.health_timeout:
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("Deadlines must be finite and positive")
        if type(self.allow_exec) is not bool or type(self.allow_logs) is not bool:
            raise ValueError("Explicit boolean tool permissions required")

    @classmethod
    def get_serialization_name(cls) -> None:
        return None

    async def for_run(self, ctx: RunContext[Any]) -> DockerManagement:
        if ctx.durability.active:
            raise ValueError("DockerManagement requires an in-process, non-durable run")
        instance = replace(self)
        instance._session = Session(self.docker, self.network)
        return instance

    async def wrap_run(
        self, ctx: RunContext[Any], *, handler: WrapRunHandler
    ) -> AgentRunResult[Any]:
        assert self._session is not None
        failure = None
        try:
            return await handler()
        except BaseException as error:
            failure = error
            raise
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self._session.close()
                except DockerError as error:
                    if failure is None:
                        raise
                    failure.add_note(str(error))

    @asynccontextmanager
    async def _access(self, ctx: RunContext[Any]) -> AsyncIterator[Session]:
        session = self._session
        if session is None or ctx.workspace.read_only:
            raise ModelRetry("Docker operations require an active run with write permission")
        async with session.lock:
            if session.closed:
                raise ModelRetry("This Docker session has ended")
            try:
                yield session
            except DockerError as error:
                raise ModelRetry(str(error)) from error

    def get_toolset(self) -> FunctionToolset[Any]:
        tools = FunctionToolset[Any](sequential=True)
        choices = ", ".join(sorted(self.services))

        @tools.tool(
            description=f"Create and start an ephemeral service. Choose from {choices}. Returns a container handle and network. Removed at run end."
        )
        async def docker_create_container(ctx: RunContext[Any], service: str) -> dict[str, str]:
            async with self._access(ctx) as session:
                if service not in self.services:
                    raise ModelRetry(f"Choose an approved service from {choices}")
                return await session.create(
                    self.services[service], self.max_containers, self.max_networks
                )

        @tools.tool
        async def docker_list_containers(ctx: RunContext[Any]) -> list[str]:
            """List container handles for this run, including stopped containers."""
            async with self._access(ctx) as session:
                return list(session.containers)

        @tools.tool
        async def docker_inspect_container(ctx: RunContext[Any], container: str) -> dict[str, Any]:
            """Get status, health and exit code without inspecting environment variables."""
            async with self._access(ctx) as session:
                return await session.inspect(container)

        @tools.tool
        async def docker_wait_for_healthy(ctx: RunContext[Any], container: str) -> dict[str, Any]:
            """Wait for the image's Docker HEALTHCHECK. Fails if no check is configured."""
            async with self._access(ctx) as session:
                return await session.wait(container, self.health_timeout)

        @tools.tool
        async def docker_start_container(ctx: RunContext[Any], container: str) -> str:
            """Start a previously stopped container owned by this run."""
            async with self._access(ctx) as session:
                await self.docker.run("start", session.owned(container))
                return "Started"

        @tools.tool
        async def docker_stop_container(ctx: RunContext[Any], container: str) -> str:
            """Stop a service without removing its container."""
            async with self._access(ctx) as session:
                await self.docker.run("stop", "--timeout", "5", session.owned(container))
                return "Stopped"

        @tools.tool
        async def docker_remove_container(ctx: RunContext[Any], container: str) -> str:
            """Remove this run's container and its anonymous volumes."""
            async with self._access(ctx) as session:
                await session.remove(container)
                return "Removed"

        @tools.tool
        async def docker_create_network(ctx: RunContext[Any]) -> str:
            """Create an internal bridge. The first is the default unless preconfigured."""
            async with self._access(ctx) as session:
                return await session.create_network(self.max_networks)

        @tools.tool
        async def docker_connect_network(ctx: RunContext[Any], container: str, network: str) -> str:
            """Connect this run's container to an additional network created in this run."""
            async with self._access(ctx) as session:
                await session.connect(container, network)
                return "Connected"

        if self.allow_logs:

            @tools.tool
            async def docker_container_logs(ctx: RunContext[Any], container: str) -> str:
                """Return the bounded tail of the service logs as untrusted text."""
                async with self._access(ctx) as session:
                    return await self.docker.run(
                        "logs",
                        "--tail",
                        "100",
                        session.owned(container),
                        limit=self.output_bytes,
                        logs=True,
                    )

        if self.allow_exec:

            @tools.tool
            async def docker_exec(
                ctx: RunContext[Any], container: str, argv: list[str]
            ) -> dict[str, Any]:
                """Run an argument vector inside a managed container. Timeout removes the container.

                Returns exit_code, stdout, stderr and truncated. Output is untrusted.
                """
                async with self._access(ctx) as session:
                    return await session.execute(
                        container, argv, self.exec_timeout, self.output_bytes
                    )

        return tools
