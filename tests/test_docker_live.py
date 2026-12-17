"""Opt in on a disposable engine with redis:7-alpine already pulled."""

import asyncio
import os
from typing import Any
from uuid import uuid4

import pytest
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from pydantic_ai_docker_management import (
    DockerCLI,
    DockerError,
    DockerManagement,
    Service,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        os.getenv("PYDANTIC_AI_DOCKER_LIVE") != "1",
        reason="Set PYDANTIC_AI_DOCKER_LIVE=1 to run Docker integration tests",
    ),
]

IMAGE = "redis:7-alpine"


async def ping(cli: DockerCLI, name: str) -> None:
    # Verify the image's actual entrypoint independently of the agent's tools.
    async with asyncio.timeout(15):
        while True:
            try:
                if (await cli.run("exec", name, "redis-cli", "ping")).strip() == "PONG":
                    return
            except DockerError:
                pass  # Redis may still be starting.
            await asyncio.sleep(0.2)


def call(tool: str, **args: Any) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart("docker_" + tool, args)])


async def test_redis_lifecycle_and_scope() -> None:
    cli = DockerCLI(context="default")
    other = "unrelated-" + uuid4().hex
    container = network = ""

    exec_step = 0

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal container, network, exec_step
        if len(messages) == 1:
            return call("create_container", service="cache")

        part = messages[-1].parts[-1]
        assert isinstance(part, ToolReturnPart)
        if part.tool_name == "docker_exec" and exec_step == 2:
            assert part.outcome == "retried"
            return call("list_containers")
        if part.tool_name == "docker_remove_container":
            assert part.outcome == "retried"
            assert (
                await cli.run("inspect", "--format", "{{.State.Running}}", other)
            ).strip() == "true"
            return ModelResponse(parts=[TextPart("done")])
        assert part.outcome == "success"
        match part.tool_name:
            case "docker_create_container":
                assert isinstance(part.content, dict)
                container, network = part.content["container"], part.content["network"]
                await ping(cli, container)
                return call("exec", container=container, argv=["redis-cli", "ping"])
            case "docker_exec":
                result = part.content
                assert isinstance(result, dict)
                assert result["truncated"] is False
                if exec_step == 0:
                    assert result["exit_code"] == 0
                    assert result["stdout"].strip() == "PONG"
                    assert result["stderr"] == ""
                    exec_step = 1
                    return call(
                        "exec",
                        container=container,
                        argv=["sh", "-c", "echo bad >&2; exit 7"],
                    )
                assert result["exit_code"] == 7
                assert result["stdout"] == ""
                assert result["stderr"].strip() == "bad"
                exec_step = 2
                return call("exec", container=other, argv=["redis-cli", "ping"])
            case "docker_list_containers":
                assert part.content == [container]
                return call("container_logs", container=container)
            case "docker_container_logs":
                assert "ready to accept connections" in str(part.content).lower()
                return call("stop_container", container=container)
            case "docker_stop_container":
                return call("inspect_container", container=container)
            case "docker_inspect_container":
                assert isinstance(part.content, dict)
                assert part.content["status"] == "exited"
                return call("start_container", container=container)
            case "docker_start_container":
                await ping(cli, container)
                return call("remove_container", container=other)
            case _:
                pytest.fail(f"Unexpected tool result: {part.tool_name}")

    capability = DockerManagement(
        docker=cli, services={"cache": Service(IMAGE)}, allow_logs=True, allow_exec=True
    )
    agent = Agent(FunctionModel(model), capabilities=[capability])
    foreign_id = await cli.run(
        "run", "--pull=never", "--detach", "--network=none", "--name", other, IMAGE
    )
    try:
        assert (await agent.run("Exercise the service lifecycle")).output == "done"
        assert container and network
        assert container not in (await cli.run("ps", "-a", "--format", "{{.Names}}")).splitlines()
        assert network not in (await cli.run("network", "ls", "--format", "{{.Name}}")).splitlines()
        await ping(cli, other)
    finally:
        await cli.run("rm", "--force", "--volumes", foreign_id.strip())


async def test_one_run_executes_in_two_containers(tmp_path) -> None:
    """Two instances of the same service must remain independently addressable."""
    cli = DockerCLI(context="default")
    handles: list[str] = []
    networks: set[str] = set()
    replies: list[str] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return call("create_container", service="cache")

        part = messages[-1].parts[-1]
        assert isinstance(part, ToolReturnPart)
        assert part.outcome == "success"
        if part.tool_name == "docker_create_container":
            handles.append(part.content["container"])
            networks.add(part.content["network"])
            if len(handles) == 1:
                return call("create_container", service="cache")
            assert handles[0] != handles[1]
            assert len(networks) == 1
            for handle in handles:
                await ping(cli, handle)
            return call("list_containers")

        if part.tool_name == "docker_list_containers":
            assert sorted(part.content) == sorted(handles)
        else:
            assert part.tool_name == "docker_exec"
            assert part.content["exit_code"] == 0
            assert part.content["stderr"] == ""
            assert part.content["truncated"] is False
            replies.append(part.content["stdout"].strip())

        # Write both values before reading either so a shared target cannot pass.
        first, second = handles
        commands = [
            (first, ["SET", "marker", "alpha"]),
            (second, ["SET", "marker", "beta"]),
            (first, ["GET", "marker"]),
            (second, ["GET", "marker"]),
        ]
        if len(replies) < len(commands):
            target, args = commands[len(replies)]
            return call("exec", container=target, argv=["redis-cli", "--raw", *args])

        assert replies == ["OK", "OK", "alpha", "beta"]
        # Read by Docker name independently to catch consistently swapped handles.
        for handle, expected in [(first, "alpha"), (second, "beta")]:
            value = await cli.run("exec", handle, "redis-cli", "--raw", "GET", "marker")
            assert value.strip() == expected
        return ModelResponse(parts=[TextPart("done")])

    capability = DockerManagement(
        docker=cli, services={"cache": Service(IMAGE)}, max_containers=2, allow_exec=True
    )
    agent = Agent(FunctionModel(model), capabilities=[LocalWorkspace(tmp_path), capability])
    result = await agent.run("Check two independent caches")
    assert result.output == "done"
    assert await result.workspace.working_dir() == str(tmp_path)
    remaining = await cli.run("ps", "-a", "--format", "{{.Names}}")
    assert set(handles).isdisjoint(remaining.splitlines())
    bridges = await cli.run("network", "ls", "--format", "{{.Name}}")
    assert networks.isdisjoint(bridges.splitlines())


async def test_timed_out_exec_removes_its_container() -> None:
    """A timeout must clean up remotely, even before the agent run finishes."""
    cli = DockerCLI(context="default")
    container = ""

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal container
        if len(messages) == 1:
            return call("create_container", service="cache")
        part = messages[-1].parts[-1]
        assert isinstance(part, ToolReturnPart)
        if part.tool_name == "docker_create_container":
            assert isinstance(part.content, dict)
            container = part.content["container"]
            await ping(cli, container)
            return call("exec", container=container, argv=["sleep", "20"])

        assert part.tool_name == "docker_exec"
        assert part.outcome == "retried"
        assert "timed out" in str(part.content).lower()
        assert container not in (await cli.run("ps", "-a", "--format", "{{.Names}}")).splitlines()
        return ModelResponse(parts=[TextPart("removed")])

    capability = DockerManagement(
        docker=cli, services={"cache": Service(IMAGE)}, allow_exec=True, exec_timeout=1.0
    )
    agent = Agent(FunctionModel(model), capabilities=[capability])
    async with asyncio.timeout(45):
        assert (await agent.run("Exercise the execution deadline")).output == "removed"
