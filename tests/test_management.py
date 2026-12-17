"""No model keys or daemon required. The Pydantic AI runs are real."""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from pydantic_ai_docker_management import DockerError, DockerManagement, Service
from pydantic_ai_docker_management._cli import DockerTimeoutError
from pydantic_ai_docker_management._session import Session


class Engine:
    def __init__(self):
        self.calls = []
        self.ids = {}
        self.fail = set()
        self.state = "running healthy 0"
        self.command_error = None

    async def run(self, *args, **kwargs):
        self.calls.append(args)
        if args[0] in self.fail:
            raise DockerError("Engine failed")
        if args[1] == "create":
            kind = args[0]
            identity = f"{len(self.calls):064x}"
            self.ids[identity] = (kind, args)
            if "lost" in self.fail:
                raise DockerError("Response lost")
            return identity + "\n"
        if args[1] == "ls":
            return "\n".join(
                key
                for key, (kind, options) in self.ids.items()
                if kind == args[0]
                and args[-1].removeprefix("name=") in options
                and args[-3].removeprefix("label=") in options
            )
        if "rm" in args:
            del self.ids[args[-1]]
        if "inspect" in args:
            return self.state
        return ""

    async def execute(self, container_id, argv, *, timeout, limit):
        assert container_id in self.ids
        self.calls.append(("exec", container_id, argv, timeout, limit))
        if self.command_error:
            raise self.command_error
        return {"stdout": "ok", "stderr": "", "exit_code": 0, "truncated": False}


def manager(engine, **opts):
    return DockerManagement(docker=engine, services={"cache": Service("redis:7-alpine")}, **opts)


def call(name, **args):
    return ModelResponse(parts=[ToolCallPart(f"docker_{name}", args)])


def done():
    return ModelResponse(parts=[TextPart("done")])


def last(messages, outcome="success"):
    part = messages[-1].parts[-1]
    assert isinstance(part, ToolReturnPart)
    assert part.outcome == outcome
    return part.content


@pytest.mark.parametrize(
    "option",
    [
        {"network": "host"},
        {"network": "container:other"},
        {"network": "--help"},
        {"max_containers": 0},
        {"max_networks": 0},
        {"allow_exec": "false"},
        {"exec_timeout": float("inf")},
        {"output_bytes": -1},
        {"health_timeout": 0},
    ],
)
def test_invalid_options(option):
    with pytest.raises(ValueError):
        manager(Engine(), **option)


@pytest.mark.parametrize("image", ["", "-v", "--privileged", "image name", "bad\nname"])
def test_invalid_images(image):
    with pytest.raises(ValueError):
        Service(image)


def test_default_permissions_and_schema():
    tools = manager(Engine()).get_toolset().tools
    assert len(tools) == 9 and "docker_exec" not in tools and "docker_container_logs" not in tools
    enabled = manager(Engine(), allow_exec=True, allow_logs=True).get_toolset().tools
    assert set(enabled) - set(tools) == {"docker_exec", "docker_container_logs"}


async def test_shared_agent_has_isolated_runs_and_preserves_workspace(tmp_path):
    engine = Engine()
    barrier = asyncio.Barrier(2)
    handles = []

    async def model(messages, info):
        if len(messages) == 1:
            return call("create_container", service="cache")
        if len(messages) == 3:
            handles.append(last(messages)["container"])
            await barrier.wait()
            return call("list_containers")
        if len(messages) == 5:
            (handle,) = last(messages)
            return call("exec", container=next(h for h in handles if h != handle), argv=["pwd"])
        assert "Unknown container" in str(last(messages, "retried"))
        return done()

    agent = Agent(
        FunctionModel(model),
        capabilities=[LocalWorkspace(tmp_path), manager(engine, allow_exec=True)],
    )
    results = await asyncio.gather(agent.run("one"), agent.run("two"))
    assert len(set(handles)) == 2 and not engine.ids
    for result in results:
        assert result.output == "done"
        assert await result.workspace.working_dir() == str(tmp_path)
    assert all(c[0] != "exec" for c in engine.calls)


@pytest.mark.parametrize("read_only", [False, True])
async def test_no_docker_calls_for_disallowed_services_or_read_only(tmp_path, read_only):
    engine = Engine()

    async def model(messages, info):
        if len(messages) == 1:
            return call("create_container", service="cache" if read_only else "unknown")
        last(messages, "retried")
        return done()

    agent = Agent(
        FunctionModel(model),
        capabilities=[LocalWorkspace(tmp_path, read_only=read_only), manager(engine)],
    )
    assert (await agent.run("go")).output == "done"
    assert not engine.calls


async def test_lifecycle_exec_and_existing_network():
    engine = Engine()
    handle = ""

    async def model(messages, info):
        nonlocal handle
        match len(messages):
            case 1:
                return call("create_container", service="cache")
            case 3:
                data = last(messages)
                assert data["network"] == "existing"
                handle = data["container"]
                return call("wait_for_healthy", container=handle)
            case 5:
                assert last(messages)["health"] == "healthy"
                return call("exec", container=handle, argv=["echo", "hello world"])
            case 7:
                assert last(messages)["stdout"] == "ok"
                return call("create_container", service="cache")
            case 9:
                assert "limit" in str(last(messages, "retried"))
                return call("create_network")
            case 11:
                return call("connect_network", container=handle, network=last(messages))
            case 13:
                assert last(messages) == "Connected"
                return call("remove_container", container=handle)
            case _:
                assert last(messages) == "Removed"
                return done()

    agent = Agent(
        FunctionModel(model),
        capabilities=[
            manager(
                engine,
                network="existing",
                max_containers=1,
                allow_exec=True,
                exec_timeout=6,
                output_bytes=100,
            )
        ],
    )
    await agent.run("go")
    assert not engine.ids
    create = engine.calls[0]
    assert create[-1] == "redis:7-alpine" and "--pull=never" in create
    for flag in ["--memory", "--pids-limit", "--cpus", "--security-opt"]:
        assert flag in create
    assert ("exec", f"{1:064x}", ["echo", "hello world"], 6, 100) in engine.calls
    assert not any("rm" in args and "existing" in args for args in engine.calls)


@pytest.mark.parametrize("mode", ["fail", "cancel"])
async def test_run_teardown(mode):
    engine = Engine()
    ready = asyncio.Event()

    async def model(messages, info):
        if len(messages) == 1:
            return call("create_container", service="cache")
        last(messages)
        ready.set()
        if mode == "cancel":
            await asyncio.Future()
        raise RuntimeError("Model failed")

    agent = Agent(FunctionModel(model), capabilities=[manager(engine)])
    task = asyncio.create_task(agent.run("go"))
    await asyncio.wait_for(ready.wait(), timeout=5)
    if mode == "cancel":
        task.cancel()
    with pytest.raises(asyncio.CancelledError if mode == "cancel" else RuntimeError):
        await task
    assert not engine.ids


async def test_failed_start_rolls_back_and_lost_create_is_reconciled():
    engine = Engine()
    session = Session(engine, "existing")
    engine.fail.add("start")
    with pytest.raises(DockerError, match="Engine failed"):
        await session.create(Service("approved"), 1, 1)
    assert not engine.ids
    engine.fail = {"lost"}
    with pytest.raises(DockerError, match="Response lost"):
        await session.create(Service("approved"), 1, 1)
    assert engine.ids
    await session.close()
    assert not engine.ids


async def test_cleanup_error_is_visible_and_other_resources_are_attempted():
    engine = Engine()
    session = Session(engine, None)
    await session.create(Service("approved"), 1, 1)
    engine.fail = {"rm"}
    with pytest.raises(DockerError, match=session.scope):
        await session.close()
    assert engine.calls[-1][:2] == ("network", "rm")


@pytest.mark.parametrize(
    "state",
    ["running none 0", "exited none 1", "running unhealthy 0", "running starting 0", "invalid"],
)
async def test_health_failure_states(state):
    engine = Engine()
    session = Session(engine, None)
    name = (await session.create(Service("approved"), 1, 1))["container"]
    engine.state = state
    with pytest.raises(DockerError):
        await session.wait(name, 0.01)
    await session.close()


async def test_scope_network_quota_and_exec_validation():
    engine = Engine()
    session = Session(engine, None)
    name = (await session.create(Service("approved"), 1, 1))["container"]
    with pytest.raises(DockerError):
        await session.connect(name, "unrelated")
    with pytest.raises(DockerError):
        await session.create_network(1)
    for argv in [[], [""], ["arg\x00"], ["a" * 32769], ["a"] * 129]:
        with pytest.raises(DockerError):
            await session.execute(name, argv, 10, 100)
    assert not any(args[0] == "exec" for args in engine.calls)
    engine.command_error = DockerTimeoutError("timeout")
    with pytest.raises(DockerTimeoutError):
        await session.execute(name, ["sleep", "20"], 1, 100)
    assert not session.containers
    await session.close()


async def test_prototype_cannot_be_used_outside_run():
    capability = manager(Engine())
    with pytest.raises(ModelRetry):
        async with capability._access(SimpleNamespace()):
            pytest.fail("Unbound capability granted access")
