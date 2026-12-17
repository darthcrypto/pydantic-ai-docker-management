"""Exercise the real subprocess boundary with a disposable Docker stand-in."""

import asyncio
import json
import os
from pathlib import Path

import pytest

from pydantic_ai_docker_management._cli import DockerCLI, DockerError

CID = "a" * 64

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Test executable uses a shebang")


@pytest.fixture
def executable(tmp_path: Path) -> str:
    path = tmp_path / "fake docker"
    path.write_text(
        "#!/usr/bin/env python3\n"
        """
import json, os, sys, time
op = sys.argv[3]
if op == "exec":
    command = sys.argv[5]
    if command == "wait":
        op = "wait"
    elif command == "large":
        os.write(2, b"error" + b"E" * 500_000)
        os.write(1, b"output" + b"O" * 500_000)
    elif command == "unavailable":
        print("Error response from daemon: private endpoint", file=sys.stderr)
        sys.exit(1)
    else:
        print(json.dumps(sys.argv[1:]))
        os.write(2, b"abc")
        sys.exit(int(command))
elif op == "args":
    print(json.dumps([sys.argv[1:], os.getenv("DOCKER_HOST"), os.getenv("DOCKER_CONTEXT")]))
elif op == "fail":
    print("private stdout")
    print("private stderr", file=sys.stderr)
    sys.exit(4)
elif op == "large":
    os.write(2, b"E" * 500_000)
    os.write(1, b"O" * 500_000)
elif op == "logs":
    os.write(1, b"abc")
    os.write(2, b"def")
if op == "wait":
    with open(sys.argv[-1] + ".tmp", "w") as marker:
        marker.write(str(os.getpid()))
    os.replace(sys.argv[-1] + ".tmp", sys.argv[-1])
    time.sleep(30)
"""
    )
    path.chmod(0o700)
    return str(path)


def test_explicit_context_and_literal_arguments(executable: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DOCKER_HOST", "tcp://unused")
    monkeypatch.setenv("DOCKER_CONTEXT", "wrong")
    cli = DockerCLI(context="chosen", executable=executable)
    value = "abc $(echo test) ; *"
    result = asyncio.run(cli.run("args", value))
    assert json.loads(result) == [["--context", "chosen", "args", value], None, None]


def test_invalid_configuration():
    with pytest.raises(ValueError):
        DockerCLI(context=" ")
    with pytest.raises(ValueError):
        DockerCLI(context="default", timeout=float("nan"))


def test_missing_executable(tmp_path: Path):
    cli = DockerCLI(context="default", executable=str(tmp_path / "missing"))
    with pytest.raises(DockerError, match="Could not run"):
        asyncio.run(cli.run("args"))


@pytest.mark.parametrize("logs", [True, False])
def test_no_details_on_failure(executable: str, logs: bool):
    cli = DockerCLI(context="default", executable=executable)
    with pytest.raises(DockerError, match=r"^Docker CLI failed with exit code 4$"):
        asyncio.run(cli.run("fail", "private argument", logs=logs))


def test_output_limits_and_merging(executable: str):
    cli = DockerCLI(context="default", executable=executable)
    assert asyncio.run(cli.run("logs", limit=3)) == "abc"
    assert asyncio.run(cli.run("logs", logs=True, limit=6)) == "abcdef"
    assert asyncio.run(cli.run("large", logs=True, limit=3)) == "[truncated]\nOOO"
    with pytest.raises(DockerError, match="byte limit"):
        asyncio.run(cli.run("large", limit=10))


@pytest.mark.parametrize("status", [0, 7, 125, 126, 127])
def test_execute_uses_literal_argv(executable: str, status: int):
    cli = DockerCLI(context="chosen", executable=executable)
    argv = [str(status), "two words", "--user", "a; b", ""]
    result = asyncio.run(cli.execute(CID, argv, timeout=3, limit=1024))
    assert result["exit_code"] == status
    assert json.loads(result["stdout"]) == ["--context", "chosen", "exec", CID, *argv]
    assert result["stderr"] == "abc"
    assert not result["truncated"]


def test_execute_drains_both_streams(executable: str):
    cli = DockerCLI(context="default", executable=executable)
    assert asyncio.run(cli.execute(CID, ["large"], timeout=3, limit=5)) == {
        "exit_code": 0,
        "stdout": "outpu",
        "stderr": "error",
        "truncated": True,
    }


def test_execute_validates_inputs_and_redacts_daemon_failure(executable: str):
    cli = DockerCLI(context="default", executable=executable)
    for cid, argv in [("--help", ["echo"]), (CID, []), (CID, ["prog", "\x00"])]:
        with pytest.raises(ValueError):
            asyncio.run(cli.execute(cid, argv, timeout=3, limit=100))
    with pytest.raises(DockerError, match=r"^Docker exec failed with exit code 1$"):
        asyncio.run(cli.execute(CID, ["unavailable"], timeout=3, limit=10))


@pytest.mark.parametrize("execution", [True, False])
@pytest.mark.parametrize("cancel", [True, False])
def test_reaps_process(executable: str, tmp_path: Path, cancel: bool, execution: bool):
    marker = tmp_path / "pid"
    cli = DockerCLI(context="default", executable=executable, timeout=5 if cancel else 1)

    async def exercise():
        command = (
            cli.execute(CID, ["wait", str(marker)], timeout=cli.timeout, limit=32)
            if execution
            else cli.run("wait", str(marker))
        )
        task = asyncio.create_task(command)
        if cancel:
            async with asyncio.timeout(3):
                while not marker.exists():
                    await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(DockerError, match="timed out"):
                await task
        with pytest.raises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)

    asyncio.run(exercise())
