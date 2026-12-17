"""Async Docker CLI transport for an operator-selected context."""

import asyncio
import math
import os
import re
import signal
from contextlib import suppress
from dataclasses import dataclass
from typing import Literal, TypedDict


class DockerError(RuntimeError):
    """Docker operation failed. Messages intentionally omit arguments and daemon output."""


class DockerTimeoutError(DockerError):
    """The Docker client exceeded its deadline."""


class ExecResult(TypedDict):
    exit_code: int
    stdout: str
    stderr: str
    truncated: bool


_Mode = Literal["run", "logs", "exec"]


async def _capture(stream: asyncio.StreamReader, limit: int, mode: _Mode) -> bytes:
    # Keep one spare byte to detect truncation. For exec retain enough of the
    # prefix to recognize daemon errors even with a very small output cap.
    cap = max(128, limit + 1) if mode == "exec" else limit + 1
    data = bytearray()
    while chunk := await stream.read(65536):
        if mode == "logs":
            data.extend(chunk)
            del data[:-cap]
        else:
            data.extend(chunk[: cap - len(data)])
            if mode == "run" and len(data) > limit:
                raise DockerError("Docker output exceeded the byte limit")
    return bytes(data)


# Docker CLI diagnostics share the command's output channels. A status code
# alone (even 125/126/127) cannot distinguish a CLI failure from an app exit.
_DOCKER_ERRORS = (
    b"error response from daemon:",
    b"oci runtime exec failed:",
    b"cannot connect to the docker daemon",
    b"failed to connect to the docker api",
    b"error during connect:",
    b"unable to resolve docker endpoint:",
    b"permission denied while trying to connect",
    b"docker:",
)


@dataclass(frozen=True, kw_only=True)
class DockerCLI:
    """Run Docker commands directly. Use a named SSH context for a remote engine."""

    context: str
    timeout: float = 60.0
    executable: str = "docker"

    def __post_init__(self) -> None:
        if not isinstance(self.context, str) or not self.context.strip():
            raise ValueError("An explicit Docker context is required")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be finite and positive")

    async def run(self, *args: str, limit: int = 65536, logs: bool = False) -> str:
        """Return stdout. In logs mode include stderr and keep only the last limit bytes."""
        status, out, _ = await self._invoke(args, self.timeout, limit, "logs" if logs else "run")
        if status:
            raise DockerError(f"Docker CLI failed with exit code {status}")
        return ("[truncated]\n" if len(out) > limit else "") + out[-limit:].decode(errors="replace")

    async def execute(
        self, container_id: str, argv: list[str], *, timeout: float, limit: int
    ) -> ExecResult:
        """Run literal argv in a container and return the first limit bytes per stream.

        A timeout stops the local CLI. The caller owns remote process cleanup.
        """
        if not re.fullmatch("[0-9a-f]{64}", container_id):
            raise ValueError("Expected a full Docker container ID")
        if (
            not isinstance(argv, list)
            or not argv
            or not argv[0]
            or any(not isinstance(arg, str) or "\0" in arg for arg in argv)
        ):
            raise ValueError("Expected a nonempty argument list with a program name")
        status, out, err = await self._invoke(("exec", container_id, *argv), timeout, limit, "exec")
        if status < 0 or (
            status and any(s[:128].lower().startswith(_DOCKER_ERRORS) for s in (out, err))
        ):
            raise DockerError(f"Docker exec failed with exit code {status}")
        return {
            "exit_code": status,
            "stdout": out[:limit].decode(errors="replace"),
            "stderr": err[:limit].decode(errors="replace"),
            "truncated": len(out) > limit or len(err) > limit,
        }

    async def _invoke(
        self, args: tuple[str, ...], timeout: float, limit: int, mode: _Mode
    ) -> tuple[int, bytes, bytes]:
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        env = os.environ.copy()
        env.pop("DOCKER_HOST", None)
        env.pop("DOCKER_CONTEXT", None)
        stderr = {"logs": asyncio.subprocess.STDOUT, "exec": asyncio.subprocess.PIPE}
        try:
            async with asyncio.timeout(timeout):
                process = await asyncio.create_subprocess_exec(
                    self.executable,
                    "--context",
                    self.context,
                    *args,
                    env=env,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=stderr.get(mode, asyncio.subprocess.DEVNULL),
                    start_new_session=os.name == "posix",
                )
                assert process.stdout is not None
                try:
                    if process.stderr is None:
                        out = await _capture(process.stdout, limit, mode)
                        err = b""
                    else:
                        out, err = await asyncio.gather(
                            _capture(process.stdout, limit, mode),
                            _capture(process.stderr, limit, mode),
                        )
                    return await process.wait(), out, err
                except BaseException:
                    # A remote context can leave an SSH child holding the pipe open.
                    with suppress(ProcessLookupError):
                        if os.name == "posix":
                            os.killpg(process.pid, signal.SIGKILL)
                        else:
                            process.kill()
                    # Drain paused readers before waiting for the transport to close.
                    for stream in (process.stdout, process.stderr):
                        if stream is not None:
                            while await stream.read(65536):
                                pass
                    await process.wait()
                    raise
        except TimeoutError:
            raise DockerTimeoutError("Docker CLI timed out") from None
        except (OSError, ValueError):
            raise DockerError("Could not run Docker CLI") from None
