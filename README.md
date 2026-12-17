# pydantic-ai-docker-management

Run approved Docker services alongside an existing Pydantic AI workspace. A model can start a cache, check its status and run a command inside it. The agent's usual shell and file tools still point at the original workspace.

This independent experimental capability uses the Docker CLI from the agent process. It keeps each image's entrypoint and command, requires an explicit Docker context and removes its containers and networks when the run ends. No Docker socket or client credentials need to be mounted into an agent container.

## Quick start

Use Python 3.11 or newer, asyncio and a Linux Docker engine. Start with a disposable engine. Pull images on the selected engine before running the agent.

```sh
git clone https://github.com/darthcrypto/pydantic-ai-docker-management.git
cd pydantic-ai-docker-management
python -m pip install .
docker --context default pull redis:7-alpine
python examples/ping.py
```

[The example](examples/ping.py) uses a scripted Pydantic AI model. It exercises the real Docker tools without a provider account or API key.

## Add to an agent

```python
from pydantic_ai import Agent
from pydantic_ai_docker_management import DockerCLI, DockerManagement, Service

services = DockerManagement(
    docker=DockerCLI(context="default"),
    services={"cache": Service("redis:7-alpine", memory_mb=128)},
    max_containers=2,
    allow_exec=True,
)
agent = Agent(capabilities=[services])
```

Supply a model when calling `agent.run(..., model=...)`. To keep using a workspace, add `services` to the same capabilities list as the workspace and its tools. This package never provides or replaces `ctx.workspace`. A read-only workspace blocks these tools. The capability can also run independently with the explicitly configured Docker client.

## Command execution

Set `allow_exec=True` to expose `docker_exec`. Use the handle returned by `docker_create_container(service="cache")` as the container argument. For example, the model could request `argv=["redis-cli", "ping"]`. The result includes separate stdout and stderr streams, an exit code and a truncation flag.

- Arguments pass directly to Docker without a host shell. A model with execution permission can still run a shell or other arbitrary code **inside** an approved container. Only enable it for disposable containers where this is acceptable.
- Execution is noninteractive. The default deadline is 30 seconds. A timeout or cancellation triggers immediate removal of that container and its anonymous volumes because stopping a local CLI process can leave remote work running. A normal nonzero program exit returns a result.
- The default cap is 8 KiB per stream. The client drains excess output. Docker diagnostics and application output can share channels, so detecting CLI errors is best effort. Treat logs and output as untrusted and potentially sensitive.

## Tools

| Tool | Scope |
| --- | --- |
| `docker_create_container` | Start an approved service with its original entrypoint, returning its handle and network |
| `docker_list_containers` | List this run's handles, including stopped containers |
| `docker_inspect_container` | Return status, health and exit code |
| `docker_wait_for_healthy` | Wait for an image-defined HEALTHCHECK, failing explicitly if absent |
| `docker_start_container`, `docker_stop_container` | Control a service by handle |
| `docker_remove_container` | Remove the service and its anonymous volumes |
| `docker_create_network`, `docker_connect_network` | Add an internal bridge and attach a managed container to it |
| `docker_exec` | Opt in with `allow_exec=True` |
| `docker_container_logs` | Opt in with `allow_logs=True` for a bounded tail of up to 100 lines |

## Networking and trust

- A named [Docker SSH context](https://docs.docker.com/engine/security/protect-access/) can target a remote daemon. Configure the context and host verification outside the agent. Use `DockerCLI(context="my-context")` and pull the approved images there. The client clears inherited DOCKER_HOST and DOCKER_CONTEXT overrides.
- By default, the first service starts on an internal bridge created for the run. For a workspace container that must reach the service, provision a dedicated user-defined network, attach the workspace to it and set `network="your-network"` in DockerManagement. Use the returned handle as the DNS name. The supplied network remains under application ownership. No host ports are published.
- The operator chooses trusted images, network and resource limits. Prefer digest-pinned images. No tool accepts arbitrary Docker flags, host mounts, environment overrides, privilege settings or daemon URLs. Defaults are four containers, two managed networks and one CPU, 256 MiB and 128 processes per container. Use engine-level limits for disk, traffic and aggregate usage across runs.
- Access to the Docker daemon is powerful. Isolate the engine and the trusted agent process. Keep untrusted shell tools away from the Docker client, socket, context configuration and credentials. A local shell running as the same user as the manager could bypass these controls.
- Managed containers are ephemeral. State lives in one process for a single run. Use ordinary asyncio runs. Durable replay and continuity across runs are unsupported. Tools are sequential. Cleanup is best effort on disconnects and cannot run after a process crash. Inspect the label `io.pydantic-ai-docker-management.run` on containers and networks for recovery. Check that the run has ended before manual removal.

## Testing

```sh
python -m pip install '.[test]'
ruff check src tests
ruff format --check src tests
python -m pytest -q
# On a disposable Linux Docker engine with the default context
docker --context default pull redis:7-alpine
PYDANTIC_AI_DOCKER_LIVE=1 python -m pytest -v tests/test_docker_live.py
```

The default suite runs scripted agents and subprocess tests without Docker. [CI](https://github.com/darthcrypto/pydantic-ai-docker-management/actions/workflows/ci.yml) also exercises a real Redis container on a local Linux engine, including exit codes, timeout removal and protection of an unrelated container. It uses Python 3.11 and 3.13 with Pydantic AI Slim 2.81.0.
