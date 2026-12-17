"""A deterministic model requests Redis and uses docker_exec. No API key needed."""

from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from pydantic_ai_docker_management import DockerCLI, DockerManagement, Service


def model(messages, info):
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart("docker_create_container", {"service": "cache"})])
    part = messages[-1].parts[-1]
    if not isinstance(part, ToolReturnPart) or part.outcome != "success":
        raise RuntimeError("Check the configured Docker context and pre-pull redis:7-alpine")
    if part.tool_name == "docker_create_container":
        args = {"container": part.content["container"], "argv": ["redis-cli", "ping"]}
        return ModelResponse(parts=[ToolCallPart("docker_exec", args)])
    if part.content["stdout"].strip() != "PONG":
        raise RuntimeError("Redis did not answer the readiness check")
    return ModelResponse(parts=[TextPart("PONG")])


if __name__ == "__main__":
    services = DockerManagement(
        docker=DockerCLI(context="default"),
        services={"cache": Service("redis:7-alpine")},
        allow_exec=True,
    )
    agent = Agent(FunctionModel(model), capabilities=[services])
    print(agent.run_sync("Check Redis").output)
