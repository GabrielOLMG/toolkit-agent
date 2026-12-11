
import time

from datetime import datetime, timezone
from typing import Any
from collections.abc import Callable, Awaitable

from pydantic import BaseModel, Field

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command


# ============================
# Metrics Models
# ============================

class ModelCallMetric(BaseModel):
    model: str | None = None
    model_provider: str | None = None

    input_tokens: int | None = None
    output_tokens: int | None = None

    # Prompt caching
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None

    duration_seconds: float
    started_at: datetime
    finished_at: datetime

    error: str | None = None

    def to_markdown(self) -> str:
        def fmt(value):
            return value if value is not None else "N/A"

        return "\n".join([
            "# Model Call Metrics",
            f"- Status: {'Failed' if self.error else 'Success'}",
            f"- Model: {self.model or 'Unknown'}",
            f"- Provider: {self.model_provider or 'Unknown'}",
            f"- Input Tokens: {fmt(self.input_tokens)}",
            f"- Output Tokens: {fmt(self.output_tokens)}",
            f"- Cache Read Tokens: {fmt(self.cache_read_tokens)}",
            f"- Cache Creation Tokens: {fmt(self.cache_creation_tokens)}",
            f"- Duration: {self.duration_seconds:.3f}s",
            f"- Started At: {self.started_at.isoformat()}",
            f"- Finished At: {self.finished_at.isoformat()}",
            *([f"- Error: {self.error}"] if self.error else []),
        ])


class ToolCallMetric(BaseModel):
    tool_name: str

    duration_seconds: float
    started_at: datetime
    finished_at: datetime

    error: str | None = None

    def to_markdown(self) -> str:
        return "\n".join([
            "# Tool Call Metrics",
            f"- Status: {'Failed' if self.error else 'Success'}",
            f"- Tool: {self.tool_name}",
            f"- Duration: {self.duration_seconds:.3f}s",
            f"- Started At: {self.started_at.isoformat()}",
            f"- Finished At: {self.finished_at.isoformat()}",
            *([f"- Error: {self.error}"] if self.error else []),
        ])


class AgenticMetric(BaseModel):
    model_calls: list[ModelCallMetric] = Field(default_factory=list)
    tool_calls: list[ToolCallMetric] = Field(default_factory=list)

    @property
    def total_input_tokens(self) -> int:
        return sum(m.input_tokens or 0 for m in self.model_calls)

    @property
    def total_output_tokens(self) -> int:
        return sum(m.output_tokens or 0 for m in self.model_calls)

    @property
    def total_cache_read_tokens(self) -> int:
        return sum(m.cache_read_tokens or 0 for m in self.model_calls)

    @property
    def total_cache_creation_tokens(self) -> int:
        return sum(m.cache_creation_tokens or 0 for m in self.model_calls)


# ============================
# Metrics Middleware
# ============================

class MetricsMiddleware(AgentMiddleware):

    def __init__(self, verbose: bool = False) -> None:
        super().__init__()
        self.verbose = verbose
        self.metrics = AgenticMetric()

    # ============================
    # Model Metrics
    # ============================

    def _get_model_metrics(
        self,
        request: ModelRequest,
        model_result: ModelResponse | None,
        duration_seconds: float,
        started_at: datetime,
        ended_at: datetime,
        error: Exception | None = None,
    ) -> ModelCallMetric:

        msg = None

        if model_result is not None:
            msg = next(
                (
                    message
                    for message in reversed(model_result.result)
                    if isinstance(message, AIMessage)
                ),
                None,
            )

        usage = msg.usage_metadata or {} if msg is not None else {}
        metadata = msg.response_metadata or {} if msg is not None else {}

        # Cache information
        input_details = usage.get("input_token_details") or {}

        cache_read = input_details.get("cache_read")
        cache_creation = input_details.get("cache_creation")

        model = (
            metadata.get("model_name")
            or metadata.get("model")
            or getattr(request.model, "model_name", None)
            or getattr(request.model, "model", None)
        )

        provider = (
            metadata.get("model_provider")
            or getattr(request.model, "model_provider", None)
        )

        return ModelCallMetric(
            model=model,
            model_provider=provider,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_creation,
            duration_seconds=duration_seconds,
            started_at=started_at,
            finished_at=ended_at,
            error=str(error) if error else None,
        )

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[
            [ModelRequest],
            Awaitable[ModelResponse],
        ],
    ) -> ModelResponse:

        started_at = datetime.now(timezone.utc)
        start_perf = time.perf_counter()

        model_result = None
        error = None

        try:
            model_result = await handler(request)
            return model_result

        except Exception as err:
            error = err
            raise

        finally:
            ended_at = datetime.now(timezone.utc)
            elapsed = time.perf_counter() - start_perf

            metric = self._get_model_metrics(
                request=request,
                model_result=model_result,
                duration_seconds=elapsed,
                started_at=started_at,
                ended_at=ended_at,
                error=error,
            )

            self.metrics.model_calls.append(metric)

            if self.verbose:
                print(metric.to_markdown())

    # ============================
    # Tool Metrics
    # ============================

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[
            [ToolCallRequest],
            Awaitable[ToolMessage | Command[Any]],
        ],
    ) -> ToolMessage | Command[Any]:

        started_at = datetime.now(timezone.utc)
        start_perf = time.perf_counter()
        error = None

        try:
            response = await handler(request)

            if (
                isinstance(response, ToolMessage)
                and response.status == "error"
            ):
                error = str(response.content)

            return response

        except Exception as err:
            error = str(err)
            raise

        finally:
            ended_at = datetime.now(timezone.utc)
            elapsed = time.perf_counter() - start_perf

            metric = ToolCallMetric(
                tool_name=request.tool_call["name"],
                duration_seconds=elapsed,
                started_at=started_at,
                finished_at=ended_at,
                error=error,
            )

            self.metrics.tool_calls.append(metric)

            if self.verbose:
                print(metric.to_markdown())

    # ============================
    # Metrics Management
    # ============================

    def get_metrics(self) -> AgenticMetric:
        return self.metrics.model_copy(deep=True)

    def clear_metrics(self) -> None:
        self.metrics.model_calls.clear()
        self.metrics.tool_calls.clear()
