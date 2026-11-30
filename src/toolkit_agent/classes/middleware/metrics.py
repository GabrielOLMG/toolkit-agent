import time
from pydantic import BaseModel
from datetime import datetime, timezone
from collections.abc import Callable, Awaitable


from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
)
from langchain_core.messages import AIMessage




class ModelCallMetric(BaseModel):
    model: str | None = None
    model_provider: str | None = None

    input_tokens: int | None = None
    output_tokens: int | None = None

    duration_seconds: float
    started_at: datetime
    finished_at: datetime

    error: str | None = None

    def to_markdown(self) -> str:
        status = "Failed" if self.error else "Success"

        lines = [
            "# Model Call Metrics",
            f"- Status: {status}",
            f"- Model: {self.model or 'Unknown'}",
            f"- Provider: {self.model_provider or 'Unknown'}",
            f"- Input Tokens: {self.input_tokens if self.input_tokens is not None else 'N/A'}",
            f"- Output Tokens: {self.output_tokens if self.output_tokens is not None else 'N/A'}",
            f"- Duration: {self.duration_seconds:.3f}s",
            f"- Started At: {self.started_at.isoformat()}",
            f"- Finished At: {self.finished_at.isoformat()}",
        ]

        if self.error:
            lines.append(f"- Error: {self.error}")

        return "\n".join(lines)

class MetricsMiddleware(AgentMiddleware):

    def __init__(self, verbose: bool = False) -> None:
        super().__init__()
        self.verbose = verbose
        self.metrics: list[ModelCallMetric] = []

    def _get_metrics(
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

        usage = (
            msg.usage_metadata or {}
            if msg is not None else {}
        )

        metadata = (
            msg.response_metadata or {}
            if msg is not None else {}
        )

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

            metric = self._get_metrics(
                request=request,
                model_result=model_result,
                duration_seconds=elapsed,
                started_at=started_at,
                ended_at=ended_at,
                error=error,
            )

            self.metrics.append(metric)

            if self.verbose:
                print(metric.to_markdown())

    def get_metrics(self) -> list[ModelCallMetric]:
        return self.metrics.copy()

    def clear_metrics(self) -> None:
        self.metrics.clear()
