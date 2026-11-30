import uuid
import traceback

from typing import Any, TypeAlias
from pydantic import BaseModel, Field
from datetime import datetime, timezone

from langchain_core.messages import BaseMessage

from .enums import AgentStatus

# ===================== #

# ===================== #


class AgentError(BaseModel):
    type: str
    message: str
    traceback: str
    function: str | None = None
    line: int | None = None

    @staticmethod
    def from_exception(err: Exception) -> "AgentError":
        tb = traceback.extract_tb(err.__traceback__)
        last_frame = tb[-1] if tb else None

        return AgentError(
            type=type(err).__name__,
            message=str(err),
            traceback=traceback.format_exc(),
            function=last_frame.name if last_frame else None,
            line = last_frame.lineno if last_frame else None
        )
    
# ===================== #

# ===================== #
MessageContent: TypeAlias = str | list[str | dict[Any, Any]]

class AgentExecutionResult(BaseModel):
    # Identificação
    execution_id: uuid.UUID
    conversation_id: str | None = None

    # Execução
    status: AgentStatus
    output: Any = None
    state: Any = None
    error: AgentError | None = None
    structured_response: Any | None = None

    # Conversação (se existir campo "messages")
    last_value: MessageContent | None = None
    last_message: BaseMessage | None = None
    history: list[BaseMessage] = Field(default_factory=list)

    # Histórico dos checkpoints (opcional)
    checkpoint_history: Any | None = None

    # Metadados temporais
    started_at: datetime
    finished_at: datetime
    duration_seconds: float
