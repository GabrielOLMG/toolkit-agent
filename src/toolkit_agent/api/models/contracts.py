from typing import Generic, TypeVar, Optional, Literal, Any
from pydantic import BaseModel, Field


# =========================== #
# Agent Request Contract
# =========================== #

class AgentRequest(BaseModel):
    query: str = Field(
        description="Natural language or structured task description for the agent to act on, "
                    "e.g. 'find the latest energy bill' or 'log this expense'."
    )
    request_id: str = Field(
        description="Unique id for this specific call. Echoed back in the matching AgentResponse."
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Groups related requests across a multi-turn conversation or multi-hop chain. "
    )
    context: Optional[dict[str, Any]] = Field(
        default=None,
        description="Structured extra info the orchestrator is supplying, e.g. previously fetched "
                    "entities from another agent when re-calling after needs_info."
    )


# =========================== #
# Agent Response Contract
# =========================== #
T = TypeVar("T")

class AgentResponse(BaseModel, Generic[T]):
    status: Literal["ok", "error", "needs_info", "needs_approval"] = Field( 
        description="Outcome of the agent call." 
                    "'ok' = task completed, result populated. "
                    "'error' = unrecoverable failure, see error_detail. "
                    "'needs_info' = agent needs more context to proceed, see missing. "
                    "'needs_approval' = a write/action is drafted and awaiting human confirmation, see result."
    )
    agent_name: str = Field(
        description="Identifies which agent produced this response, e.g. 'email_agent'."
                    "The Agent must leave this field BLANK."

    )
    request_id: str = Field(
        description="Echoes the request_id from the originating AgentRequest, for tracing multi-hop calls."
                    "The Agent must leave this field BLANK."
    )

    session_id: Optional[str] = Field(
        default=None,
        description="Echoes the session_id from the originating AgentRequest"
                    "Groups related requests across a multi-turn conversation or multi-hop chain. "
    )

    missing: Optional[list[str]] = Field(
        default=None,
        description="Present only when status='needs_info'. List of missing pieces of information "
                    "the orchestrator should try to supply, e.g. ['energy_bill_email']."
    )
    error_detail: Optional[str] = Field(
        default=None,
        description="Present only when status='error'. Human-readable failure reason, not a stack trace."
    )
    result: Optional[T] = Field(
        default=None,
        description="Agente Result"
    )