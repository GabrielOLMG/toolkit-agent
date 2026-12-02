
import uuid

from collections.abc import Mapping
from typing import Any
from datetime import datetime, timezone

from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage, BaseMessage

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot

from ..agent_contract.enums import AgentStatus
from ..agent_contract.base_models import AgentError, AgentExecutionResult

class DeepAgentExecutor:
    RECURSION_LIMIT: int = 200

    def __init__(
        self,
        deep_agent: CompiledStateGraph[Any, Any, Any, Any],
    ) -> None:
        self.deep_agent = deep_agent
        self.checkpointer = deep_agent.checkpointer

    # ============================
    # Execution
    # ============================

    def run(
        self,
        input: Any,
        conversation_id: str | None = None,
        include_checkpoint_history: bool = False,
    ) -> AgentExecutionResult:

        execution_id = uuid.uuid4()

        effective_id = self._resolve_conversation_id(
            conversation_id, execution_id
        )
        config = self._get_agent_config(effective_id)

        started_at = datetime.now(timezone.utc)
        status = AgentStatus.RUNNING

        output: Any = None
        state: Any = None
        error: AgentError | None = None
        checkpoint_history: list[StateSnapshot] | None = None

        try:
            # Execute Deep Agent
            output = self.deep_agent.invoke(
                input,
                config=config,
            )

            # Default state
            state = output

            # Recover state from checkpoint
            if self.checkpointer is not None:
                snapshot = self.deep_agent.get_state(config)
                state = snapshot.values

                if include_checkpoint_history:
                    checkpoint_history = list(
                        self.deep_agent.get_state_history(config)
                    )

            status = AgentStatus.FINISHED

        except Exception as err:
            error = AgentError.from_exception(err)
            status = AgentStatus.FAILED

        finally:
            finished_at = datetime.now(timezone.utc)

        return self._build_execution_result(
            execution_id=execution_id,
            conversation_id=effective_id,
            status=status,
            output=output,
            state=state,
            error=error,
            checkpoint_history=checkpoint_history,
            started_at=started_at,
            finished_at=finished_at,
        )

    async def arun(
        self,
        input: Any,
        conversation_id: str | None = None,
        include_checkpoint_history: bool = False,
    ) -> AgentExecutionResult:

        execution_id = uuid.uuid4()

        effective_id = self._resolve_conversation_id(
            conversation_id, execution_id
        )
        config = self._get_agent_config(effective_id)

        started_at = datetime.now(timezone.utc)
        status = AgentStatus.RUNNING

        output: Any = None
        state: Any = None
        error: AgentError | None = None
        checkpoint_history: list[StateSnapshot] | None = None

        try:
            # Execute Deep Agent asynchronously
            output = await self.deep_agent.ainvoke(
                input,
                config=config,
            )

            # Default state
            state = output

            # Recover state from checkpoint
            if self.checkpointer is not None:
                snapshot = await self.deep_agent.aget_state(config)
                state = snapshot.values

                if include_checkpoint_history:
                    checkpoint_history = [
                        snapshot
                        async for snapshot in
                        self.deep_agent.aget_state_history(config)
                    ]
            status = AgentStatus.FINISHED

        except Exception as err:
            error = AgentError.from_exception(err)
            status = AgentStatus.FAILED

        finally:
            finished_at = datetime.now(timezone.utc)

        return self._build_execution_result(
            execution_id=execution_id,
            conversation_id=effective_id,
            status=status,
            output=output,
            state=state,
            error=error,
            checkpoint_history=checkpoint_history,
            started_at=started_at,
            finished_at=finished_at,
        )

    # ============================
    # Result
    # ============================

    def _build_execution_result(
        self,
        *,
        execution_id: uuid.UUID,
        conversation_id: str | None,
        status: AgentStatus,
        output: Any,
        state: Any,
        error: AgentError | None,
        checkpoint_history: list[StateSnapshot] | None,
        started_at: datetime,
        finished_at: datetime,
    ) -> AgentExecutionResult:

        history: list[BaseMessage] = []
        structured_response = None

        if isinstance(output, Mapping):
            structured_response = output.get("structured_response")

        # Extract messages from state
        if isinstance(state, Mapping):
            messages = state.get("messages", [])

            if isinstance(messages, (list, tuple)):
                history = [
                    message
                    for message in messages
                    if isinstance(message, BaseMessage)
                ]

        # Last AI message
        last_message = next(
            (
                message
                for message in reversed(history)
                if isinstance(message, AIMessage)
            ),
            None,
        )

        last_value = (
            last_message.content
            if last_message is not None
            else None
        )

        duration_seconds = (
            finished_at - started_at
        ).total_seconds()

        return AgentExecutionResult(
            execution_id=execution_id,
            conversation_id=conversation_id,
            status=status,
            output=output,
            state=state,
            error=error,
            last_value=last_value,
            last_message=last_message,
            history=history,
            checkpoint_history=checkpoint_history,
            started_at=started_at,
            finished_at=finished_at,
            duration_seconds=duration_seconds,
            structured_response=structured_response
        )

    # ============================
    # Configuration
    # ============================

    def _resolve_conversation_id(
        self,
        conversation_id: str | None,
        execution_id: uuid.UUID,
    ) -> str | None:

        if conversation_id:
            return conversation_id

        if self.checkpointer is not None:
            return str(execution_id)

        return None

    def _get_agent_config(
        self,
        conversation_id: str | None = None,
    ) -> RunnableConfig:

        config: RunnableConfig = {
            "recursion_limit": self.RECURSION_LIMIT,
        }

        if self.checkpointer is not None:
            config["configurable"] = {
                "thread_id": conversation_id,
            }

        return config
