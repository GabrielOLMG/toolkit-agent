
import uuid

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage, BaseMessage

from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot
from langgraph.store.base import BaseStore
from langgraph.checkpoint.base import BaseCheckpointSaver

from ...agent_contract.enums import AgentStatus
from ...agent_contract.base_models import AgentError, AgentExecutionResult


class AgentGraphExecutor:
    RECURSION_LIMIT: int = 200

    def __init__(
        self,
        workflow: StateGraph[Any, Any, Any, Any],
        store: BaseStore | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
    ) -> None:
        self.workflow = workflow
        self.store = store
        self.checkpointer = checkpointer

        self.compiled_workflow = self._compile_workflow()

    @property
    def __name__(self) -> str:
        return self.name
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
            output = self.compiled_workflow.invoke(
                input,
                config=config,
            )

            state = output

            if self.checkpointer is not None:
                snapshot = self.compiled_workflow.get_state(config)
                state = snapshot.values

                if include_checkpoint_history:
                    checkpoint_history = list(
                        self.compiled_workflow.get_state_history(config)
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
            output = await self.compiled_workflow.ainvoke(
                input,
                config=config,
            )

            state = output

            if self.checkpointer is not None:
                snapshot = await self.compiled_workflow.aget_state(config)
                state = snapshot.values

                if include_checkpoint_history:
                    checkpoint_history = [
                        snapshot
                        async for snapshot in
                        self.compiled_workflow.aget_state_history(config)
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

        if isinstance(state, Mapping):
            messages = state.get("messages", [])

            if isinstance(messages, (list, tuple)):
                history = [
                    msg for msg in messages
                    if isinstance(msg, BaseMessage)
                ]

        last_message = next(
            (
                msg for msg in reversed(history)
                if isinstance(msg, AIMessage)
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

    def _compile_workflow(
        self,
    ) -> CompiledStateGraph[Any, Any, Any, Any]:

        kwargs: dict[str, Any] = {}

        if self.store is not None:
            kwargs["store"] = self.store

        if self.checkpointer is not None:
            kwargs["checkpointer"] = self.checkpointer

        return self.workflow.compile(**kwargs)
