from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from langgraph.graph import END
from langgraph.types import Command
from langchain_core.messages import AIMessage


StateT = TypeVar("StateT")


class BaseNode(ABC, Generic[StateT]): 

    def __init__(
        self,
        name: str,
        debug: bool = False,
        next_node_default: str = END,
    ) -> None:
        self.name = name
        self.debug = debug
        self.next_node_default = next_node_default

    async def run(self, state: StateT) -> Command[str]:

        # 1. Executar lógica específica
        result = await self._process(state)

        # 2. Decidir próximo nó
        next_node = self._decide_next_node(
            state, result
        )

        # 3. Formatar mensagem
        message = self._format_message(
            state, result, next_node
        )

        # 4. Construir update
        update = self._build_update(
            state=state, result=result, message=message
        )

        # 5. Devolver Command
        goto = END if self.debug else next_node

        return Command(
            update=update,
            goto=goto,
        )

    async def _process(self, state: StateT) -> Any:
        return None

    def _decide_next_node(
        self,
        state: StateT,
        result: Any,
    ) -> str:
        return self.next_node_default

    def _format_message(
        self,
        state: StateT,
        result: Any,
        next_node: str,
    ) -> AIMessage:
        result_text = (
            f"### Result\n{result}\n\n"
            if result is not None
            else ""
        )

        return AIMessage(
            content=(
                f"## Node: {self.name}\n"
                f"{result_text}"
                f"### Next Node\n{next_node}"
            )
        )

    def _build_update(
        self,
        state: StateT,
        result: Any,
        message: AIMessage,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return {"messages": [message]}