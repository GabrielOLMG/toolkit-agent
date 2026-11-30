from typing import Any
from collections.abc import Callable, Awaitable

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)

from langchain_core.messages import ToolMessage
from langgraph.types import Command


class LoggingMiddleware(AgentMiddleware):

    def __init__(
        self,
        verbose: bool = False,
        max_chars: int = 200,
    ) -> None:
        super().__init__()

        self.verbose = verbose
        self.max_chars = max_chars

    # ============================
    # Helpers
    # ============================

    def _format_content(self, content: Any) -> str:
        if content is None:
            return ""

        if isinstance(content, str):
            text = content

        elif isinstance(content, list):
            parts = []

            for block in content:
                if isinstance(block, str):
                    parts.append(block)

                elif isinstance(block, dict):
                    if block.get("type") == "text":
                        parts.append(str(block.get("text", "")))
                    else:
                        block_type = block.get(
                            "type", "non-text"
                        )
                        parts.append(f"[{block_type}]")

                else:
                    parts.append("[non-text content]")

            text = " ".join(parts)

        elif isinstance(content, bytes):
            text = "[binary content]"

        else:
            text = str(content)

        text = " ".join(text.split())

        if len(text) > self.max_chars:
            return text[:self.max_chars] + "..."

        return text

    # ============================
    # Model Logging
    # ============================

    def _log_input(self, request: ModelRequest) -> None:
        messages = request.messages

        print("\n========== MODEL INPUT ==========")
        print(f"Messages in context: {len(messages)}")

        last_message = messages[-1]

        print(
            f"Last message: "
            f"{last_message.type.upper()}"
        )

        if last_message.type == "human":
            content = self._format_content(
                last_message.content
            )
            print(f"Content: {content}")

        print("=================================\n")

    def _log_output(self, response: ModelResponse) -> None:

        # Apenas respostas com conteúdo textual
        for message in response.result:
            content = self._format_content(
                message.content
            )

            if content:
                print("\n========== MODEL OUTPUT ==========")
                print(
                    f"[{message.type.upper()}] {content}"
                )
                print("==================================\n")

        # Structured output
        if response.structured_response is not None:
            print("\n======= STRUCTURED OUTPUT =======")
            print(
                self._format_content(
                    response.structured_response
                )
            )
            print("=================================\n")

    # ============================
    # Tool Logging
    # ============================

    def _log_tool_input(
        self,
        request: ToolCallRequest,
    ) -> None:

        tool_call = request.tool_call

        print("\n========== TOOL INPUT ==========")
        print(f"Tool: {tool_call.get('name')}")

        args = tool_call.get("args", {})

        print(
            f"Args: {self._format_content(args)}"
        )
        print("================================\n")

    def _log_tool_output(
        self,
        response: ToolMessage | Command[Any],
    ) -> None:

        print("\n========== TOOL OUTPUT ==========")

        if isinstance(response, ToolMessage):
            content = response.content
        else:
            content = str(response)

        print(self._format_content(content))
        print("=================================\n")

    # ============================
    # Error Logging
    # ============================

    def _log_error(self, error: Exception) -> None:
        print("\n========== ERROR ==========")
        print(f"Type: {type(error).__name__}")
        print(f"Message: {error}")
        print("===========================\n")

    # ============================
    # Async Model Call
    # ============================

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[
            [ModelRequest],
            Awaitable[ModelResponse],
        ],
    ) -> ModelResponse:

        if self.verbose:
            self._log_input(request)

        try:
            response = await handler(request)

            if self.verbose:
                self._log_output(response)

            return response

        except Exception as err:
            if self.verbose:
                self._log_error(err)
            raise

    # ============================
    # Async Tool Call
    # ============================

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[
            [ToolCallRequest],
            Awaitable[ToolMessage | Command[Any]],
        ],
    ) -> ToolMessage | Command[Any]:

        if self.verbose:
            self._log_tool_input(request)

        try:
            response = await handler(request)

            if self.verbose:
                self._log_tool_output(response)

            return response

        except Exception as err:
            if self.verbose:
                self._log_error(err)
            raise
