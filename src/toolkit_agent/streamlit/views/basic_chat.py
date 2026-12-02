"""Reusable chat interface for orchestrators and subagents."""

import json
from collections.abc import Callable
from typing import Any
from uuid import uuid4

import streamlit as st


def _key(chat_id: str, suffix: str) -> str:
    """Keep widget and message keys isolated between chat instances."""
    if not chat_id or not chat_id.strip():
        raise ValueError("chat_id must be a non-empty, unique string")
    return f"agent_chat:{chat_id}:{suffix}"


def _as_markdown(value: Any) -> str:
    if value is None or value == "" or value == []:
        return "No content available."
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(_as_markdown(item))
        return "\n\n".join(filter(None, parts)) or "No content available."
    return f"```json\n{json.dumps(value, ensure_ascii=False, indent=2, default=str)}\n```"


def _get_final_content(result: dict) -> Any:
    if result.get("error"):
        return f"⚠️ Agent error:\n\n{_as_markdown(result['error'])}"

    if result.get("last_value") is not None:
        return result["last_value"]

    last_message = result.get("last_message")
    if isinstance(last_message, dict):
        return last_message.get("content")

    return None


def _render_trace(result: dict) -> None:
    history = result.get("history") or []
    for index, message in enumerate(history, start=1):
        if isinstance(message, dict):
            message_type = message.get("type", "message")
            content = message.get("content")
        else:
            message_type, content = "message", message

        st.caption(f"{index:02d} · {message_type}")
        st.markdown(_as_markdown(content))
        if index < len(history):
            st.divider()


def _render_assistant(chat_id: str, message: dict) -> None:
    result = message["result"]
    history = result.get("history") or []

    show_trace = False
    if history:
        show_trace = st.toggle(
            "🧠 Show agent trace",
            key=_key(chat_id, f"thinking:{message['id']}"),
        )

    if show_trace:
        _render_trace(result)
    else:
        st.markdown(_as_markdown(_get_final_content(result)))

    metadata = []
    if result.get("duration_seconds") is not None:
        metadata.append(f"{result['duration_seconds']:.1f}s")
    if result.get("status") is not None:
        metadata.append(str(result["status"]))
    if metadata:
        st.caption(" · ".join(metadata))


def _clear_chat(chat_id: str) -> None:
    st.session_state[_key(chat_id, "messages")] = []
    st.session_state[_key(chat_id, "session_id")] = uuid4().hex
    thinking_prefix = _key(chat_id, "thinking:")
    for key in list(st.session_state.keys()):
        if key.startswith(thinking_prefix):
            del st.session_state[key]


def render_agent_chat(
    *,
    agent_id: str,
    title: str,
    request_fn: Callable[[str, str], dict],
    instance_id: str | None = None,
    description: str = "Ask questions about your indexed libraries and documentation.",
    input_placeholder: str = "Ask the agent a question...",
    loading_text: str = "Working on your request...",
) -> None:
    """Render one chat UI.

    The API helper receives (prompt, session_id) and returns the result JSON as a dict.

    agent_id identifies the agent; instance_id identifies a particular chat UI.
    Supply a distinct instance_id when displaying multiple UIs for one agent.
    Each render_agent_chat instance should be mounted only once per script run.
    """
    chat_id = instance_id or agent_id
    messages_key = _key(chat_id, "messages")
    if messages_key not in st.session_state:
        st.session_state[messages_key] = []
    session_key = _key(chat_id, "session_id")
    if session_key not in st.session_state:
        st.session_state[session_key] = uuid4().hex

    st.markdown(
        """
        <style>
          .block-container {
              max-width: 930px;
              padding-top: 2rem;
              padding-bottom: 5rem;
          }
          [data-testid="stChatMessage"] { border-radius: 14px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    header, action = st.columns([5, 1], vertical_alignment="center")
    with header:
        st.title(title)
    with action:
        st.button(
            "New chat",
            key=_key(chat_id, "new_chat"),
            on_click=_clear_chat,
            args=(chat_id,),
            use_container_width=True,
        )

    st.caption(description)
    st.divider()

    for message in st.session_state[messages_key]:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                if "result" in message:
                    _render_assistant(chat_id, message)
                else:
                    st.error(message["error"])
            else:
                st.markdown(message["content"])

    prompt = st.chat_input(input_placeholder, key=_key(chat_id, "input"))
    if not prompt:
        return

    st.session_state[messages_key].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner(loading_text):
                result = request_fn(prompt=prompt, session_id=st.session_state[session_key])

            message = {
                "id": uuid4().hex,
                "role": "assistant",
                "result": result,
            }
            st.session_state[messages_key].append(message)
            _render_assistant(chat_id, message)
        except Exception as exc:
            message = {"role": "assistant", "error": f"Agent request failed: {exc}"}
            st.session_state[messages_key].append(message)
            st.error(message["error"])
