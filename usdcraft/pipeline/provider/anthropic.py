# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Anthropic Messages API mapping for the shared canonical tool history.

The harness keeps one canonical, append-only Responses-shaped history. This module maps it onto a
Messages request on every turn and maps each Messages response back onto canonical items. The
assistant's native ``content`` (including its ``thinking`` blocks and signatures) is kept verbatim
in an ``anthropic_assistant_history`` item and replayed unchanged, which preserved thinking
requires; the ``function_call`` / ``message`` items that follow it exist only for the harness.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from threading import Event
from typing import Any

ANTHROPIC_HISTORY_ITEM = "anthropic_assistant_history"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
DEFAULT_ANTHROPIC_MODEL = "claude-fable-5-2"
# One Author turn may think for a long time before its tool call; the request streams, so a large
# output ceiling does not risk an HTTP timeout.
DEFAULT_ANTHROPIC_MAX_TOKENS = 64000
ANTHROPIC_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
# On a safety-classifier decline the API re-runs the same request on a fallback model it picks by
# refusal category, inside the same call. Only these models accept server-side fallbacks.
SERVER_SIDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_SERVER_SIDE_FALLBACK_MODELS = (
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-mythos-5-2",
    "claude-mythos-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
)
# Blocks before the last ``fallback`` block that may be echoed back after a mid-output fallback;
# every other block type before that boundary (thinking, tool_use, ...) is omitted.
_ECHOED_BEFORE_FALLBACK = frozenset({"text", "fallback"})


class AnthropicRefusalError(ValueError):
    """The model (and every fallback model) declined the request (``stop_reason: refusal``)."""

    def __init__(self, category: str | None) -> None:
        # Only the enumerated category is kept; the explanation text is model-controlled.
        safe = category if isinstance(category, str) and category.isidentifier() else None
        super().__init__(
            "Anthropic model declined the request (stop_reason=refusal"
            + (f", category={safe}" if safe else "")
            + ")."
        )
        self.category = safe


def is_anthropic_model(model: str | None) -> bool:
    return str(model or "").strip().lower().startswith("claude-")


def supports_server_side_fallback(model: str) -> bool:
    return model in _SERVER_SIDE_FALLBACK_MODELS


def anthropic_request(
    payload: Mapping[str, Any],
    *,
    max_tokens: int = DEFAULT_ANTHROPIC_MAX_TOKENS,
) -> dict[str, Any]:
    """Map one canonical request payload (as built by the Provider client) to Messages params."""

    messages: list[dict[str, Any]] = []

    def push(role: str, blocks: Sequence[dict[str, Any]]) -> None:
        if not blocks:
            return
        # Tool results and the feedback images that follow them travel in one user turn, tool
        # results first, as the Messages API requires.
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": role, "content": list(blocks)})

    native_assistant = False
    for item in payload["input"]:
        kind = item.get("type")
        if kind == ANTHROPIC_HISTORY_ITEM:
            push("assistant", _echo_content(item["content"]))
            native_assistant = True
            continue
        if native_assistant and kind in {"function_call", "message", "reasoning"}:
            continue
        if kind == "function_call_output":
            native_assistant = False
            push(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": item["call_id"],
                        "content": item["output"],
                    }
                ],
            )
        elif kind == "function_call":
            push(
                "assistant",
                [
                    {
                        "type": "tool_use",
                        "id": item["call_id"],
                        "name": item["name"],
                        "input": json.loads(item["arguments"]),
                    }
                ],
            )
        elif "role" in item:
            native_assistant = False
            role = item["role"]
            if role not in {"user", "assistant"}:
                raise ValueError("Unsupported Messages history role")
            push(role, _content_blocks(item.get("content", "")))
        else:
            raise ValueError("Unsupported Messages history item")

    request: dict[str, Any] = {
        "model": payload["model"],
        "max_tokens": max_tokens,
        "messages": messages,
        "tools": [_tool(tool) for tool in payload["tools"]],
        # Cache the growing conversation prefix: the harness resends the full history every turn.
        "cache_control": {"type": "ephemeral"},
    }
    instructions = payload.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        request["system"] = instructions
    effort = payload.get("reasoning", {}).get("effort")
    if effort and effort != "provider-default":
        request["output_config"] = {"effort": effort}
    return request


def anthropic_response(message: Mapping[str, Any]) -> dict[str, Any]:
    """Map one Messages response (as a JSON dict) to the canonical Responses-shaped payload."""

    stop_reason = message.get("stop_reason")
    if stop_reason == "refusal":
        details = message.get("stop_details")
        category = details.get("category") if isinstance(details, dict) else None
        raise AnthropicRefusalError(category)
    if stop_reason == "max_tokens":
        # A turn cut off mid-way may hold an incomplete tool call; do not run or replay it.
        raise ValueError("Anthropic response reached max_tokens before the turn finished")
    raw_content = message.get("content")
    if not isinstance(raw_content, list):
        raise ValueError("Expected a Messages content list")
    content = [_without_nulls(block) for block in raw_content]
    if not all(isinstance(block, dict) and isinstance(block.get("type"), str) for block in content):
        raise ValueError("Malformed Messages content block")

    boundary = _last_fallback_index(content)
    output: list[dict[str, Any]] = [{"type": ANTHROPIC_HISTORY_ITEM, "content": content}]
    for index, block in enumerate(content):
        # Work before the last fallback boundary was declined; only what follows it counts.
        if index < boundary:
            continue
        kind = block["type"]
        if kind == "tool_use":
            call_id, name, arguments = block.get("id"), block.get("name"), block.get("input")
            if not (isinstance(call_id, str) and call_id and isinstance(name, str) and name):
                raise ValueError("Malformed Messages tool_use block")
            output.append(
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": json.dumps(
                        arguments if arguments is not None else {},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                }
            )
        elif kind == "text" and isinstance(block.get("text"), str) and block["text"]:
            output.append(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": block["text"]}],
                }
            )

    raw_usage = message.get("usage")
    usage: Mapping[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    uncached = _count(usage.get("input_tokens"))
    cache_read = _count(usage.get("cache_read_input_tokens"))
    cache_write = _count(usage.get("cache_creation_input_tokens"))
    output_tokens = _count(usage.get("output_tokens"))
    input_tokens = uncached + cache_read + cache_write
    return {
        "id": message.get("id"),
        "status": "completed" if stop_reason in {"end_turn", "tool_use"} else "incomplete",
        "output": output,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_tokens_details": {
                "cached_tokens": cache_read,
                "cache_write_tokens": cache_write,
            },
        },
    }


def stream_anthropic_message(
    *,
    api_key: str | None,
    base_url: str,
    timeout_seconds: float | None,
    params: Mapping[str, Any],
    cancellation_event: Event | None,
    on_cancelled: Callable[[], BaseException],
) -> dict[str, Any]:
    """Stream one Messages request with the official SDK and return the final message as JSON.

    The SDK makes no retries of its own (``max_retries=0``): the Provider client owns the retry
    loop, so a mid-stream failure, a 429 and a 5xx share one cancellation-aware backoff. Streaming
    lets the Batch coordinator cancel between events and keeps a long thinking turn from hitting
    an HTTP timeout.
    """

    import anthropic

    client = anthropic.Anthropic(
        # ``None`` lets the SDK resolve its own credentials (`ant auth login` profile, or
        # ANTHROPIC_API_KEY in the process environment).
        api_key=api_key or None,
        base_url=base_url,
        timeout=timeout_seconds,
        max_retries=0,
    )
    request = dict(params)
    betas: list[str] = []
    if supports_server_side_fallback(str(request["model"])):
        betas.append(SERVER_SIDE_FALLBACK_BETA)
        request["fallbacks"] = "default"
    with client.beta.messages.stream(**request, betas=betas) as stream:
        for _event in stream:
            if cancellation_event is not None and cancellation_event.is_set():
                raise on_cancelled()
        message = stream.get_final_message()
    return message.to_dict(mode="json")


def _tool(tool: Mapping[str, Any]) -> dict[str, Any]:
    if tool.get("type", "function") != "function":
        raise ValueError("Only function tools map to the Messages API")
    mapped: dict[str, Any] = {
        "name": tool["name"],
        "input_schema": tool.get("parameters") or {"type": "object", "properties": {}},
    }
    if tool.get("description"):
        mapped["description"] = tool["description"]
    return mapped


def _content_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks: list[dict[str, Any]] = []
    for part in content:
        kind = part.get("type")
        if kind in {"input_text", "output_text"}:
            if part["text"]:
                blocks.append({"type": "text", "text": part["text"]})
        elif kind == "input_image":
            blocks.append(_image_block(part["image_url"]))
        else:
            raise ValueError("Unsupported Messages content type")
    return blocks


def _image_block(data_url: str) -> dict[str, Any]:
    header, separator, data = str(data_url).partition(",")
    if not separator or not header.startswith("data:") or not header.endswith(";base64"):
        raise ValueError("Messages images must be base64 data URLs")
    media_type = header[len("data:") : -len(";base64")]
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": data},
    }


def _echo_content(content: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Replay a stored assistant turn; drop declined work before the last fallback boundary."""

    boundary = _last_fallback_index(content)
    return [
        dict(block)
        for index, block in enumerate(content)
        if index >= boundary or block.get("type") in _ECHOED_BEFORE_FALLBACK
    ]


def _last_fallback_index(content: Sequence[Mapping[str, Any]]) -> int:
    indexes = [index for index, block in enumerate(content) if block.get("type") == "fallback"]
    return indexes[-1] if indexes else -1


def _without_nulls(block: Any) -> Any:
    """Drop a block's top-level ``null`` fields (unset response-only fields); nested values, such as
    tool inputs, stay byte-for-byte as the model produced them."""

    if isinstance(block, dict):
        return {key: child for key, child in block.items() if child is not None}
    return block


def _count(value: Any) -> int:
    return value if type(value) is int and value >= 0 else 0


__all__ = [
    "ANTHROPIC_EFFORTS",
    "ANTHROPIC_HISTORY_ITEM",
    "AnthropicRefusalError",
    "DEFAULT_ANTHROPIC_BASE_URL",
    "DEFAULT_ANTHROPIC_MAX_TOKENS",
    "DEFAULT_ANTHROPIC_MODEL",
    "SERVER_SIDE_FALLBACK_BETA",
    "anthropic_request",
    "anthropic_response",
    "is_anthropic_model",
    "stream_anthropic_message",
    "supports_server_side_fallback",
]
