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

import json
import os
from pathlib import Path
from threading import Event

import anthropic
import httpx2
import pytest

from usdcraft.pipeline.provider.anthropic import (
    ANTHROPIC_HISTORY_ITEM,
    DEFAULT_ANTHROPIC_BASE_URL,
    DEFAULT_ANTHROPIC_MODEL,
    anthropic_request,
    anthropic_response,
)
from usdcraft.pipeline.provider.client import (
    NvidiaProtocolError,
    NvidiaProviderConfig,
    NvidiaRequestError,
    NvidiaResponsesClient,
    resolve_nvidia_runtime_identity,
    resolve_provider_endpoint,
)

PNG_DATA_URL = "data:image/png;base64,iVBORw0KGgo="
TOOLS = [
    {
        "type": "function",
        "name": "inspect",
        "description": "Inspect the model.",
        "parameters": {"type": "object", "properties": {"index": {"type": "integer"}}},
        "strict": False,
    }
]


def _message(content, *, stop_reason="tool_use", usage=None):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-fable-5-2",
        "content": content,
        "stop_reason": stop_reason,
        "stop_details": None,
        "usage": usage
        or {
            "input_tokens": 10,
            "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 20,
            "output_tokens": 7,
        },
    }


THINKING = {"type": "thinking", "thinking": "", "signature": "sig-1"}


def _config(**kwargs):
    return NvidiaProviderConfig(
        api_key=kwargs.pop("api_key", "sk-ant-test"),
        model=kwargs.pop("model", "claude-fable-5-2"),
        base_url=DEFAULT_ANTHROPIC_BASE_URL,
        api_style="messages",
        endpoint="anthropic",
        **kwargs,
    )


def test_claude_model_selects_the_anthropic_endpoint_without_any_key(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-openai\n", encoding="utf-8")
    before = dict(os.environ)

    config = NvidiaProviderConfig.from_repo(tmp_path, model="claude-fable-5-2")

    assert config.endpoint == "anthropic"
    assert config.api_style == "messages"
    assert config.runtime_source == "anthropic-messages-api"
    assert config.api_key == ""  # the SDK resolves its own credentials
    assert config.base_url == DEFAULT_ANTHROPIC_BASE_URL
    assert resolve_provider_endpoint(tmp_path, model="claude-fable-5-2") == "anthropic"
    assert resolve_provider_endpoint(tmp_path) == "openai"
    assert os.environ == before


def test_anthropic_key_alone_selects_anthropic_with_env_defaults(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "ANTHROPIC_API_KEY=sk-ant-repo\nANTHROPIC_BASE_URL=https://proxy.invalid\n",
        encoding="utf-8",
    )

    config = NvidiaProviderConfig.from_repo(tmp_path)

    assert config.endpoint == "anthropic"
    assert config.model == DEFAULT_ANTHROPIC_MODEL
    assert config.api_key == "sk-ant-repo"
    assert "sk-ant-repo" not in repr(config)
    assert config.base_url == "https://proxy.invalid"
    assert resolve_nvidia_runtime_identity(tmp_path).model == DEFAULT_ANTHROPIC_MODEL
    # An explicit non-Claude model never goes to the Anthropic endpoint.
    assert resolve_provider_endpoint(tmp_path, model="gpt-6.2-astra") == "openai"


def test_anthropic_endpoint_rejects_api_style_and_unknown_effort(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--api-style does not apply"):
        NvidiaProviderConfig.from_repo(
            tmp_path, model="claude-fable-5-2", api_style="chat-completions"
        )
    with pytest.raises(ValueError, match="Anthropic reasoning effort"):
        NvidiaProviderConfig.from_repo(tmp_path, model="claude-fable-5-2", reasoning_effort="none")
    assert (
        NvidiaProviderConfig.from_repo(
            tmp_path, model="claude-fable-5-2", reasoning_effort="xhigh"
        ).reasoning_effort
        == "xhigh"
    )


def test_request_maps_history_tools_images_and_replays_native_content() -> None:
    assistant = [
        THINKING,
        {"type": "tool_use", "id": "toolu_1", "name": "inspect", "input": {"index": 1}},
        {"type": "tool_use", "id": "toolu_2", "name": "inspect", "input": {"index": 2}},
    ]
    canonical = anthropic_response(_message(assistant))["output"]
    history = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "task", "prompt_cache_breakpoint": {}},
                {"type": "input_image", "image_url": PNG_DATA_URL, "detail": "high"},
            ],
        },
        *canonical,
        {"type": "function_call_output", "call_id": "toolu_1", "output": '{"ok":true}'},
        {"type": "function_call_output", "call_id": "toolu_2", "output": '{"ok":false}'},
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "feedback"},
                {"type": "input_image", "image_url": PNG_DATA_URL, "detail": "high"},
            ],
        },
    ]

    request = anthropic_request(
        {
            "model": "claude-fable-5-2",
            "input": history,
            "tools": TOOLS,
            "reasoning": {"effort": "low"},
        }
    )

    assert request["output_config"] == {"effort": "low"}
    assert request["cache_control"] == {"type": "ephemeral"}
    assert request["tools"] == [
        {
            "name": "inspect",
            "input_schema": TOOLS[0]["parameters"],
            "description": "Inspect the model.",
        }
    ]
    image = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
    }
    assert request["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "task"}, image]},
        # Replayed verbatim, thinking signature included.
        {"role": "assistant", "content": assistant},
        # Tool results first, then the feedback in the same user turn.
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"ok":true}'},
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": '{"ok":false}'},
                {"type": "text", "text": "feedback"},
                image,
            ],
        },
    ]
    # Mapping the same history twice yields the same bytes (append-only prefix).
    again = anthropic_request(
        {"model": "claude-fable-5-2", "input": history, "tools": TOOLS, "reasoning": {}}
    )
    assert json.dumps(again["messages"]) == json.dumps(request["messages"])
    assert "output_config" not in again


def test_response_maps_calls_text_and_usage() -> None:
    payload = anthropic_response(
        _message(
            [
                THINKING,
                {"type": "text", "text": "Checking.", "citations": None},
                {"type": "tool_use", "id": "toolu_1", "name": "inspect", "input": {"index": 3}},
            ]
        )
    )

    history_item, *rest = payload["output"]
    assert history_item["type"] == ANTHROPIC_HISTORY_ITEM
    assert "citations" not in history_item["content"][1]
    assert [item["type"] for item in rest] == ["message", "function_call"]
    assert rest[1] == {
        "type": "function_call",
        "call_id": "toolu_1",
        "name": "inspect",
        "arguments": '{"index":3}',
    }
    assert payload["usage"] == {
        "input_tokens": 130,
        "output_tokens": 7,
        "total_tokens": 137,
        "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 20},
    }


def test_mid_output_fallback_keeps_only_work_after_the_boundary() -> None:
    content = [
        {"type": "thinking", "thinking": "", "signature": "declined"},
        {"type": "text", "text": "partial"},
        {"type": "tool_use", "id": "toolu_old", "name": "inspect", "input": {}},
        {
            "type": "fallback",
            "from": {"model": "claude-fable-5-2"},
            "to": {"model": "claude-opus-4-8"},
        },
        {"type": "tool_use", "id": "toolu_new", "name": "inspect", "input": {"index": 1}},
    ]
    payload = anthropic_response(_message(content))

    calls = [item for item in payload["output"] if item["type"] == "function_call"]
    assert [call["call_id"] for call in calls] == ["toolu_new"]
    request = anthropic_request(
        {"model": "claude-fable-5-2", "input": payload["output"], "tools": TOOLS, "reasoning": {}}
    )
    assert [block["type"] for block in request["messages"][0]["content"]] == [
        "text",
        "fallback",
        "tool_use",
    ]


def test_refusal_and_max_tokens_fail_the_turn() -> None:
    client = NvidiaResponsesClient(
        _config(),
        anthropic_stream=lambda **_: (
            _message([], stop_reason="refusal")
            | {"stop_details": {"type": "refusal", "category": "cyber", "explanation": "secret"}}
        ),
    )
    with pytest.raises(NvidiaProtocolError, match="category=cyber") as caught:
        client.create_response(input_items=[{"role": "user", "content": "x"}], tools=TOOLS)
    assert "secret" not in str(caught.value)

    with pytest.raises(ValueError, match="max_tokens"):
        anthropic_response(_message([], stop_reason="max_tokens"))


def test_client_streams_through_the_seam_with_credentials_and_cancellation() -> None:
    calls = []

    def stream(**kwargs):
        calls.append(kwargs)
        return _message(
            [{"type": "tool_use", "id": "toolu_1", "name": "inspect", "input": {"index": 0}}]
        )

    client = NvidiaResponsesClient(_config(reasoning_effort="high"), anthropic_stream=stream)
    response = client.create_response(input_items=[{"role": "user", "content": "go"}], tools=TOOLS)

    assert response.output[1]["call_id"] == "toolu_1"
    assert response.usage["cached_input_tokens"] == 100
    assert calls[0]["api_key"] == "sk-ant-test"
    assert calls[0]["base_url"] == DEFAULT_ANTHROPIC_BASE_URL
    assert calls[0]["params"]["output_config"] == {"effort": "high"}

    cancelled = Event()
    cancelled.set()
    with pytest.raises(NvidiaRequestError) as caught:
        NvidiaResponsesClient(
            _config(), anthropic_stream=stream, cancellation_event=cancelled
        ).create_response(input_items=[{"role": "user", "content": "go"}], tools=TOOLS)
    assert caught.value.error_category == "request_cancelled"


def _status_error(status: int) -> anthropic.APIStatusError:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, request=request, headers={"retry-after": "0"})
    return anthropic.APIStatusError("provider body", response=response, body=None)


def test_client_retries_transient_errors_and_reports_only_the_status() -> None:
    attempts = []

    def flaky(**_kwargs):
        attempts.append(1)
        if len(attempts) < 3:
            raise _status_error(529)
        return _message([{"type": "text", "text": "done"}], stop_reason="end_turn")

    client = NvidiaResponsesClient(_config(), anthropic_stream=flaky, sleep=lambda _s: None)
    assert client.create_response(input_items=[{"role": "user", "content": "go"}], tools=TOOLS)
    assert len(attempts) == 3

    def bad_request(**_kwargs):
        raise _status_error(400)

    with pytest.raises(NvidiaRequestError) as caught:
        NvidiaResponsesClient(_config(), anthropic_stream=bad_request).create_response(
            input_items=[{"role": "user", "content": "go"}], tools=TOOLS
        )
    assert caught.value.http_status == 400
    assert caught.value.error_category == "http_bad_request"
    assert "provider body" not in str(caught.value)
