# Provider (API key) runtime

This package runs the Generation and Reconstruction agent through the OpenAI API, an
OpenAI-compatible endpoint, or the Anthropic Messages API (Claude models). The agent's task, tools and checks are the same as on the
Codex arm; only the transport differs.

## Endpoint and model

Set the endpoint in the repository `.env` (copied from [`.env.example`](../../../.env.example)):

| Setting | Default | Use |
| --- | --- | --- |
| `OPENAI_API_KEY` | | API key |
| `OPENAI_MODEL` | `gpt-6.2-astra` | Model |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Endpoint, for example an OpenAI-compatible proxy |
| `ANTHROPIC_API_KEY` | | Anthropic API key; without it the Anthropic SDK uses `ant auth login` |
| `ANTHROPIC_MODEL` | `claude-fable-5-2` | Model when the Anthropic endpoint is selected by its key |
| `ANTHROPIC_BASE_URL` | `https://api.anthropic.com` | Anthropic endpoint |
| `USDCRAFT_MAX_REQUEST_BYTES` | 64 MiB | Largest request sent to the model |

The endpoint is chosen per run: a `claude-*` model (`--model claude-fable-5-2`) always uses the
Anthropic Messages API; otherwise `OPENAI_API_KEY` selects the OpenAI API, then
`ANTHROPIC_API_KEY` the Anthropic API, then `NVIDIA_API_KEY` the NVIDIA inference API. Records
name the endpoint in `provider` (`openai`, `anthropic` or `nvidia`) and the protocol in
`runtime_source` (`anthropic-messages-api` for Claude).

### Claude (Anthropic Messages API)

[`anthropic.py`](anthropic.py) maps the canonical history onto Messages requests sent with the
official `anthropic` SDK, streamed so a long thinking turn never hits an HTTP timeout. The
assistant's native content, thinking blocks included, is replayed unchanged and the history is
append-only, as preserved thinking requires; the growing prefix is prompt-cached. `--reasoning`
sets `output_config.effort` (`low`, `medium`, `high`, `xhigh` or `max`; thinking is adaptive and
always on). On models that support it (Claude Fable 5.2 among them) server-side refusal fallback
(`fallbacks: "default"`) is on, so a safety-classifier decline is re-run on a fallback model in
the same call; a turn the whole chain declines fails the run. `--api-style` does not apply.

On the command line, `--model` and `--reasoning` override the model and reasoning effort, and
`--api-style chat-completions` uses the Chat Completions API instead of the Responses API.

## Limits

- A Generation run has 64 agent turns; a Reconstruction run `--max-turns` (default 80).
- `--timeout` (default 900 s) bounds each model request; a request that times out is retried.
- In a batch, `--run-timeout` (default 1920 s, `0` for none) bounds each row's total time.

## Transport and security

The API key is read only from `.env`; it is never passed on the command line, copied into the
environment or written into a record. Generated `model.py` code is compiled in a separate worker
process that does not hold the key, but it is still trusted local code: it runs
without a sandbox, so only run records from sources you trust. A run's trace keeps its usage and tool calls, not the raw
requests sent to the model.

## Source map

- [`client.py`](client.py): endpoint selection and HTTP transport.
- [`anthropic.py`](anthropic.py): the Anthropic Messages mapping and SDK streaming call.
- [`harness.py`](harness.py): the agent's conversation and tool calls.
- [`../batch.py`](../batch.py), [`../deadline.py`](../deadline.py): batches and per-row deadlines.
