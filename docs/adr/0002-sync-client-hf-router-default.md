# ADR 0002: A synchronous client, defaulting to Hugging Face Inference Providers

## Status

Accepted.

## Context

The library needs a chat completions client for the chat agent and the
LLM judge. Two choices had to be made: sync or async, and which endpoint
to point at by default.

Async would match productionevalplatform, which uses asyncio for
concurrent runs. But a library is called from scripts and notebooks,
where an event loop is often absent or already running. Every async
client forces the caller to deal with that. A synchronous client works
everywhere with no ceremony, and evaluation runs are usually
throughput-bound on the model endpoint anyway, not on local concurrency.
If a caller needs concurrency later, they can run agents in threads;
the client holds no shared mutable state that would stop them.

For the default endpoint, the library is built for the Hugging Face
ecosystem: datasets load from the Hub, and the natural model source is
Inference Providers. The router at router.huggingface.co/v1 speaks the
OpenAI chat completions shape, so one client covers it and every other
OpenAI compatible endpoint. The default model is
meta-llama/Llama-3.1-8B-Instruct, a small instruct model that is widely
served on Inference Providers. Both the base URL and the model are
overridable by environment variables, and nothing in the client assumes
Hugging Face beyond the default address.

## Decision

ChatClient is synchronous, built on httpx, with retries on 429 and 5xx
and backoff that honours Retry-After. Configuration comes only from
environment variables (AGENTRUBRICS_API_KEY, AGENTRUBRICS_BASE_URL,
AGENTRUBRICS_MODEL). The default base URL is the Hugging Face Inference
Providers router.

## Consequences

- The library is usable from a plain script with no event loop.
- A live run needs a real key. Without AGENTRUBRICS_API_KEY the client
  refuses to construct, instead of failing halfway through a run.
- Retries are bounded and the client reports rate limits as a distinct
  error, so a caller can tell a slow provider from a broken one.
- Throughput for large runs comes from the caller (threads), not from
  the client. That is a deliberate trade for simplicity.
- The client is constructed with `trust_env=False`, so ambient proxy
  variables cannot silently redirect provider calls. That is not
  theoretical: a malformed `NO_PROXY` entry in a sandbox or CI
  environment makes httpx fail before a single request is made. A proxy
  is only used when one is configured explicitly, through
  `AGENTRUBRICS_PROXY` or `ProviderConfig.proxy`.
