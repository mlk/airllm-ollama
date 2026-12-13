# AirLLM Ollama API Wrapper (`airllm-ollama`)

## Executive Summary

The **AirLLM Ollama API Wrapper** is a lightweight, high-precision service that exposes a standard [Ollama REST API](https://github.com/ollama/ollama) interface powered by **[AirLLM](https://github.com/lyzhang1999/AirLLM)** execution under the hood. 

In microservice architectures or multi-agent AI pipelines, downstream applications often need to dynamically choose between **speed** (low latency, lower accuracy) and **capability/accuracy** (high parameter count, exact reasoning) on a per-request basis. By providing a transparent API surface compatible with standard Ollama client SDKs, this wrapper allows client applications to switch backends effortlessly—simply by toggling the target URL between a standard Ollama instance and this AirLLM wrapper—without changing any business logic or serialization code. The model name in the request has to be the one the target backend serves; `GET /api/tags` reports it.

---

## Key Features

* **Transparent Ollama API Compatibility:** Implements core Ollama endpoints (`/api/generate`, `/api/chat`, `/api/tags`) to ensure full drop-in compatibility with existing Ollama software, client libraries, and SDKs.
* **Layered AirLLM Execution:** Leverages AirLLM’s layer-wise inference memory management to run large-parameter models locally on constrained hardware.
* **Single-Model Specialization:** Optimized for single-model deployment, reducing memory overhead and startup complexity.
* **Network & Timeout Optimized:** Built for same-network internal microservice communication where clients manage execution timeouts appropriate for AirLLM inference speeds.
* **Production-Grade Codebase:** Enforces high code quality standards out of the box, including full static type checking (`mypy`), strict linting (`ruff`), and $\ge 80\%$ unit/integration test coverage.

---

## Architectural Context

```mermaid
flowchart TD
    subgraph app["Client Application<br/>(the routing lives here)"]
        router{"Chooses the backend<br/>per request"}
    end

    subgraph repo["airllm-ollama (this repository)"]
        api["Ollama-compatible API<br/>/api/tags · /api/generate · /api/chat"]
        engine["AirLLM Engine<br/>layer-wise inference"]
        api --> engine
    end

    subgraph external["External service"]
        ollama["Standard Ollama API"]
    end

    router -->|"High Speed / Draft"| ollama
    router -->|"High Accuracy / Complex"| api
```

**The routing is not part of this service.** The client application decides per
request whether a prompt needs the speed of a standard Ollama node or the
accuracy of a large model served by AirLLM. This repository provides the
"High Accuracy / Complex" branch of that decision — an Ollama-compatible API in
front of an AirLLM engine. Switching backends is a matter of the base URL and
of the model name the backend serves: this service serves exactly one model
and answers a request for another one with a `404`.

---

## Getting Started

### Prerequisites

* [uv](https://docs.astral.sh/uv/) (dependency manager; installs the Python interpreter for you)
* Python 3.11+ (managed automatically via `uv python install`)

### Installation

```bash
# Install the pinned dependencies from uv.lock
uv sync --dev

# Install the AirLLM runtime (pulls in torch/transformers, ~130 MB for torch
# alone on macOS arm64; the model weights are a separate download).
# On macOS the extra also installs Apple's MLX framework, which AirLLM
# imports but does not depend on.
uv sync --dev --extra airllm
```

### Choosing a model (smallest download first)

The server serves **one** model. The default is deliberately the smallest
checkpoint that exercises the full request path:

| Model | Weights | Loads on | Notes |
| --- | --- | --- | --- |
| `hf-internal-testing/tiny-random-LlamaForCausalLM` | **4.1 MB** | everywhere | Random weights — smoke tests only. **Default.** |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 269 MB | Linux, Windows | Smallest *trained* Llama-architecture instruct model — **ties its embeddings, so the MLX backend of macOS cannot load it** (see below). |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | 2.2 GB | everywhere | Llama-architecture chat model. |
| `Qwen/Qwen2.5-0.5B-Instruct` | 988 MB | Linux, Windows | Better quality, still small — **not a Llama architecture, so it needs the torch backend**. |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | 16 GB | everywhere | Llama-3.1, ungated. The quality/size sweet spot for a machine with a GPU. |

> **On macOS** AirLLM uses Apple's MLX backend, which always loads the output
> head (`lm_head`) of the checkpoint. A model that **ties its embeddings**
> (`tie_word_embeddings: true` in its config) has no head of its own — every
> SmolLM2 model ties them — so the backend cannot load it. The service refuses
> such a checkpoint with a clear error; [untie it](#a-model-that-ties-its-embeddings)
> or pick a model whose head is not tied.

**Where to change it**

* Per install / per run — environment variable, `.env` file or command line
  argument:
  `AIRLLM_OLLAMA_MODEL_NAME=HuggingFaceTB/SmolLM2-135M-Instruct`
* Code default — `DEFAULT_MODEL_NAME` in `src/airllm_ollama/config.py`
* Local checkpoint (no download at all) — `AIRLLM_OLLAMA_MODEL_PATH=/path/to/checkpoint`

The command line arguments of the entry point win over the environment
variables and over the `.env` file:

```bash
uv run --extra airllm python -m airllm_ollama \
  --model-path models/smollm2-1.7b-instruct --model smollm2:1.7b --device cuda:0
```

### Downloading only what you need

AirLLM's own bootstrap downloads *every* file of the repository except the
weights — for `SmolLM2-135M-Instruct` that is **1.9 GB of ONNX exports** on top
of the 269 MB of weights. The `download-model` command fetches only the files
a checkpoint is made of — the configuration, the tokenizer and the weights —
and the service then splits the local checkpoint and downloads nothing:

```bash
# Fetch the checkpoint (~6.5 MB for the tiny model)
uv run download-model \
  --model hf-internal-testing/tiny-random-LlamaForCausalLM \
  --path models/tiny-random-llama

# The command prints the command that serves it
uv run --extra airllm python -m airllm_ollama \
  --model-path models/tiny-random-llama \
  --model hf-internal-testing/tiny-random-LlamaForCausalLM
```

The command works on every platform, and it reports what it downloaded:

```
Downloaded hf-internal-testing/tiny-random-LlamaForCausalLM to models/tiny-random-llama (6.5 MB)
  config.json
  generation_config.json
  model.safetensors
  special_tokens_map.json
  tokenizer.json
  tokenizer.model
  tokenizer_config.json
```

Swap the repository for `HuggingFaceTB/SmolLM2-135M-Instruct` (≈ 272 MB with
this filter) when you want real completions. AirLLM additionally writes one
shard per layer next to the checkpoint; set
`AIRLLM_OLLAMA_LAYER_SHARDS_SAVING_PATH` to relocate them.

* A model that needs more files than the default ones (a `*.bin` checkpoint,
  for example) takes them with `--include "*.bin"`.
* A private or gated model needs a token: set `HF_TOKEN` to the token of an
  account with access to it.
* The Hugging Face cache can live on another drive with `HF_HOME`.

### A model that ties its embeddings

A model that ties its embeddings (`tie_word_embeddings: true` in its config)
shares one matrix between the input embedding and the output head — there is
no `lm_head.weight` of its own. AirLLM's **MLX backend** (macOS) always loads
the head, so it cannot load such a checkpoint; the service refuses it with a
clear error instead of failing later with a message about a missing file.

The torch backends (Linux, Windows) tie the embeddings themselves, so the model
loads there as it is.

To use a tied model on macOS, give the head its own tensor. The checkpoint
becomes a normal two-file checkpoint, and AirLLM splits it like any other:

```bash
uv run --extra airllm python - <<'PY'
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

checkpoint = Path("models/smollm2-1.7b-instruct")
original = checkpoint / "model.safetensors"
first = checkpoint / "model-00001-of-00002.safetensors"
second = checkpoint / "model-00002-of-00002.safetensors"

with safe_open(str(original), framework="pt") as weights:
    names = list(weights.keys())
    embed = weights.get_tensor("model.embed_tokens.weight")

# The head becomes a tensor of its own: a copy of the embedding matrix.
save_file({"lm_head.weight": embed.clone()}, str(second))
os.rename(original, first)

weight_map = {name: first.name for name in names}
weight_map["lm_head.weight"] = second.name
(checkpoint / "model.safetensors.index.json").write_text(
    json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map})
)
print("untied:", first.name, "+", second.name)
PY
```

The size grows by the head alone (201 MB for SmolLM2-1.7B). Delete the
`splitted_model` directory of the checkpoint afterwards, so that AirLLM splits
the untied checkpoint again.

### Running the application locally

```bash
# Start the API server on http://127.0.0.1:8000
# The extra is needed for inference; without it the API still answers, but
# every generation fails with a 503.
uv run --extra airllm uvicorn airllm_ollama.main:app --reload

# ...or via the module entry point (the arguments win over the environment)
uv run --extra airllm python -m airllm_ollama --model-path models/tinyllama --model tinyllama:1.1b

# Verify the service is alive
curl http://127.0.0.1:8000/health
```

The server listens on port **8000** (uvicorn's default). Ollama's own port
11434 is available with `AIRLLM_OLLAMA_PORT=11434` — but a local Ollama
already occupies it.

Configuration is read from environment variables prefixed with `AIRLLM_OLLAMA_`
(see `.env.example`):

| Variable | Default | Description |
| --- | --- | --- |
| `AIRLLM_OLLAMA_APP_NAME` | `airllm-ollama` | Name of the service (title of the OpenAPI schema) |
| `AIRLLM_OLLAMA_HOST` | `127.0.0.1` | Server bind address |
| `AIRLLM_OLLAMA_PORT` | `8000` | Server port |
| `AIRLLM_OLLAMA_LOG_LEVEL` | `INFO` | Uvicorn log level |
| `AIRLLM_OLLAMA_MODEL_NAME` | `hf-internal-testing/tiny-random-LlamaForCausalLM` | Name of the single served model |
| `AIRLLM_OLLAMA_MODEL_PATH` | _(empty)_ | Local checkpoint path; empty means "fetch `<model name>` from Hugging Face" |
| `AIRLLM_OLLAMA_DEVICE` | `cuda:0` | Device passed to AirLLM (ignored by the MLX backend) |
| `AIRLLM_OLLAMA_MAX_SEQ_LEN` | `512` | Maximum context length |
| `AIRLLM_OLLAMA_LAYER_SHARDS_SAVING_PATH` | _(empty)_ | Where AirLLM stores the per-layer shards |
| `AIRLLM_OLLAMA_KEEP_ALIVE` | _(empty)_ | Default lifetime of the loaded model (e.g. `5m`); empty keeps it loaded |
| `AIRLLM_OLLAMA_STREAM_FORMAT` | `ndjson` | Framing of the streaming responses: `ndjson` (like Ollama) or `sse` |
| `AIRLLM_OLLAMA_DECISION_TEMPLATE` | `Context: {state}\nChoices: {choices}\nSelected Option:` | The prompt template of the decision models (`POST /v1/systemone`) |
| `AIRLLM_OLLAMA_CAPABILITIES` | `completion` | The capabilities of the served model, comma separated: `completion` for a model that generates text, `decision` for a decision model, `tools` for a model that calls functions (see "Tool calls") |

A `.env` file overrides every one of these values. If yours still sets a
variable that has a new default, remove the line to pick the default up again.

### On Windows

The steps are the same on every platform; only the shell and the device
differ. AirLLM uses its **torch** backend on Windows (the MLX backend is macOS
only), so a checkpoint that ties its embeddings works there as it is.

```powershell
# 1. Install the runtime (the PyPI wheel of torch is the CPU build, 127 MB)
uv sync --dev --extra airllm

# 2. Fetch a checkpoint — the same command as everywhere else
uv run download-model -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -p models/tinyllama-1.1b-chat

# 3. Serve it — the arguments save the environment variables
uv run --extra airllm python -m airllm_ollama `
  --model-path models/tinyllama-1.1b-chat `
  --model tinyllama:1.1b `
  --device cuda:0
```

* **The environment variables** are set with `$env:NAME = "value"` in
  PowerShell (`$env:AIRLLM_OLLAMA_MODEL_PATH = "C:\models\tinyllama"`), and
  they are *process* variables: they are gone when the shell closes. The
  command line arguments avoid that.
* **The device** is `cuda:0` by default; a machine without an NVIDIA GPU needs
  `--device cpu` (slow, but it works).
* **A GPU needs the CUDA build of torch**: the wheel of PyPI is the CPU one.
  Install it first, and the extra will keep it:
  `uv pip install torch --index-url https://download.pytorch.org/whl/cu124`.
* **The paths** use `C:\models\...` — quote them, the backslash is an escape
  character in some shells.

### API

The `/api/*` routes mirror Ollama's REST interface, so standard Ollama clients
work against this service unchanged. The `/v1/*` routes mirror the OpenAI API,
so that the official OpenAI client can be pointed at this service.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Plain-text announcement: `airllm-ollama is running` (or `kinda running` without the AirLLM runtime) |
| `GET` | `/health` | Liveness probe; `model_loaded` tells whether the weights are in memory |
| `GET` | `/api/version` | Server version, as in Ollama |
| `GET` | `/api/tags` | The single served model with its metadata, as in Ollama |
| `POST` | `/api/show` | The details of the served model, as in Ollama |
| `GET` | `/api/ps` | The models that are currently loaded, as in Ollama |
| `POST` | `/api/generate` | Completion, as in Ollama (streaming and non-streaming) |
| `POST` | `/api/chat` | Chat completion, as in Ollama (streaming and non-streaming) |
| `POST` | `/api/pull`, `/api/push`, `/api/create`, `/api/copy`, `DELETE /api/delete` | Model management, as in Ollama — always `501`, this service serves a single model |
| `POST` | `/api/blobs/{digest}` | The files of a model, as in Ollama — always `501`, this service stores no files |
| `HEAD` | `/api/blobs/{digest}` | The same, without a body — always `501` |
| `POST` | `/api/embed`, `/api/embeddings` | Embeddings, as in Ollama — always `501`, this service generates text |
| `GET` | `/v1/models` | The served model, in the OpenAI format |
| `GET` | `/v1/models/{model_id}` | A single model, in the OpenAI format |
| `POST` | `/v1/chat/completions` | Chat completion, in the OpenAI format (streaming and non-streaming) |
| `POST` | `/v1/completions` | Text completion, in the OpenAI format (streaming and non-streaming) |
| `POST` | `/v1/embeddings` | Embeddings, in the OpenAI format — always `501`, this service generates text |
| `POST` | `/v1/systemone` | The decision models — a choice, a yes/no or a score about a text |
| `GET` | `/docs` | Interactive OpenAPI documentation |

```bash
curl http://127.0.0.1:8000/api/tags
```

```json
{
  "models": [
    {
      "name": "hf-internal-testing/tiny-random-LlamaForCausalLM",
      "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
      "modified_at": "2026-10-23T11:29:33.028910Z",
      "size": 4194304,
      "digest": "sha256:35bac10d539b472e8d971660006ffc27ba2736cdf74da9c0a3722603596df9ec",
      "details": {
        "parent_model": "",
        "format": "safetensors",
        "family": "llama",
        "families": ["llama"],
        "parameter_size": "135M",
        "quantization_level": "",
        "context_length": 512
      },
      "capabilities": ["completion"]
    }
  ]
}
```

`/api/tags` derives its metadata from the **local** checkpoint only — size,
`sha256` digest, architecture family and parameter count (read from the
safetensors header). Nothing is ever downloaded to answer it; a model that has
not been fetched yet is listed with empty metadata.

The `capabilities` of the model are `["completion"]`: the service generates
text, and the chat endpoint is a completion — Ollama has no `chat` capability.
The other capabilities (`vision`, `embedding`) come with the features that are
not implemented yet.

A **decision model** — the kind of `POST /v1/systemone` uses — reports
`["decision"]`, and a **tool-calling model** reports `tools`. The service
cannot tell those apart from a plain completion model (they are ordinary
causal language models), so the capability is configured:

```bash
export AIRLLM_OLLAMA_CAPABILITIES=decision
# or, for a tool-calling model
export AIRLLM_OLLAMA_CAPABILITIES=completion,tools
# ...or, on the command line
uv run --extra airllm python -m airllm_ollama --capabilities decision
```

The value is a comma separated list, so a model that does both reports
`completion,decision`. `tools` is the same capability Ollama reports for
tool-calling models; `decision` is an extension of this service — a client
that does not know it ignores it.

`POST /api/show` answers the details of that model, in the shape Ollama uses:

```bash
curl http://127.0.0.1:8000/api/show -d '{"model": "hf-internal-testing/tiny-random-LlamaForCausalLM"}'
```

```json
{
  "modelfile": "# Modelfile generated by \"airllm-ollama show\"\n…\nFROM /path/to/checkpoint\nTEMPLATE \"\"\"…\"\"\"\nPARAMETER num_ctx 512\n",
  "parameters": "num_ctx                         512\n",
  "template": "…",
  "details": {"parent_model": "", "format": "safetensors", "family": "llama", "families": ["llama"], "parameter_size": "135M", "quantization_level": "", "context_length": 512},
  "model_info": {"model_type": "llama", "general.architecture": "llama", "general.parameter_count": 135000000},
  "capabilities": ["completion"]
}
```

A checkpoint does not hold a `Modelfile`, so the service describes the model it
serves — the way `ollama show` does it.

`GET /api/ps` answers the models that are currently loaded. The model is
loaded lazily, so the list is empty until the first request:

```bash
curl http://127.0.0.1:8000/api/ps
```

```json
{
  "models": [
    {
      "name": "hf-internal-testing/tiny-random-LlamaForCausalLM",
      "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
      "size": 4194304,
      "digest": "sha256:35bac10d539b472e8d971660006ffc27ba2736cdf74da9c0a3722603596df9ec",
      "details": {"…": "…"},
      "expires_at": "2026-10-25T08:00:00Z",
      "size_vram": 0
    }
  ]
}
```

`expires_at` is the moment the model will be unloaded (`AIRLLM_OLLAMA_KEEP_ALIVE`).
`size_vram` is `0`: AirLLM streams the model layer by layer, so the weights are
never in the memory of the device at once.

### Generating

```bash
curl http://127.0.0.1:8000/api/generate \
  -H 'Content-Type: application/json' \
  -d '{
        "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
        "prompt": "Why is the sky blue?",
        "options": {"temperature": 0.7, "num_predict": 128}
      }'
```

```json
{
  "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
  "created_at": "2026-10-23T11:45:10.123456Z",
  "response": "The sky is blue because...",
  "done": true,
  "done_reason": "stop",
  "total_duration": 812345678,
  "load_duration": 402345678,
  "prompt_eval_count": 6,
  "prompt_eval_duration": 1200000,
  "eval_count": 24,
  "eval_duration": 408945678
}
```

With `stream: true` the answer is streamed: one JSON object per line, each
one a partial answer, the last one carrying the timings and `done: true` — the
format Ollama uses (`application/x-ndjson`). The official Ollama clients parse
the response line by line, so this is the default; Server-Sent Events can be
selected with `AIRLLM_OLLAMA_STREAM_FORMAT=sse`.

```bash
curl -N http://127.0.0.1:8000/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model": "...", "prompt": "Why is the sky blue?", "stream": true}'
```

```
{"model":"...","created_at":"...","response":"The ","done":false}
{"model":"...","created_at":"...","response":"sky is ","done":false}
{"model":"...","created_at":"...","response":"blue.","done":false}
{"model":"...","created_at":"...","response":"","done":true,"done_reason":"stop", ...}
```

A client that disconnects while the stream is open stops the generation: the
model is free again after the next token, instead of generating an answer
nobody waits for. The stop sequences of `options.stop` end the generation the
same way — the model stops as soon as it produced one of them.

> **On macOS** AirLLM uses Apple's MLX backend, which does not know the
> stopping criteria of `transformers`: the answer is cut at the stop sequence
> as before, but the model keeps generating until it is done, and a client that
> disconnects does not stop the generation. On the torch backends (Linux and
> Windows) the model stops at the next token.

| Ollama request field | Behaviour |
| --- | --- |
| `model` | Required; an unknown model is answered with `404` and `{"error": "..."}` |
| `prompt` | The text to complete |
| `system` | Rendered with the chat template of the model, like `/api/chat` does; models without a template get the system message in front of the prompt |
| `options.temperature` / `top_p` / `top_k` | Applied (and sampling is enabled) |
| `options.num_predict` | Mapped to the number of generated tokens |
| `options.num_ctx` | Mapped to the maximum sequence length |
| `options.repeat_penalty` | Mapped to the repetition penalty |
| `options.stop` | The generation ends at the first stop sequence: the model stops there and the response is cut |
| `options.seed`, `mirostat*`, `presence_penalty`, `frequency_penalty` | Accepted, but not applied (no llama.cpp sampler) |
| `keep_alive` | Unloads the model after the given idle time (`"30s"`, `"5m"`, `"1h"`, `"0"`). Without it the model stays in memory, because reloading an AirLLM checkpoint is expensive. A service-wide default can be set with `AIRLLM_OLLAMA_KEEP_ALIVE` |
| `raw` | Sends the prompt unchanged, without the chat template (like Ollama). The system message is dropped |
| `format`, `template`, `context`, `suffix` | Accepted, but not applied |

The prompt is rendered with the **chat template of the model**
(`tokenizer.apply_chat_template`), like Ollama does it — the template is
applied to every prompt, not only to the ones with a system message. A model
without a template gets the prompt with the system message in front of it
(`"Be terse.\n\nWhy is the sky blue?"`).

Errors follow Ollama's format: `404` for an unknown model, `503` when the
model cannot be loaded (or when a generation fails because of the checkpoint)
and `400` for an invalid request body.

### Endpoints that are not implemented

Two groups of Ollama's endpoints are exposed, but always answer
`501 Not Implemented` — a client gets a clear answer instead of a "not found".

**The model registry.** Ollama pulls models, pushes them, creates them from a
`Modelfile`, copies them and deletes them. This service serves a single,
pre-configured model — it has no registry:

```bash
curl http://127.0.0.1:8000/api/pull -d '{"model": "llama3.2"}'
```

```json
{
  "error": "This service serves a single, pre-configured model (AIRLLM_OLLAMA_MODEL_NAME); it cannot pull models."
}
```

To serve another model, set `AIRLLM_OLLAMA_MODEL_NAME` (and
`AIRLLM_OLLAMA_MODEL_PATH` for a local checkpoint).

**The blobs.** Ollama stores the files of a model, so that a model can be
created from them (`POST /api/blobs/:digest` uploads a file, `HEAD
/api/blobs/:digest` checks one). This service stores no files:

```bash
curl http://127.0.0.1:8000/api/blobs/sha256:0123 --data-binary @model.gguf
```

```json
{
  "error": "This service serves a single, pre-configured model; it cannot push the files of a model."
}
```

A `HEAD` answer has no body, so the status code is the whole answer there.

**The embeddings.** Ollama answers with the embedding of a text
(`POST /api/embed`, and the legacy `POST /api/embeddings`). This service
generates text — it does not produce embeddings:

```bash
curl http://127.0.0.1:8000/api/embed -d '{"model": "nomic-embed-text", "input": "a text"}'
```

```json
{
  "error": "This service generates text; it does not produce embeddings."
}
```

### Chatting

```bash
curl http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
        "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
        "messages": [
          {"role": "system", "content": "You are terse."},
          {"role": "user", "content": "Why is the sky blue?"}
        ]
      }'
```

```json
{
  "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
  "created_at": "2026-10-23T12:00:19.123456Z",
  "message": {"role": "assistant", "content": "Rayleigh scattering."},
  "done": true,
  "done_reason": "stop",
  "total_duration": 812345678,
  "load_duration": 402345678,
  "prompt_eval_count": 12,
  "prompt_eval_duration": 1200000,
  "eval_count": 6,
  "eval_duration": 408945678
}
```

The history is rendered with the **chat template of the model**
(`tokenizer.apply_chat_template`). The template is the single source of truth
for the format: it renders the special tokens of the model itself (Llama 3
starts its chat with `<|begin_of_text|>`), so the rendered text is tokenized
without adding them a second time. Base models have no template — for them the
history is flattened into a plain transcript:

```
System: You are terse.

User: Why is the sky blue?

Assistant:
```

A template without support for the `system` role (Gemma, older Mistral
versions) refuses the history. It is then asked a second time, with the system
message merged into the first user turn (`"You are terse.\n\nWhy is the sky
blue?"`) — the model keeps its own format instead of getting a transcript.

`prompt_eval_count` counts the tokens of the rendered prompt. Since the prompt
is not tokenized twice, that count is one **lower** than it was before the
double BOS token was removed — the number is the correct one now.

`options`, `keep_alive` and `stream` behave exactly like in `/api/generate`.

#### Tool calls

A model that was trained for function calling can call the tools the client
offers. Send the tools alongside the messages; the model then answers with a
`<tool_call>` block, which the service reports as `tool_calls` on the
assistant message:

```bash
curl http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
        "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [
          {"type": "function",
           "function": {
             "name": "get_weather",
             "description": "Get the weather of a city.",
             "parameters": {
               "type": "object",
               "properties": {"city": {"type": "string"}},
               "required": ["city"]
             }
           }}
        ]
      }'
```

```json
{
  "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
  "created_at": "2026-10-23T12:00:19.123456Z",
  "message": {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
    ]
  },
  "done": true,
  "done_reason": "stop"
}
```

How the history is rendered for the model:

* The **`tools`** are handed to the chat template of the model
  (`apply_chat_template(..., tools=...)`) — the template decides how the model
  is told about them. A model without a chat template gets a `Tools: [...]`
  line at the top of the transcript.
* Assistant messages with tool calls are rendered in the Hugging Face format
  (`{"type": "function", "function": {"name", "arguments": {...}}}`), tool
  results as `{"role": "tool", "content": ..., "tool_name": ...}` (the
  `tool_name` is repeated as `name`, which is what most templates read).
  Templates that render only the content of an assistant message (e.g.
  SmolLM3) are detected and the calls are inlined into the content as
  `<tool_call>` blocks instead, so the history is never silently emptied.
* The answer is parsed for `<tool_call>{...}</tool_call>` blocks — the
  convention of the tool-calling models (Hermes, Qwen, ...). `arguments` may
  be a JSON object or a JSON-encoded string. Parsing happens when the request
  offers tools or the history already carries a tool exchange. When at least
  one valid call is found, it is reported in `tool_calls`; the text around it
  is kept in `content` (empty when the model went straight to the call), and
  a malformed call sitting next to a valid one is kept in `content` so it is
  never silently dropped. A call that is not a call at all is left in
  `content` untouched.

Notes and limits:

* Only models trained for function calling can use this; the service cannot
  detect that, so advertise the capability explicitly with
  `AIRLLM_OLLAMA_CAPABILITIES=completion,tools`.
* The parsing happens in the non-streaming answer only for now. With
  `stream: true` the raw `<tool_call>` block is streamed as content like any
  other text (tracked in #103).
* The OpenAI `/v1/chat/completions` shape of the tool calls
  (`id`, `arguments` as a JSON string, `finish_reason: "tool_calls"`) is
  tracked in #104.
* `arguments` in the tool calls of the request and of the response are JSON
  **objects**, unlike the OpenAI API, where they are JSON strings.

### The OpenAI API

The `/v1/*` routes mirror the OpenAI API, so that the official client can be
pointed at this service:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")
print(client.models.list())
```

`GET /v1/models` answers with the single model the service serves:

```bash
curl http://127.0.0.1:8000/v1/models
```

```json
{
  "object": "list",
  "data": [
    {
      "id": "hf-internal-testing/tiny-random-LlamaForCausalLM",
      "object": "model",
      "created": 1792896781,
      "owned_by": "airllm"
    }
  ]
}
```

`GET /v1/models/{model_id}` answers with that model alone. A model id may
contain a slash (a Hugging Face repository id) and a tag (`name:latest`
resolves to the served model, like in Ollama). Another model is answered with
the OpenAI error format:

```json
{
  "error": {
    "message": "The model 'other-model' does not exist",
    "type": "invalid_request_error",
    "param": "model",
    "code": "model_not_found"
  }
}
```

`POST /v1/chat/completions` answers a chat. The messages are rendered with
the **chat template of the model**, the same way `/api/chat` does it:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
        "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
        "messages": [{"role": "user", "content": "Why is the sky blue?"}]
      }'
```

```json
{
  "id": "chatcmpl-airllm-d49967a00103",
  "object": "chat.completion",
  "created": 1792898625,
  "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "Rayleigh scattering."},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 15, "completion_tokens": 4, "total_tokens": 19}
}
```

With `"stream": true` the answer is a stream of Server-Sent Events, the way
the OpenAI API streams it — one `data:` event per chunk, the last one being
`data: [DONE]`.

Besides `model` and `messages`, the endpoint accepts `temperature`, `top_p`,
`max_tokens` (or its newer name `max_completion_tokens`), and `stop` (a string
or a list of strings). Unknown parameters are ignored, so a client that sends
the full option set keeps working.

`POST /v1/completions` is the legacy endpoint: it takes a prompt instead of a
chat history, and answers with a text completion.

```bash
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
        "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
        "prompt": "Why is the sky blue?"
      }'
```

```json
{
  "id": "cmpl-airllm-6d9907bba9cd",
  "object": "text_completion",
  "created": 1792907101,
  "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
  "choices": [
    {"text": "Rayleigh scattering.", "index": 0, "logprobs": null, "finish_reason": "stop"}
  ],
  "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
}
```

The legacy API accepts a list of prompts as well — the answer then has one
choice per prompt, in the same order. With `"stream": true` the answer is a
stream of Server-Sent Events, the way the OpenAI API streams it.

### The decision models

Ollama answers typed questions about a piece of text with a *decision* model
(`POST /v1/systemone`): a **choice** between labelled options, a **noul**
(yes or no) or a **score** on a scale.

```bash
curl http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
        "model": "vllm-semantic-router/decision-3.0-0.6b",
        "state": "Our checkout has returned 500 errors since 9am.",
        "questions": {
          "label": {
            "type": "choice",
            "instructions": "Which label fits this ticket?",
            "criteria": {
              "billing": "Payments and refunds",
              "bug": "Software errors"
            }
          }
        }
      }'
```

```json
{
  "model": "vllm-semantic-router/decision-3.0-0.6b",
  "answers": {
    "label": {
      "type": "choice",
      "choice": "bug",
      "probabilities": {"billing": 0.0125, "bug": 0.9781},
      "confidence": 0.8906
    }
  },
  "usage": {"input_tokens": 174, "output_tokens": 1}
}
```

The model is asked **once** per question — a forward pass without the
autoregressive loop — and the probabilities of the candidates are read from the
logits of the last position. The `confidence` is the concentration of the
distribution (`1 - H(p) / ln(N)`); it is not a calibrated correctness.

The prompt is the one the model was trained with, and it is configured with
`AIRLLM_OLLAMA_DECISION_TEMPLATE` — the placeholders are `{state}` (the text
the question is about) and `{choices}` (the candidates the model chooses from).
A different decision model needs a different template.

The images are not supported: judging them needs a checkpoint with a projector,
not only a tokenizer.

Two things to know before serving a decision model:

* **The model of the example is not public.** `vllm-semantic-router/decision-3.0-0.6b`
  answers `401` without a Hugging Face token: it needs an account with access
  to it. Any other decision model works, as long as it answers with the
  probabilities of the candidates — the template is configurable.
* **It needs the torch backend.** The decision is a forward pass, and the MLX
  backend of macOS has none — the decision models are therefore served on Linux
  and Windows.
* **The capability of the served model is `decision`**, so that a client sees
  what it can do: `AIRLLM_OLLAMA_CAPABILITIES=decision` (or
  `--capabilities decision`).

### Verifying a running instance

```bash
# Check the endpoints of a running service
uv run python -m airllm_ollama --check
uv run python -m airllm_ollama --check --url http://127.0.0.1:8000 --timeout 2
```

```
OK   /              airllm-ollama is running
OK   /health        ok
OK   /api/version   version 0.1.0
OK   /api/tags      1 model(s)
4/4 checks passed
```

The check verifies the status *and* the payload of every endpoint, and exits
with `1` when something is wrong — handy as a container health probe.

### Running the tests

```bash
# Full suite with coverage (enforces >= 80% coverage)
uv run pytest -q

# Single file / single test
uv run pytest -q tests/test_api_health.py
uv run pytest -q tests/test_api_health.py::test_health_returns_ok

# HTML coverage report
uv run coverage html && open htmlcov/index.html
```

### Quality gates

The same commands run in CI on every push and pull request:

```bash
uv lock --check              # lock file is up to date
uv run ruff format --check . # formatting
uv run ruff check .          # linting
uv run mypy .                # static type checking (strict)
uv run pytest -q             # tests + coverage gate
```

### The automated review

Every pull request is reviewed by an [Ollama Cloud](https://ollama.com/cloud)
model — `glm-5.3` — through the
[`mlk/ollama-review-action`](https://github.com/mlk/ollama-review-action). The
workflow lives in `.github/workflows/ollama-review.yml`:

* the action reads the diff through the GitHub API and never checks the pull
  request out, so nothing from a fork is executed;
* every finding is posted as an **inline comment** on the line it belongs to,
  and the assessment of the pull request as a **summary comment**;
* the conventions of the repository (`AGENTS.md`, this `README.md` and
  `.github/review-guidelines.md`) are read at the **base** commit and handed to
  the model as project context;
* the pull requests of Dependabot are not reviewed — GitHub runs the workflows
  of a Dependabot pull request as if it came from a fork, so the job would get
  a read-only token and no secrets.

The action needs an API key as the `OLLAMA_API_KEY` secret of the repository —
create one at [ollama.com/settings/keys](https://ollama.com/settings/keys) and
add it with:

```bash
gh secret set OLLAMA_API_KEY --repo mlk/airllm-ollama
```

The action itself is pinned to a commit SHA. Dependabot bumps that pin in the
weekly pull request of the `github-actions` ecosystem.

### Keeping the dependencies up to date

[Dependabot](https://docs.github.com/en/code-security/dependabot) opens the
pull requests that keep the dependencies of the repository up to date. The
configuration lives in `.github/dependabot.yml`:

| Ecosystem | What it updates |
| --- | --- |
| `uv` | `pyproject.toml` and `uv.lock` — the Python packages and their pins |
| `github-actions` | The actions of the workflows, in one pull request |

Both run **weekly**. The pull requests go through the same quality gates as
every other change, so a broken update fails the CI instead of the release.

The commit messages follow the conventions of the repository: `chore(deps)` for
the packages, `chore(deps-dev)` for the packages of the `dev` group and
`chore(ci)` for the actions.

### Creating a release

The version of the package is the **git tag** — there is no version in
`pyproject.toml` to keep up to date. [hatch-vcs](https://github.com/ofek/hatch-vcs)
derives it from the tags when the package is built.

**A release is a tag, and the tag publishes the package:**

```bash
# 1. Make sure the working copy is clean and the tests pass
git status
uv run pytest -q

# 2. Tag the release — the tag is the version
git tag 0.2.0
git push origin 0.2.0
```

The **Publish** workflow builds the artifacts and uploads them to PyPI. The
tag becomes the version of the release: `0.2.0` is the release `0.2.0`
(a `v` prefix — `v0.2.0` — works as well). The artifacts are named after it:

```
dist/airllm_ollama-0.2.0-py3-none-any.whl
dist/airllm_ollama-0.2.0.tar.gz
```

A commit **after** the tag gets a development version (`0.2.1.dev0+…`), so a
build from a checkout is never mistaken for a release — the workflow refuses
to publish one. The version of a checkout is:

```bash
uv run python -c "import airllm_ollama; print(airllm_ollama.__version__)"
```

The CI runs the quality gates; it does not publish anything.

#### The publishing setup (once)

The workflow publishes with **trusted publishing**: PyPI hands a token to the
workflow itself, so no long-lived secret sits in the repository. The publisher
has to be configured once, on PyPI:

* the project `airllm-ollama` of the account **`mrmlk`**;
* the publisher: GitHub, the owner `mlk`, the repository `airllm-ollama` and
  the workflow file `publish.yml`.

Until that is done, the workflow builds the artifacts and stops at the
publishing step — they are attached to the run and can be uploaded by hand.

### Project layout

```
src/airllm_ollama/
├── __init__.py        # package exports
├── __main__.py        # `python -m airllm_ollama` entry point
├── api/routes.py      # HTTP routes (/, /health, /api/*)
├── chat.py            # rendering of chat histories into a prompt
├── config.py          # environment-driven settings
├── engine.py          # AirLLM singleton wrapper (lazy load, thread-safe)
├── exceptions.py      # error hierarchy
├── main.py            # FastAPI application factory
├── model_metadata.py  # checkpoint metadata (size, digest, family, params)
├── options.py         # translation of Ollama's options
├── schemas/           # pydantic request/response models
├── streaming.py       # streamer turning the generated tokens into text
├── version.py         # package version (derived from the git tags)
└── _version.py        # the version, written by the build (gitignored)
tests/                 # pytest suite (unit, integration and end-to-end)
.github/workflows/ci.yml
.github/workflows/ollama-review.yml   # the review of the pull requests
.github/review-guidelines.md           # the guidelines of the review
```

### License

The package is published under the **MIT license**. The text is in
[`LICENSE`](LICENSE), and the metadata of the package declares it:

```toml
license = "MIT"
license-files = ["LICENSE"]
```

