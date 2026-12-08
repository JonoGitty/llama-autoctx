# llama-autoctx

Grow llama.cpp's context only when a chat needs it.

A small proxy that sits in front of `llama-server`. It keeps the server at a small, fast context size. When a conversation outgrows it, the proxy restarts the server at the next size up and carries on. When nothing has needed the big size for a while, it drops back.

One Python file, standard library only.

## Why

On a small GPU a bigger context isn't free. llama-server sets aside the context memory (the KV cache) when it starts. On a card where the model only just fits, every extra gigabyte of context pushes more of the model off the card.

Measured on a laptop: RTX 3070 Ti (8 GB), 64 GB RAM, llama.cpp b12973 (CUDA), and a 35B mixture-of-experts model (Qwen4-35B-A3B, Q4_K_M) with `--fit on`, so part of the model sits in system RAM:

| Context | Writing | Reading |
|---|---|---|
| 64k | ~22 tok/s | ~1,000–1,200 tok/s |
| 256k (q4 KV, `-ub 512`) | ~18 tok/s | ~550 tok/s |
| 1M (KV cache in RAM) | ~5 tok/s; ~2 at 400k deep | ~300 tok/s; ~250 deep |

So you want 64k nearly all the time, and 256k or 1M only for the odd chat that really needs it. The trouble is that llama-server can't change its context while it runs. Coding agents just send the whole conversation every turn, and get an error once it's too long.

## How it works

1. autoctx starts llama-server at the smallest size in your config.
2. For each chat request it makes a quick, generous guess at the size (bytes ÷ 3), plus room for the answer (`max_tokens`). If that's close to the limit, it counts exactly, using llama-server's own chat template and tokenizer (`/apply-template`, `/tokenize`).
3. If the conversation won't fit, it waits for requests in flight to finish. Then it restarts llama-server at the smallest size that fits, and sends the request.
   - The first answer after a switch is slow, because llama-server has to read the whole conversation again. Its cache doesn't survive the restart.
4. If llama-server still answers "too long", autoctx moves up a size and retries. (That answer is HTTP 400 `exceed_context_size_error`, and llama-server sends it before any streaming starts.) If even the biggest size is too small, the client gets a clear 400.
5. Any size above the smallest drops back to the smallest once no request has needed it for `shrink_after_minutes` (default 30). It only drops back when nothing is in flight.
6. Everything else passes through as it is. Streamed answers stay streamed.

You can check what it's doing at `GET http://127.0.0.1:8090/autoctx`, or read `autoctx.log`.

## What a switch costs

Same laptop:

| Chat | Restart | Re-read | Wait before the answer |
|---|---|---|---|
| 70k tokens, 64k → 256k | 21 s | 69k tokens at ~480 tok/s | 2 min 45 s |
| 395k tokens, 256k → 1M | 55 s | 395k tokens at ~250 tok/s | 27 min |

At 1M, the next turn of that 400k chat reused the cache, so only the new words were read. But it wrote at about 2 tok/s.

1M works: it found a fact hidden 400k tokens back. But it's a last resort. Above 256k, a coding agent is usually better off compacting (summarising) the conversation. To work that way, leave the 1M size out and set your client's context limit to the biggest size you keep.

## Quick start

You need Python 3.8+ and llama-server.

1. Copy `autoctx.example.json` to `autoctx.json`. Set `exe`, the model (`-m`) and your sizes.
   - Flags shared by every size go in `server.args`.
   - Per-size flags go in each size's `args`: KV cache type, `-ub`, `--no-kv-offload`.
   - Leave out `-c`, `--host` and `--port`. autoctx adds them.
2. Check the commands it will run: `python autoctx.py autoctx.json --print-commands`
3. Start it: `python autoctx.py autoctx.json`
4. Point your client at `http://127.0.0.1:8090/v1`.

Ctrl+C stops autoctx and its llama-server.

### With OpenCode

This is the config I use, for OpenCode 2.4:
- Set the context limit to your biggest size, so OpenCode doesn't compact before autoctx gets the chance to grow.
- Turn the timeouts off, because after a switch the first token can take minutes.

```json
{
  "model": "local/qwen4",
  "providers": {
    "local": {
      "name": "llama.cpp via autoctx",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8090/v1",
        "timeout": false,
        "headerTimeout": false,
        "chunkTimeout": false
      },
      "models": {
        "qwen4": {
          "name": "Qwen 4 35B-A3B (local)",
          "modelID": "qwen4",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 1048576, "output": 16384 }
        }
      }
    }
  }
}
```

## Config

| Key | Default | What it does |
|---|---|---|
| `listen` | `127.0.0.1:8090` | Where autoctx listens |
| `server.exe` | (required) | Path to llama-server |
| `server.args` | `[]` | Flags for every size |
| `server.port` | `8091` | The port autoctx starts llama-server on |
| `tiers` | (required) | The sizes: `name`, `ctx`, and `args` (per-size flags) |
| `shrink_after_minutes` | `30` | How long a bigger size may go unneeded before dropping back |
| `shrink_check_seconds` | `60` | How often to check that |
| `answer_room` | `8192` | Room left for the answer when a request has no `max_tokens` |
| `min_answer_room`, `max_answer_room` | `1024`, `32768` | Limits on that room |
| `bytes_per_token_guess` | `3` | Used for the quick guess. Kept low on purpose, so the guess runs high |
| `image_tokens` | `1600` | Added per image, because the token count can't see images |
| `ready_timeout_seconds` | `600` | How long llama-server gets to start |
| `idle_wait_seconds` | `900` | How long a switch waits for requests in flight |
| `log`, `server_log` | `autoctx.log`, `llama-server.log` | Log files, next to the config |

## Things to know

- Only chat requests (`/v1/chat/completions`) are sized. Other endpoints pass straight through.
- autoctx handles one model and one llama-server, which it starts and owns. If something already answers on the server port, autoctx won't start.
- With several slots (`-np`), llama-server shares one context pool between them, so parallel requests compete for it.
- A switch waits up to `idle_wait_seconds` for requests in flight, then switches anyway.
- If autoctx is killed hard rather than stopped with Ctrl+C, its llama-server keeps running and holds the port. Stop it yourself.
- It's only been tested on Windows 11, with llama.cpp b12973 (CUDA) and OpenCode 2.4.5. It's plain Python, so it should run on Linux and macOS, but I haven't tried those.

## Tests

```
python -m unittest discover -s tests -v
```

The tests run autoctx against a stand-in llama-server: no model and no GPU, and it counts one token per word. They check that it:
- stays small for small requests;
- moves up before sending a long one;
- streams;
- drops back when the big size isn't needed;
- recovers when its guess is too low;
- gives a clear error when nothing is big enough;
- passes other endpoints through.

## Similar tools

- **LiteLLM** `context_window_fallbacks`: on a context-window error, retries on a *different*, bigger model.
- **llama-swap**: swaps llama-server processes by model name. You can define the same model at several context sizes, but the client has to choose one.
- **Ollama**: reloads a model when a request's `num_ctx` changes. Its OpenAI-compatible endpoint can't send `num_ctx`.
- **llama.cpp** [discussion #22658](https://github.com/ggml-org/llama.cpp/discussions/22658): a request for per-request context limits.

I didn't find anything that grows one model's context by itself as a chat gets longer. If you know of one, please open an issue.

## Licence

Apache 2.0.
