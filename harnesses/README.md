# Use Kintsugi-27B with a coding harness

Kintsugi-27B works with four common coding harnesses: Claude Code, Codex CLI, Pi and OpenCode. This page gives the
version that we tested, the result, and the minimum settings for each harness.

## Before you start

1. Start the server (see the [bundle guide](../bundle/README.md); in the zip it is `README.md`). Wait for the line
   `ready  http://127.0.0.1:8080/v1`.
2. Use these values in the harness:
   - Address: `http://127.0.0.1:8080` (some harnesses need `/v1` at the end; see each harness below).
   - API key: any text, for example `any-key`. The server does not check the key, unless you set
     `KINTSUGI_KEY_FILE`. If you set a key file, use the key from that file.
   - Model name: any text, for example `kintsugi`. The server has one model.
3. Claude Code and Codex need bundle v1.0.2 or later. Older bundles stop them on the first request with
   "System message must be at the beginning". Pi and OpenCode work with v1.0.1 and later.

## What we tested

We gave each harness the same 6 small tasks in a small Python repository. The tasks were: read a file, fix a function
and run its test, make a new file, search a word in many files, a task of more than 5 tool calls, and a question about
a file of about 42,000 tokens. We ran each harness two times: through the saved-chat layer (the default), and with
the plain server (`$env:KINTSUGI_LAYER = 0`). Windows 11, RTX 4070 12 GB.

| Harness | Version tested | Tasks passed (layer / plain server) | Errors |
|---|---|---|---|
| Claude Code | 2.1.330 | 5 of 6 / 5 of 6 | none |
| Codex CLI | 0.171.0 | 5 of 6 / 5 of 6 | none |
| Pi | 0.73.1 | 5 of 6 / 5 of 6 | none |
| OpenCode | 1.19.6 | 5 of 6 / 5 of 6 | none |

"Errors" counts tool calls that the harness could not read, think tags or tool tags in the visible text, loops, and
turns that read the full chat again. We found none of them.

The same task failed in each harness: "Which files call legacy_connect( ?". The model also gave the file that defines
the function. This is an answer of the model, not a fault of the harness or the server.

## Claude Code

Set these variables before you start Claude Code (PowerShell):

```
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8080"
$env:ANTHROPIC_API_KEY = "any-key"
$env:ANTHROPIC_DEFAULT_OPUS_MODEL = "kintsugi"
$env:ANTHROPIC_DEFAULT_SONNET_MODEL = "kintsugi"
$env:ANTHROPIC_DEFAULT_HAIKU_MODEL = "kintsugi"
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
claude --model kintsugi
```

Claude Code uses the Anthropic API (`/v1/messages`). No login is necessary when `ANTHROPIC_API_KEY` is set. Claude
Code can show the note "unrecognized model": you can ignore it.

## Codex CLI

Codex reads `config.toml` in its home folder (`%USERPROFILE%\.codex\config.toml`). Add these lines:

```
model = "kintsugi"
model_provider = "kintsugi"

[model_providers.kintsugi]
name = "Kintsugi"
base_url = "http://127.0.0.1:8080/v1"
env_key = "KINTSUGI_API_KEY"
wire_api = "responses"
```

Then, in PowerShell:

```
$env:KINTSUGI_API_KEY = "any-key"
codex
```

Codex uses the Responses API (`/v1/responses`). Codex 0.171.0 does not accept `wire_api = "chat"` any more. Codex can
show the note "Model metadata for kintsugi not found": you can ignore it.

## Pi

Pi reads custom models from `%USERPROFILE%\.pi\agent\models.json`. Put this text in that file:

```
{
  "providers": {
    "kintsugi": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "any-key",
      "models": [
        { "id": "kintsugi", "name": "Kintsugi-27B (local)", "reasoning": true, "contextWindow": 262144, "maxTokens": 24576 }
      ]
    }
  }
}
```

Then start Pi with:

```
pi --provider kintsugi --model kintsugi
```

## OpenCode

OpenCode reads `%USERPROFILE%\.config\opencode\opencode.json`. Put this text in that file:

```
{
  "$schema": "https://opencode.ai/config.json",
  "model": "kintsugi/kintsugi",
  "small_model": "kintsugi/kintsugi",
  "provider": {
    "kintsugi": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Kintsugi-27B (local)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "any-key" },
      "models": { "kintsugi": { "name": "Kintsugi-27B", "limit": { "context": 262144, "output": 24576 } } }
    }
  }
}
```

Then start OpenCode with `opencode` (the `model` line in the file selects Kintsugi). To run one task without the
interactive screen, use `opencode run -m kintsugi/kintsugi "your task"`.

At its first start, OpenCode downloads the package `@ai-sdk/openai-compatible` from npm.

## Hermes

[Hermes](https://github.com/NousResearch/hermes-agent) is the agent app of Nous Research. It has a desktop app for
Windows. [hermes-local-27b](https://github.com/HoboStank/hermes-local-27b) (by HoboStank, not part of this project)
adds Kintsugi-27B to the model list of the Hermes desktop app. Its installer is for NVIDIA cards on Windows (driver
580 or newer).

The installer downloads this release bundle (v1.2.5) and `Kintsugi-27B-12G.gguf`, and checks the SHA-256 of each
file. It makes the Hermes profile `local-27b` with the model "Kintsugi (local)". A Hermes plugin starts `llama-server`
from the bundle when you send the first message. It uses the arguments of `start-server.ps1` v1.2.5 with
`KINTSUGI_LAYER = 0` (the plain server). On cards with less than 32 GB, it sets `--kv-vram-cells` from the free VRAM
each time the server starts, with the same calculation as `start-server.ps1`.

Install (PowerShell). This line installs hermes-local-27b v1.0.0:

```
irm https://raw.githubusercontent.com/HoboStank/hermes-local-27b/v1.0.0/setup.ps1 | iex
```

Then, in Hermes: select the profile `local-27b`, then New session, then Kintsugi (local). This is the default model.

The installer also adds "Kintsugi (local, uncensored)": the same server with the refusal-direction vector of
alesha-pro. It is used only when you select it.

Tested with Hermes 0.23.6, Windows 11, RTX 5090 32 GB. For 12 GB and 16 GB cards, the same card was held to the free
VRAM of an RTX 5070 and an RTX 5080: Kintsugi started, read back a code from a 43,000-token prompt, and read a test
image. The six tasks in [What we tested](#what-we-tested) were not run in Hermes.

For problems with Hermes, please open an issue in hermes-local-27b, not here.

## If a harness does not work

- Make sure that the server shows `ready` and that the harness uses port 8080.
- Make sure that the bundle is v1.0.2 or later for Claude Code and Codex.
- Look in `logs\` in the bundle folder: `server-8080.log` and `layer-8080.log`.
- Please open a GitHub issue with the harness name, its version, and the last lines of those two logs.
