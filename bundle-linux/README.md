# Kintsugi-27B v1.2 for Linux (x86_64, RTX 20 / 30 / 40 / 50 and H100, 12 GB)

These are the text files of the Linux tarball; download the tarball from
[Releases](https://github.com/professorpalmer/Kintsugi-27B/releases/latest). The tarball also holds the engine
(`bin/`), the layer, the chat template and the licences, which are in [bundle/](../bundle/README.md) here.

Kintsugi-27B is Qwen3.8-27B at 2.47 bits per weight, built to run on one 12 GB NVIDIA card with the full
262,144-token context. Part of the long context lives in system RAM, so a long chat works on 12 GB. Free to use for
anything, under Apache-2.0. This is the Linux bundle: the same model file, engine features and defaults as the
Windows bundle. Problems or numbers from your card: please open an issue at
https://github.com/professorpalmer/Kintsugi-27B/issues.

## What you need

- An NVIDIA RTX 20, 30, 40 or 50 series card with 12 GB of VRAM or more, or an H100 / H200. CUDA loads only your
  card's code, so the code for the other cards costs no VRAM or speed. Older cards (GTX 10 and before) and V100 / A100
  have no code in the bundle: the launcher says so and stops.
- NVIDIA driver 570 or newer. The engine uses the CUDA 12.8 runtime (in `bin/`). On drivers older than the 580
  family, the engine uses another type of pinned system memory for the long context, and writes one WARN line about it.
- A 64-bit CPU with AVX2 (Intel Haswell, 2013, or newer; AMD Excavator / Zen or newer). An older CPU with
  AVX and F16C (Intel Ivy Bridge, 2012, for example a Xeon E3-1200 v2) also works: the launcher sees it and
  uses the second CPU library, bin/cpu-avx/libggml-cpu.so.0 (v1.2.1; `KINTSUGI_CPU=avx` forces it). The GPU
  does nearly all of the work, so the speed is about the same. A CPU without AVX can not run the engine.
- Linux x86_64 with glibc 2.34 or newer and the libstdc++ of GCC 12 or newer (the engine needs GLIBC_2.34 and
  GLIBCXX_3.4.30). Ubuntu 22.04 and 24.04 have both.
- `curl` and `nvidia-smi` (it comes with the driver). 32 GB of system RAM or more is best for very long chats.
- No other libraries are necessary: the bundle carries the CUDA runtime, cuBLAS and the OpenMP runtime (libgomp) in
  `bin/`. From v1.1.1 the engine does not need NCCL (libnccl.so.2); v1.0.4 and v1.1 did not start without it.
- Optional: Python 3.10 or newer, for saved chats. No extra Python packages are needed.

## Download and start

1. Download `Kintsugi-27B-v1.2.6-linux-x86_64.tar.gz` from the Releases page and unpack it:

   ```
   tar -xzf Kintsugi-27B-v1.2.6-linux-x86_64.tar.gz
   cd Kintsugi-27B
   ```

2. Download `Kintsugi-27B-12G.gguf` from https://huggingface.co/CaryPalmer/Kintsugi-27B into `models/`, and check it:

   ```
   sha256sum models/Kintsugi-27B-12G.gguf
   # 0510bae82445dc53dbc7d0d842d8b7e146b8eafce0837e39b157d411e48c8a74
   ```

3. Start the server and wait for the line `ready  http://127.0.0.1:8080/v1` (the first start takes about a minute):

   ```
   ./start-server.sh --wait
   ```

4. Chat (below). The server listens only on this computer.
5. Stop it: `./stop.sh`.

## Faster decode (optional download)

Download `dflash-Qwen3.8-27B-Q4_0.gguf` (1.1 GB) from https://huggingface.co/CaryPalmer/Kintsugi-27B into the `models/`
folder. At the next start the launcher uses it (the `spec` line says "DFlash2 draft 7"). On an RTX 4070 (the shipped
settings) decode is about 25-35 % faster at 4k-64k tokens of context, about 23 % faster at 117k, and the same at 245k.
Without the file the launcher uses the model's own MTP drafter, as before, and prints one note. The answers are the same
with either drafter. To choose by hand: `KINTSUGI_DRAFT=mtp ./start-server.sh --wait` (or `dflash`, `off`).

The drafter is Inco AI's DFlash2 in ggml-org's Q4_0 GGUF, unchanged (Apache-2.0; see NOTICE and CREDITS.md).

## Images (optional download)

Kintsugi-27B can read images with Qwen's vision projector. It is an optional download; the model file does not
change. Download `mmproj-Qwen3.8-27B-Q8_0.gguf` (629,247,008 bytes, SHA-256
`2e968a6af97ce35d8971890b257b9b7edabf20ad91450501fa53162a19ee33eb`) from
https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF and put it in `models/`. The launcher then turns images on (the
`vision` line). Two modes (`KINTSUGI_VISION`; the default `auto` picks by the card):

- **cpu** (auto on cards under 16 GB): the projector runs on the processor. No VRAM cost: every K/V cell stays in
  VRAM. An image takes 5-25 s to read (about 5 s for a small screenshot, 25 s for a 2,048-token photo).
- **gpu** (auto on cards with 16 GB or more): about 1.3 GB of VRAM. An image takes 1-3 s. On a 12 GB card this
  leaves about 61,000 K/V cells in VRAM instead of 144,000 (the window stays 262,144 tokens; long conversations
  decode more slowly); a 16 GB card keeps the whole window in VRAM.
- `KINTSUGI_VISION=off`: images off with the file present; `gpu` / `cpu` force a mode.
- With images on, drafting is MTP + lookup: the DFlash2 drafter does not work with images yet (the launcher
  switches to MTP; `KINTSUGI_DRAFT=dflash` with images on stops with a message).
- Saved conversations: a request with an image is not saved; with images on, saves are full saves (no small delta
  saves).
- `KINTSUGI_IMAGE_MAX_TOKENS` (default 2048): a larger image is scaled down to this many tokens.

Images work in chat requests (OpenAI and Anthropic formats) and in tool results (for example a screenshot). The
built-in web page is not tested with images.

## Reasoning effort (optional)

The model thinks before it answers. The reasoning effort sets how much it thinks. The default is `medium`. The
model accepts three values: `xhigh`, `medium` and `low`.

- **For all requests:** start with `KINTSUGI_EFFORT=xhigh ./start-server.sh --wait`. The `spec` line shows the effort.
- **For one request:** send `"reasoning_effort": "xhigh"` (or `"chat_template_kwargs": {"reasoning_effort": "xhigh"}`).
  `"reasoning_effort": "none"` turns the thinking off for that request. Any other word (for example `"high"`, which
  some apps send) gets the default of the launcher. The request does not fail; the server log shows a line for it.
- **What we measured:** on 70 tasks of an agent benchmark (AppWorld), `xhigh` gave 3 answers that the task did not
  ask for, `medium` gave 13 (p = 0.013).
- **What it costs:** with `xhigh` the thinking is longer, and each task took about 1.7 times as long. A few more tasks
  stopped early (the model gave up, or the window was full). For this reason the default stays `medium`. We did not
  measure `low`.
- **Saved chats:** the effort changes the start of the prompt. A saved chat is used again only with the same effort.

## How to chat

- **In the browser:** open http://127.0.0.1:8080/.
- **From an app:** point any OpenAI-compatible app at `http://127.0.0.1:8080/v1` (model name: anything; no key).
- **Answer length (`max_tokens`):** with thinking on (the default), a `max_tokens` of 4,096 or more is kept, and the
  thinking of that request ends early enough to leave room for the answer. A smaller value is raised to 24,576,
  because the thinking alone can need more. For short capped answers turn the thinking off (`KINTSUGI_THINK=off`,
  or `"chat_template_kwargs": {"enable_thinking": false}` in the request): then every `max_tokens` is kept.
- **Coding harnesses** (Claude Code, Codex, Pi, OpenCode): see [harnesses/README.md](../harnesses/README.md) for the settings we tested (in the tarball: `HARNESSES.md`). Pi needs
  Node.js 20 or newer; Ubuntu 24.04's own Node 18 fails at Pi's start with a SyntaxError.
- **A quick test:**

  ```
  curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Hello! Who are you?"}]}'
  ```

Saved chats: with Python 3.10 or newer, the start also runs a small layer in front of the server. It saves a long chat
to disk after each answer, so after a restart the next turn of that chat starts in seconds, not minutes.

Disk use of saved chats: they go to `slots/` (up to 20 GB by default; past that, the files used longest ago are
removed). A long chat keeps one full save (about 4.7 GB at 245k tokens) and smaller additions for the later turns. Change
the limit with `KINTSUGI_SLOT_CACHE_GB`, move the folder with `KINTSUGI_SLOT_SAVE_PATH`, or turn saving off with
`KINTSUGI_LAYER=0`.

Settings are environment variables, for example `KINTSUGI_CTX=131072 ./start-server.sh --wait`. The list is at the
top of `start-server.sh`. By default only this computer can connect; `KINTSUGI_HOST=0.0.0.0` opens it to your network:
then also set `KINTSUGI_KEY_FILE` to a file holding an API key. Logs are in `logs/`.

**Restart after a crash (optional, default off):** `KINTSUGI_RESTART=3 ./start-server.sh --wait`. Then, when the
server stops after it was ready (for example a crash), a helper process in its own session starts it again with the
same settings. The number is 1 to 5 and counts all restarts for one start of `start-server.sh` (not per hour); the
next start of `start-server.sh` begins at 0 again. 0 or not set: off.

- It works with and without `--wait`. With `--wait`, restarts begin at the `ready` line. Without `--wait`, they begin
  when the launcher has ended and the server answers on this computer (the helper uses `curl`). A stop before that
  is not restarted.
- A crash is a stop with an exit status other than 0 (a normal end), 130 (SIGINT, Ctrl+C) and 143 (SIGTERM, for
  example `kill <pid>` or `pkill llama-server`): those three are not restarted. 137 (SIGKILL, also from the
  out-of-memory killer) and all other statuses are restarted.
- Each step is in `logs/restart.log`: each stop with its exit code (with the signal name, for example
  `134 (signal 6, SIGABRT)`), each restart, the end. Before each restart the log of the stopped server is renamed to
  `logs/server-stop-<n>-<time>.log` (when the rename fails, it is copied; `restart.log` says which). The log of the
  last stop (the one with no restart after it) stays as `logs/server-<port>.log`, and the next start of
  `start-server.sh` writes that file again: copy it first if you need it. The helper writes `logs/supervisor.log` and
  a few small work files in `logs/` (`restart-state.json`, `server.pid`, `server-exit.txt`, `supervisor.ready`,
  `restart.stop`).
- To stop: `./stop.sh`. It stops the helper first, so a stop by `stop.sh` is not restarted.
- A restarted server that is not ready in 5 minutes, or that runs without the GPU, is stopped; then no further
  restart.
- One restart helper per bundle folder: a new start of `start-server.sh` in the same folder ends the restart watch of
  the earlier start.
- What it does not do: no restart after the limit, when another program uses the server port, or while another
  server of this folder runs. It does not restart the saved-chats layer. It does not change any setting: if a
  setting caused the stop (for example out of memory), the restarted server can stop in the same way.

## What to send back

Copy this into a GitHub issue and fill it in:

```
Card and VRAM (nvidia-smi):
Display on this card (yes / no):
Driver version (nvidia-smi, top line):
Linux: distribution and version, kernel (uname -r), glibc (ldd --version, first line):
CPU and system RAM (free -g):
Python for saved chats (python3 --version, or no):
Kintsugi-27B version (the tarball name) and drafter (DFlash2 file there: yes / no):

From the start output (./start-server.sh --wait):
  the "kv" line (kv q4_0, tiered: cells ...):
  the "warm" line (VRAM ... MiB):
  any "note", "WARN" or "SPILL" line:

Speed (logs/server-8080.log has lines like "eval time = ... tokens per second"):
  a short chat (under 4k tokens):        tok/s
  around 32k tokens of context:          tok/s
  around 128k tokens (if you tried):     tok/s
  the longest you tried (how many tokens, how fast):

Errors (the exact text, and the last 30 lines of logs/server-8080.log and logs/layer-8080.log;
for example: tail -n 30 logs/server-8080.log):

How the answers felt (long-document answers, chat after a restart, code, tools):
```

## Known limits

- RTX 50 and H100 were tested on rented machines (RTX 5070 12 GB; H100 80 GB): the same model fidelity (KL) as our
  RTX 4070, full recall at 117k and 245k tokens. Since v1.1.2 the browser chat page also works on Linux.
- Newer cards (for example B200, or compute capability 12.1) run the engine's portable code: the driver compiles it at
  the first start (about 1.5 minutes in our test on an RTX 5070 run on that code; later starts about 10 s, from the driver's cache). We have not tested these cards.
- Decode at a very long context is slower: about 31 tok/s at 245k tokens on an RTX 4070. Short chats are much faster.
- The first read of a very long prompt takes about 7 minutes for 245k tokens on an RTX 4070; later turns read only the
  new text.
- One chat at a time (one slot).
- Cards with compute capability 7.5 (Turing: RTX 20, GTX 16, TITAN RTX, Quadro RTX, T4): the engine computes a batch
  of 4 or more tokens with other kernels than one token. So with drafting (MTP or DFlash2) the output can be different
  from the output without drafting ([issue #44](https://github.com/professorpalmer/Kintsugi-27B/issues/44)). On these
  cards the launcher sets `LLAMA_SPEC_VERIFY_MAX_ROWS=3` when drafting is on: a draft check batch then has at most 3
  tokens (the `verify` line of the launcher output says so). On other cards the launcher does not set it. On RTX 30 /
  40 cards, drafting is bit-identical to one-token decoding (as in earlier releases).
  - Our tests: two machines with a Quadro RTX 6000 (compute capability 7.5, 24 GB), Linux, the v1.2.5 bundle, one
    slot, 53 prompts, 4,444 generated tokens, one run for each case. Machine 1: the v1.2.5 launcher with the limit set
    by hand. Machine 2: this launcher; with no value set by hand, it set the limit. On both machines, each draft check
    batch had at most 3 tokens, and all generated tokens were equal to the output with drafting off, with MTP + lookup
    and with DFlash2. A value of 33 set by hand was kept. Not tested: a 12 GB card (the tiered K/V cache), more than
    one slot.
  - With the limit, the output with drafting off is the same as in v1.2.5, and the output with drafting is equal to it.
    So on these cards the default output (drafting on) can be different from the v1.2.5 default output (in our first
    test, 9 of 53 answers had at least one other token). The new default output is the output that v1.2.5 gives with
    drafting off.
  - The limit needs one slot (`-np 1`, the default). With more slots, one batch can hold the tokens of more than one
    slot.
  - Speed: the limit makes the drafts shorter. Times for the 53 prompts (prompt reads included), one run each.
    Machine 1: drafting off 437 s and 464 s; MTP + lookup 320 s with the limit, 261 s with the v1.2.5 limit; DFlash2
    337 s with the limit, 370 s with the v1.2.5 limit. Machine 2: drafting off 523 s and 620 s; MTP + lookup 444 s
    with the limit, 311 s with the v1.2.5 limit; DFlash2 420 s with the limit. The two drafting-off runs are 6 % apart
    on machine 1 and 19 % apart on machine 2, so differences of less than about 20 % can be run-to-run differences.
  - To go back to the v1.2.5 limit: `LLAMA_SPEC_VERIFY_MAX_ROWS=33 ./start-server.sh --wait`. Then drafting checks up
    to 33 tokens in one batch (MTP + lookup) or 8 (DFlash2), as in v1.2.5, and the output with drafting can be
    different from the output without drafting. The fidelity is the same (our Turing KL check). A value that you set
    is kept: 33 = the v1.2.5 limit, 0 = no limit (`0` removes every limit, also the 33-token limit of v1.2.5).
- Tested with an RTX 4070 on Ubuntu 22.04 (drivers 580.178 and 595.91) and 24.04 (driver 615.71). The fallback for
  570 drivers was tested on an RTX 2080 Ti (driver 570.133). v1.1.1 was also started on a machine with only the NVIDIA
  driver installed (Ubuntu 22.04.5, driver 575.51.03, RTX 4060 Ti 16 GB, no CUDA toolkit, no NCCL: it starts and passes the release
  smokes; the output is token-identical to v1.1 on the same machine, 50 / 50 prompts). Built on Ubuntu 22.04 with GCC 11, without NCCL.

Licences and credits: [LICENSE](../LICENSE), [NOTICE](NOTICE) (the Linux notice), [CREDITS.md](../CREDITS.md).
