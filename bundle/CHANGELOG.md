# Kintsugi-27B bundle: changelog

The model file (`Kintsugi-27B-12G.gguf`, sha256 `0510bae82445dc53dbc7d0d842d8b7e146b8eafce0837e39b157d411e48c8a74`) is
the same for every version below: when a new bundle comes out, download only the new zip. Each release on the
[Releases page](https://github.com/professorpalmer/Kintsugi-27B/releases) also has the engine source
(`Kintsugi-27B-v1-engine-src-c07efbec5.tar.gz`, sha256 `0e8f2a1c3c293ce83ca9892e2ba61a3b3beaaa8870ecc907f2a047092d6391b7`).

## v1.2.6 (YYYY-MM-DD)

<!-- SLOT RELEASE-DATE: the release step writes the date above and deletes this line. -->

- The same model file (sha256 `0510bae8...`), layer, templates and defaults as v1.2.5 (the default window stays
  262,144), except the two launcher changes below. Engine `be2a9829d` = `4006ce3f7` + two changes of sb32445 (engine
  pull requests [#4](https://github.com/professorpalmer/llama.cpp-ada-ternary/pull/4) and [#6](https://github.com/professorpalmer/llama.cpp-ada-ternary/pull/6), their authorship kept). Changed engine files: Windows `ggml-cuda.dll` (the new code), and
  `ggml-base.dll`, `llama-common.dll`, `llama-server-impl.dll` (only the commit text, the build number and link
  timestamps changed in these three); Linux `libggml-cuda.so.0.21.0` (the new code), and `libllama-common.so.0.2.0`, `llama-server` (files that hold the commit text). All
  other engine files are the v1.2.5 files. `llama-server --version` prints `build 10874, commit be2a9829d`.
- **Fewer warning lines in the server log (engine pull request [#4](https://github.com/professorpalmer/llama.cpp-ada-ternary/pull/4), sb32445).** With K/V cells in system RAM and the
  look-ahead on (`GGML_CUDA_KV_TIER_STAGING_AHEAD`), the engine wrote its look-ahead warning again and again. Now it
  writes it once per process and state. In our check (MTP + lookup, 16,384 K/V cells in VRAM, look-ahead 16, one
  40,000-token chat on our RTX 4070 12 GB, Windows): 733 lines with v1.2.5, 2 lines with v1.2.6, the same 3 answers
  and the same 64 probe tokens.
- **Opt-in: `GGML_ESCHA_GEMV_FAST=1` (engine pull request [#6](https://github.com/professorpalmer/llama.cpp-ada-ternary/pull/6), sb32445).** Another GEMV kernel path for decode. The
  launchers do not set it. In our check on the RTX 4070 12 GB (Windows, 50 reference prompts) the output was the
  same: with drafting off, the tokens and the top-10 log-probs were bit-equal on all 4,268 steps; with drafting on
  (the launcher defaults), the tokens of all 50 answers were equal. With the setting off, the old GEMV kernels compile
  to the same GPU code as in v1.2.5 for every card type of the release (our check of the PTX; only symbol numbers,
  comments and the source line number of an empty kernel stub differ).
  Speed (release check on our RTX 4070 12 GB, Windows, stock memory clock, saved-chats layer off, 3 runs of each
  version, 4,096 and 65,536 tokens of context): the decode speed of v1.2.6 was the speed of v1.2.5 inside the
  run-to-run noise (mean difference -0.03 % and -0.24 % with DFlash2, -0.39 % and +0.32 % with MTP + lookup; our limit
  is -5 %). With `GGML_ESCHA_GEMV_FAST=1` (a record, not a release check; the same runs: stock memory clock, RTX 4070,
  n = 3) the mean decode speed against v1.2.6 without the setting was +6.13 % (DFlash2, 4,096), +5.66 % (DFlash2,
  65,536), +7.11 % (MTP + lookup, 4,096) and +6.25 % (MTP + lookup, 65,536); in each case all 3 pairs had the same
  sign. The gain can be different on other cards.

- **Restart after a crash: a new option, off by default (launchers only; issue #42).** `KINTSUGI_RESTART=N`, N = 1 to
  5 (Windows also `-Restart N`): when the server stops after it was ready, a helper process (the launcher script
  itself, started with no window on Windows and in its own session on Linux) starts it again with the same program,
  arguments and environment, at most N times in total for one launcher start. It works with and without `-Wait` /
  `--wait` (with: from the `ready` line; without: when the launcher has ended and the server answers on 127.0.0.1).
  A stop before that is not restarted. Only a crash is restarted: a stop with exit code 0 is not, and on Linux also
  not 130 (SIGINT) and 143 (SIGTERM); 137 (SIGKILL, also the out-of-memory killer) is. On Windows "End task" in Task
  Manager gives exit code 1 and is restarted: stop with `stop.ps1` / `stop.sh` (they stop the helper first). The steps
  and exit codes are in `logs/restart.log`. Before each restart the log of the stopped server is renamed to
  `logs/server-stop-<n>-<time>.log` (copied when the rename fails); the log of the last stop stays as
  `logs/server-<port>.log` until the next start writes it again. A restarted server that is not ready in 5 minutes, or
  that runs without the GPU, is stopped, with no further restart. One restart helper per bundle folder: a new start in
  the same folder ends the restart watch of the earlier start. No restart after the limit, when the server port is in
  use, or while another server of the folder runs; the saved-chats layer is not restarted. A value other than 0 to 5
  stops the start with a usage line (exit 2).
- With the option not set or 0, nothing changes: the same output, the same server command line and environment, no
  new file in `logs/`.
- Tests: on the CPU, with a test program in place of the server (Windows PowerShell 5.1, and the Linux launcher under
  Git Bash on Windows). With a real server on our RTX 4070 12 GB (Windows, the release zip, `KINTSUGI_RESTART=2`):
  after each of two forced stops the exit code was in `logs/restart.log` within 2 s and the restarted server was
  ready after 12 to 14 s and answered; the third stop gave `restart limit reached (2)` and no new server; `stop.ps1`
  left no server and no helper process. A start without `-Wait` was restarted in the same way. On Linux (a rented
  RTX 4070 Ti SUPER 16 GB, the release tarball): the server stopped by a signal was restarted with a new process and
  was ready (3 of 3 checks); a clean stop gave exit code 0 and no restart.

- **Turing cards: a draft check limit, so that drafting does not change the output (launchers only).** On cards with
  compute capability 7.5 (RTX 20, GTX 16, TITAN RTX, Quadro RTX, T4) the engine computes a batch of 4 or more tokens
  with other kernels than one token. So with drafting on, the output could be different from the output with
  drafting off (issue #44: in our test with v1.2.5, 9 of 53 answers had at least one other token, with each
  drafter). Now both launchers (`start-server.ps1`, `start-server.sh`) set `LLAMA_SPEC_VERIFY_MAX_ROWS=3` on these
  cards when drafting is on: a draft check batch has at most 3 tokens. They read the compute capability of each card
  from nvidia-smi; when nvidia-smi gives no value that they can read, they set nothing. A new output line
  (`verify ...`) shows the limit, or your own value if you set one. On all other cards nothing changes: no new line,
  no new setting.
- Our test with the v1.2.6 files: the limit ran on a real compute capability 7.5 card (Quadro RTX 6000, 24 GB) on
  Linux, with the release tarball (the release engine and launchers). With drafting on, the launcher printed the
  `verify` line with 3, and the running server had `LLAMA_SPEC_VERIFY_MAX_ROWS=3`. With the launcher defaults (the
  DFlash2 drafter) and with MTP + lookup, 53 of 53 prompts gave the same tokens as with drafting off (4,444 generated
  tokens; no draft check batch had more than 3 tokens). The smoke test passed. With `KINTSUGI_RESTART=1`, the server
  restarted once after a forced stop on this card.
- Earlier tests: two machines with the same card, Linux, the v1.2.5 bundle, one slot, the same 53 prompts, one run for
  each case: the v1.2.5 launcher with the limit set by hand, and the new Linux launcher (with no value set by hand, it
  set the limit). Each draft check batch had at most 3 tokens, and all generated tokens were equal to the output with
  drafting off (MTP + lookup and DFlash2). A value of 33 set by hand was kept.
- Not tested: Windows on a Turing card (launcher dry-run tests only: the limit is set and the `verify` line is shown);
  a 12 GB card (the tiered K/V cache); more than one slot; on a real Turing card, a DFlash2 load failure with the
  MTP + lookup retry (tested with a test server only) and a value that you set (with the v1.2.6 files: launcher
  dry-run tests only). The limit needs one slot (`-np 1`, the default).
- In our earlier tests (v1.2.5 engine), with the limit, the output with drafting off was the same as in v1.2.5, and
  the output with drafting had the same tokens. So on these cards the default output (drafting on) can be different
  from the v1.2.5 default output (in our first test, 9 of 53 answers had at least one other token).
- Speed (time for the 53 prompts, one run each): MTP + lookup 320 s / 444 s with the limit (machine 1 / machine 2),
  261 s / 311 s with the v1.2.5 limit; DFlash2 337 s / 420 s with the limit, 370 s with the v1.2.5 limit (machine 1).
  Two drafting-off runs were 6 % apart on machine 1 and 19 % apart on machine 2, so differences of less than about
  20 % can be run-to-run differences. For the v1.2.5 limit, set `LLAMA_SPEC_VERIFY_MAX_ROWS=33` (then the output
  with drafting can be different again). 33 = the v1.2.5 limit, 0 = no limit (`0` removes every limit, also the
  33-token limit of v1.2.5).

- AMD cards: the Linux bundles for AMD cards are a separate download of this release (amd-v1.1). For Windows on AMD
  cards, amd-v1.0 stays the download.

## v1.2.5 (2026-11-30)

- The same model file (sha256 `0510bae8...`), layer, templates and defaults as v1.2.4 (the default window stays
  262,144). Engine `4006ce3f7` = `605d621eb` + two speed settings of sb32445 (issue #32), each behind an environment
  variable. Changed engine files: Windows `ggml-cuda.dll` and `llama.dll` (the new code), and `ggml-base.dll`,
  `llama-common.dll`, `llama-server-impl.dll` (only the commit text, the build number and link timestamps changed
  in these three); Linux `libggml-cuda.so.0.21.0` and `libllama.so.0.2.0` (the new code), and
  `libllama-common.so.0.2.0` and `llama-server` (the commit text). All other engine files are the v1.2.4 files. `llama-server --version`
  prints `build 10870, commit 4006ce3f7`. The launchers (`start-server.ps1`, `start-server.sh`) have one new default
  (with the DFlash2 drafter only) and one new output line (`ahead ...`).
- **Faster replies in long chats (on by default with the DFlash2 drafter).** When a chat is longer than the K/V cells
  in VRAM, the cells after them are in system RAM, and the engine copies them to the GPU for each attention step.
  With `GGML_CUDA_KV_TIER_STAGING_AHEAD=16` the engine starts the copy of the next step while the current step reads.
  The launcher sets it when it uses the DFlash2 drafter (the optional download), the setup we measured. On our RTX
  4070 12 GB (Windows, the launcher defaults with the drafter): decode 14.0 % faster at 200,000 tokens and 12.1 %
  faster at 245,000 tokens (the release check of the v1.2.5 zip: 14.8 % at 200,000); at 131,072 tokens and less the
  change was 0.3 % or less. The tokens and the top-10 log-probs were the same at every depth we tested (4,096 to
  245,000). It uses about 32 MiB more VRAM. To turn it off, set `GGML_CUDA_KV_TIER_STAGING_AHEAD=0`. With MTP +
  lookup drafting (no drafter file) the launcher does not set it: we did not measure its speed there, and on that
  path it also writes extra lines to the server log. A card that holds the whole window in VRAM does not use it.
- **Opt-in: `GGML_ESCHA_GEMV_SPLIT_OC=1024,6144,12288`.** This setting gives a different GEMV kernel shape for three
  output widths of the model. On our RTX 4070: decode 1.2 to 1.9 % faster at 4,096 to 131,072 tokens, the same
  tokens and top-10 log-probs. It is not on by default: we tested it on one card only, the gain is small, and the best
  widths depend on the number of SMs of the card. Linux speed was not measured for either setting.

## v1.2.4 (2026-11-30)

- The same model file (sha256 `0510bae8...`), launcher, layer and defaults as v1.2.3 (the default window stays
  262,144). Engine `605d621eb` = `726bcfb15` + two fixes. Changed engine files: Windows `llama-common.dll`,
  `llama-server-impl.dll`, the `llama-server.exe` stub, and `ggml-base.dll` and `llama.dll` (only the commit text and
  link timestamps changed in these two); Linux `libllama-common.so.0.2.0`, `libllama-server-impl.so` and
  `llama-server`. All other engine files are the v1.2.3 files. `llama-server --version` prints
  `build 10865, commit 605d621eb`.
- **The server no longer stops when the PC is short of memory at a cache save.** When a new request starts, the
  server can save the last prompt to its RAM cache, with a copy of each context checkpoint of that prompt. When the
  memory for this copy (or for a new context checkpoint) was not available, the server stopped with no message
  (Windows: exit code 0xC0000409). Now it writes one line, `prompt cache: not saved (out of memory: N MiB)` or
  `context checkpoint: not saved (out of memory: N MiB)`, and answers the request. A prompt that is not saved is
  read again the next time (slower, the same answer). The check that a saved state has its full size is from
  llama.cpp PR #30137 (cwriter); llama.cpp issue #21436 (sjoelund) reports the same failure.
  Why it happened: at the launcher defaults the server uses about 19 GB of commit (RAM + page file). On our PC with
  32 GB of RAM and other programs open, only 0.5 to 0.9 GB of commit stayed free while the server ran, and one cache
  save of a 31,000-token prompt with its checkpoints needs about 1.6 GB.
- **A tool call with its arguments in another order than the schema is no longer lost.** The parser of the
  Kintsugi-27B tool format took optional arguments only after all required ones. A call with an optional argument
  first (for example `timeout` before `command`) did not match, and the server dropped the whole call with no
  message (no tool call and no text). Now optional arguments can come before, between or after the required ones;
  each required argument must still be there once. In normal generation the grammar keeps the schema order, so this
  happened only with text that the grammar did not control (for example an assistant prefill).

## v1.2.3 (2026-11-28)

- The same model file (sha256 `0510bae8...`) and the same engine (`726bcfb15`) as v1.2.2: no engine file changed.
- **Tool rules for agents (`KINTSUGI_TOOL_RULES`, default off):** with `KINTSUGI_TOOL_RULES=on` (Linux
  `--tool-rules on`, Windows `-ToolRules on`) the layer adds three short rules (`layer/tool-rules.txt`) to the system
  message of each request that **carries tools**: call only the tools in the list; a check or action that is not in
  the list is a step for the user (ask the user to do it and to tell you the result); before a hand-over, try every
  allowed step and ask about the user's circumstances; hand over only when the allowed steps are used up. Requests
  without tools (a chat, a code agent that writes code blocks) go to the model unchanged. The rules need the layer
  (`KINTSUGI_LAYER=1`, the default); with the layer off the launcher prints one note. With the rules on the launcher
  prints one `rules` line. With the rules off, the launcher output and command lines are the same as v1.2.2.
  Turn them on for an agent that talks with a user who can do steps (our tau3-bench telecom runs at
  `KINTSUGI_EFFORT=xhigh`: held-out 50 / 56 with the rules, 37 / 56 without); keep them off for an autonomous agent
  with no user (our BFCL multi-turn base run: 151 / 200 without, 140 / 200 with the rules).
- **VRAM plan with 2 to 4 slots and drafting:** the plan counted each copy of the recurrent state as 150 MiB; measured,
  it is about 199 MiB, and with MTP the engine keeps 4 copies per slot for any draft size up to 3. The MTP draft context
  (min(window, 20,736 x N) tokens, about 2 KiB each) is now counted too. At 4 slots with MTP the old plan was about
  700 MiB low, so the server could spill to system RAM on a 12 GB card (slow; the answers stayed correct). When the
  slots do not fit, the `WARN` line now names the settings that fit (for example `-np 3`, `KINTSUGI_CTX=32768`,
  `KINTSUGI_DRAFT=off`). On a 12 GB card, 4 slots with MTP do not fit with the launcher's margin; 3 slots do. One slot
  (the default): no change.
- `CREDITS.md` in the packages is the repository's file again (the v1.2.2 packages had an older copy).

## v1.2.2 (2026-11-27)

- The same model file (sha256 `0510bae8...`) as v1.2.1. New engine source `726bcfb15` (v1.2.1's `7d9bb6296` + the
  fix below + one test). Thanks to Killy (NetSphere lab), whose independent test found this (#25).
- **Who was affected:** only a server with 3 or more requests at a time (`-np 3` or more, for example in
  `KINTSUGI_EXTRA`) AND a drafter on (DFlash2, or MTP + lookup). The launchers start one slot (`-np 1`) by default,
  so the default setup was never affected. In the lab's test, with the DFlash2 drafter and 10 requests per server,
  17 of 1,164 answers broke off: a thought turned into unrelated text, often with no answer. With one request per
  server, or with the drafter off, 0 of 1,164.
- **The cause:** the model keeps a recurrent state for each slot, and while it drafts, the engine keeps a copy of
  that state for each draft token, so that it can roll back the tokens that the check rejects. When the slots of one
  step are not in order, the engine moves the state of a slot to another place. It moved only the live state, not
  the saved copies. A later rollback of that slot then read the old state of a different slot, and the answer went on
  from the wrong state. With one slot, or with two, no slot is moved in this way. (The same code is in upstream
  llama.cpp; we will report it there.)
- **The fix:** the saved copies now move with the live state of their slot. Drafting with several slots works again; in the
  tests below no answer broke. A test in the engine source (`tests/test-recurrent-cell-move`) shows the
  old fault and checks the fix.
- **VRAM with several slots and drafting:** each slot keeps 1 + D copies of its recurrent state (about 150 MiB each;
  D = the draft size: 7 for DFlash2, 3 for MTP). So N slots take about 150 MiB x (1 + D) x N: 1,200 MiB per slot with
  DFlash2, 600 MiB per slot with MTP. The launchers count this in their VRAM plan, print one `note` line with the
  total, and a `WARN` line when the slots do not fit the card (on a 12 GB card, 2 slots with DFlash2 do not fit; use
  `KINTSUGI_DRAFT=mtp` or fewer slots). One slot is unchanged (about 177 MiB, fast rollback).
- **Safety net:** `LLAMA_RS_MULTI_SEQ_GUARD=1` turns drafting off with more than one slot (engine and launchers),
  with one log line.
- **One slot: nothing changes.** The same flags, the same outputs (50 of 50 reference prompts token-identical to
  v1.2.1) and the same speed.
- **Our own published results:** we checked every run family behind our published numbers. None of them used more
  than one slot with a drafter on, so no published number changes.

## v1.2.1 (2026-11-26)

- The same model file (sha256 `0510bae8...`) and the same engine source (`7d9bb6296`) as v1.2. From the report, the
  test and the layer fix of hyf03288 (#21).
- **Older CPUs (no AVX2).** The engine's CPU library (`ggml-cpu.dll`, Linux `libggml-cpu.so.0`) is built for AVX2 +
  FMA + BMI2. On an Intel Ivy Bridge CPU (for example a Xeon E3-1230 V2) it stopped in its start-up code with an
  illegal instruction, before the server wrote a log line. The bundles now also carry a second build of the same
  source for AVX + F16C (Intel 2012 or newer): `bin\ggml-cpu-avx.dll` (Windows) and `bin/cpu-avx/libggml-cpu.so.0`
  (Linux). The Windows launcher checks the CPU at the first start (one `llama-server.exe --version` run; the result is
  in `bin\cpu-library.txt`) and, when the CPU lacks an instruction, puts the AVX library in place by itself. The Linux
  launcher reads the CPU flags and puts `bin/cpu-avx` first on the library path. One `cpu` line says so; on a CPU with
  AVX2 nothing changes. `KINTSUGI_CPU=avx2` or `avx` sets the library. The GPU does nearly all of the work: on an RTX
  4070 the decode speed was the same with both libraries (69.7 and 69.6 tokens/s), and the reporter measured 39.4
  tokens/s on an RTX 4060 Ti 16 GB with an E3-1230 V2.
- **"The process did not start".** When the server stops at once with an empty log, the launcher now says so, with
  the exit code (Windows: see the Windows event log; `0xC000001D` = illegal instruction, `0xC0000135` = a missing
  DLL), and does not start again with MTP + lookup (the same cause would stop that start too).
- **Saved-chat layer: the web page can resume a stream again.** The page sends an `x-conversation-id` header, and the
  server keeps the live stream under it (`GET /v1/stream?conv_id=...&from=N`). The layer sent only the API key and
  the body type to the server, so the page's resume request got a 404 ("Stream connection lost and could not be
  resumed"). It now passes every header whose name starts with `x-conv` (hyf03288's fix).
- **Layer while the server loads.** A request that can not reach the server (refused while the model loads) now
  gets a 503 and one log line with the cause, not a traceback; a refused connection is tried once more after 0.5 s.
  The layer connects to the server directly (it ignores a proxy that is set for this computer), and on Windows a
  second layer can no longer listen on a port that a running layer uses (it stops with a clear message).
- Checked on Windows (RTX 4070) and Linux (RTX 3060): with the default settings on an AVX2 CPU the launcher prints
  the same settings and gives the same server flags as v1.2, and the outputs are the same (50 of 50 reference prompts
  token-identical); with the AVX library also 50 of 50. The resume test through the layer (`from=0` and `from=400`):
  404 with v1.2, 200 with v1.2.1. With Intel's CPU emulator set to Ivy Bridge, the v1.2 library stops in its start-up
  code and the AVX library runs; on Windows the launcher's first-start check under the emulator chose the AVX library
  by itself. The reporter ran the AVX library on a real E3-1230 V2.

## v1.2 (2026-11-25)

- The same model file (sha256 `0510bae8...`) and the same engine (`7d9bb6296`) as v1.1.7: download only the new
  bundle if you want the change below.
- **Reasoning effort, opt-in (`KINTSUGI_EFFORT`).** The launchers forced the effort `medium` for every request. A
  new setting sets the default effort: `medium` (the default, unchanged), `xhigh` or `low`. On Windows also
  `start-server.ps1 -Effort xhigh`. A request can now set its own effort (`"reasoning_effort"`): the server accepts
  `xhigh`, `medium` and `low`. Any other word (for example `"high"`) gets the default of the launcher, not an error.
- Why: on 70 tasks of an agent benchmark (AppWorld), `xhigh` gave 3 answers that the task did not ask for, `medium`
  gave 13 (p = 0.013). The cost: longer thinking, about 1.7 times the time for each task, and a few more tasks that
  stopped early (the model gave up, or the window was full). So `xhigh` is an option, and the default stays `medium`.
- With the default settings the only changed server flag is `--reasoning-effort-allow` (now `xhigh,medium,low`;
  `--reasoning-effort-fallback` is the default effort). A request with no effort or with `medium` gets the same
  prompt as before.
- Checked on Windows and Linux: with the default settings the server flags and the prompts are the same as v1.1.7
  (byte for byte) apart from `--reasoning-effort-allow`; with `KINTSUGI_EFFORT=xhigh` each effort word gives the expected
  prompt, chat and tool-call requests answer, and the saved-chat layer keeps the saves of each effort apart.

## v1.1.7 (2026-11-24)

- **DFlash2 no longer stops at the drafter load with `invalid vector subscript`.** The engine puts the drafter's layers on
  the cards in proportion to each card's free memory. When the card reported 0 bytes free at that moment (the main
  model loaded, and the desktop or another program holds part of the card), 0 / 0 gave an index past the end of the
  card list. The layers are now split in equal parts in that case; the allocation then works or reports out of memory.
  Reproduced on an RTX 4070 with 1.5 GB of VRAM held by another program (v1.1.6: the same message through the
  launcher at 131,072 and 262,144 tokens).
- **Allocation errors name system memory, with the numbers.** A failed allocation of K/V cells in system RAM (pinned
  RAM) says so, with the size, the system commit and the free RAM. On Windows a failed `cudaMalloc` also prints the
  free VRAM and the system commit: there GPU memory takes system commit (RAM + page file) too, so that error can come
  while the card still has room. After a failed load the server prints the system memory figures. A failed host
  allocation in `ggml_init` is a message, not an assert. The drafter's context error names the drafter, not "MTP".
- **Launcher (Windows): system-memory preflight.** It counts the VRAM that other programs hold, from the Windows GPU
  memory counters (also the part that Windows moved out of VRAM for now; in the plan when the display is on the card,
  else a note). Before the start it compares the pinned RAM of the planned window (the K/V cells in system RAM and the
  two-stage head) with the free RAM, and its commit with the free commit. When the window does not fit, it starts with
  the largest window that does (a multiple of 32,768) and prints a `memory` line with the numbers; with
  `KINTSUGI_DRAFT=auto` it takes MTP + lookup when that keeps a larger window. When DFlash2 leaves few K/V cells in
  VRAM, a note says how many MTP + lookup would keep. New settings: `KINTSUGI_MEMCHECK=0` (keep the full window),
  `KINTSUGI_CACHE_RAM` (the server's prompt cache in RAM, default 4096 MiB), `KINTSUGI_GPU_COUNTERS=0`.
- Checked: the RTX 4070 runs above give `invalid vector subscript` with v1.1.6 and start with v1.1.7; with an
  emulated PC that has 1.1 GB of RAM free, v1.1.6 stops at the pinned-RAM allocation and v1.1.7 starts at 196,608 tokens
  (DFlash2) or 229,376 (MTP + lookup with `KINTSUGI_DRAFT=auto`). Outputs equal to v1.1.6 (50 of 50 reference prompts
  token-identical on Windows and on Linux), speed within 1.4 % of v1.1.6.
- From the RTX 5070 report of xgxx666 (#17). Engine `7d9bb6296` = v1.1.6's with these fixes. Linux: the same launcher as
  v1.1.6, the new engine. Model file unchanged.

## v1.1.6 (2026-11-24)

- **`max_tokens` with thinking on.** A client `max_tokens` (or `max_completion_tokens`) of 4,096 or more is now kept.
  The thinking of that request then ends early enough to leave room for the answer (its reasoning budget becomes
  `max_tokens` minus 1,024; new engine option `--reasoning-max-tokens-honor 4096`). A smaller cap is still raised to
  24,576: in our test a cap of 400 with thinking on ended 3 of 4 requests inside the thinking, with no answer. Caps
  of 24,576 or more do not change, and with thinking off every cap is kept, as before. In our test (RTX 4070), a prompt that thinks for a
  long time with `max_tokens: 4096` gave 10,978 tokens on v1.1.5 and 4,096 on v1.1.6 (the thinking ended at 3,077
  tokens, then about 1,500 characters of answer).
- **Saved chats when the app does not send the reasoning back** (most OpenAI-style apps, with thinking on). A new long
  chat now also saves before its first request, in the background (the request does not wait for the write). Before,
  the only save of the first turn was the one after the answer, and that state is not a start of the next request when
  the reasoning is dropped: a restart before the third turn read the whole chat again. Measured (RTX
  4070): turn 2 right after a restart starts in 1.9 s for a 63k-token chat and in 6.3 s for a 231k-token chat
  (v1.1.5: 54 s and 378 s); the first token of turn 1 comes as fast as before (54.4 s against 54.1 s; 379.4 s
  against 377.0 s).
- **Less disk use for saved chats (#12).** The save after an answer is now a small addition to the first save, not a
  second full save. When a chat shows that it rewrites the answers (for example it drops the reasoning), its saves
  after an answer that can not be restored any more are removed at once, and such a chat no longer gets the idle
  full save that replaced its useful saves. The same 4 turns with two restarts: 4.67 GB in
  `slots` for a 231k-token chat (v1.1.5: 13.81 GB) and 1.95 GB for a 63k-token chat (v1.1.5: 4.71 GB).
- **`--backend-sampling` is gone from the launchers.** It was turned off for every request with thinking or tool
  calls (with a warning line for each), and gave no speed with thinking off. Side by side
  on the RTX 4070 (thinking off, a fresh server for each run, 2 runs each): 77.6 against 77.6 tokens/s (v1.1.5 /
  v1.1.6, MTP at 4k), 66.4 against 67.1 (MTP at 64k), 92.2 against 92.2 (DFlash2 at 4k): equal within 1.1 %.
- **Linux:** the engine binaries search only their own folder for libraries (`RUNPATH $ORIGIN`; before, the path of
  our build folder was in it too).
- From the RTX 3060 report of Doğukan Ürker (@DogukanUrker, #15). Engine `8f12baacf` = v1.1.5's with the
  `max_tokens` change in the server; the GPU code is the same bytes as v1.1.4. Model file unchanged.

## v1.1.5 (2026-11-24)

- **Tool calls with `tool_choice: "required"` always end.** The grammar did not allow the end of the turn before a
  call, and the text before the call had no limit. On a turn that needs no tool ("Hi there!"), the model answered in
  text and then could not stop. Now the text before the call is at most 1,024 characters (no `<`), and then only the
  call is allowed. In our test (10 tries of "Hi there!" with two tools, thinking on), 5 of 10 ran on without a call
  on v1.1.4; on v1.1.5 10 of 10 end with a call (the longest in 8.6 s), on the plain server and through the layer.
- **`tool_choice: "none"` no longer leaks a raw `<tool_call>` block.** The model is not shown the tool definitions
  with "none" (the approach of llama.cpp PR #30434 by frozenblade1224), and the grammar does not let it start a call
  (with tool calls in the earlier turns, the model copied the call format without the definitions). It answers in
  text. In our test, 10 of 10 replies on v1.1.4 were a raw call; on v1.1.5 0 of 40 were a raw call and 0 of 40 were
  empty (plain server and layer, with and without a tool call and its result in the earlier turns).
- **`/v1/models` lists the model as `kintsugi`**, not as the path of the model file. `KINTSUGI_ALIAS` sets another
  name; an `--alias` in `KINTSUGI_EXTRA` wins.
- **The layer stops when the server stops during the load**, and the launcher prints the last lines of the server log
  (Windows and Linux, with and without `--wait` / `-Wait`). The Linux launcher also names a missing shared library
  before the start (`ldd` check). Patch by Doğukan Ürker (@DogukanUrker).
- **No tracebacks in the layer log** from the launcher's `/health` checks while the model loads: the layer answers 503
  until the server is up, and a client that hangs up is one log line.
- **Linux README:** the report template, with Linux paths and fields.
- Reported by Doğukan Ürker (@DogukanUrker) on an RTX 3060 12 GB with Linux (#15), with every request and number to
  reproduce it. Engine: v1.1.2's (`b9c5b427d`) with the tool_choice changes (`d512c2d77`); the compute DLLs are
  the same bytes as v1.1.4. Model file unchanged.

## v1.1.4 (2026-11-23)

- **Launcher only: which setting to lower when the VRAM is short.** When you set `KINTSUGI_CELLS` by hand and the
  value is higher than this card can hold with the drafting mode, the launcher prints the safe maximum (its own count
  for this card, this mode and the VRAM in use) and what to do: "lower KINTSUGI_CELLS to N, or set KINTSUGI_DRAFT=mtp".
  It keeps your value. Amel (@donamelo) reported an RTX 3080 Ti 12 GB with a display on the card (329 MiB in use before the
  start) and 83,712 cells set by hand: with DFlash2 the first prompt read failed ("failed to allocate compute pp
  buffers"). On a rented RTX 3080 Ti with 328 MiB held we got the same failure; the safe maximum there is 64,000 cells
  with DFlash2 (42,752 with the display margin) and 118,016 with MTP.
- **`KINTSUGI_DRAFT=dflash` and a failed warm-up:** the launcher now prints the error lines (and, for out of memory,
  the setting to lower), keeps the log as `logs/server-<port>.dflash-failed.log`, stops the server and the layer, and
  exits with code 1. It no longer says "ready" for a server that cannot read a prompt. With `KINTSUGI_DRAFT=auto` the
  v1.1.3 fallback to MTP stays.
- **Warm-up:** with `KINTSUGI_UB` above 1024, the warm-up prompt is longer, so that it fills one full micro-batch and a
  shortage shows at the start. At the default (1024) it does not change (1,337 tokens).
- Checks: the launchers print the same settings and server command as v1.1.3 in every drafting mode (Windows and
  Linux); the start cases (defaults, too many cells with dflash and with auto, MTP, cells under the maximum, and the
  v1.1.3 fallback cases) pass on an RTX 4070 with Windows and on an RTX 3080 Ti with Linux, and again from the
  release zip and tarball, with no server or layer left running after each. On Windows, too many cells did not fail:
  the driver moved 9 MiB to system RAM and the launcher printed its SPILL line. The engine and the model file do not
  change: download only the new zip or tarball.

## v1.1.3 (2026-11-22)

- **Launcher only: DFlash2 falls back to MTP once.** When the launcher picks the DFlash2 drafter by itself (the drafter
  file is in `models`, `KINTSUGI_DRAFT=auto`) and the server stops during the load or the warm-up request fails with
  it, the launcher keeps that log as `logs/server-<port>.dflash-failed.log`, prints its error lines, and starts once more
  with MTP + lookup drafting. `KINTSUGI_DRAFT=dflash` still stops with the error. A user reported a DFlash2 warm-up
  failure on an RTX 3080 Ti 12 GB with Windows; on a rented RTX 3080 Ti with Linux we could not make it fail (VRAM peak
  10,988 MiB of 11,901 at our test settings), so please send us the kept log if you see the fallback note.
- The launcher no longer says "ready" when the server stopped during the warm-up request.
- Checks: the Windows launcher prints the same settings and server command as v1.1.2 in every drafting mode; five start
  cases (DFlash2, a broken drafter, a refused warm-up, a forced broken DFlash2, MTP) pass on an RTX 4070 with Windows
  and on an RTX 3080 Ti with Linux, with no server or layer left running after each. The engine and the model file do
  not change: download only the new zip or tarball.

## v1.1.2 (2026-11-22)

- **Optional images.** Download Qwen's vision projector (`mmproj-Qwen3.8-27B-Q8_0.gguf`, 629 MB, from ggml-org's
  Qwen3.8-27B-GGUF page) into `models`, and the launcher turns images on: in chat requests (OpenAI and Anthropic
  formats) and in tool results. On a card under 16 GB the projector runs on the CPU (no VRAM cost, 5-25 s per image);
  from 16 GB on the GPU (1-3 s). `KINTSUGI_VISION=auto|cpu|gpu|off`. With images on, drafting is MTP + lookup (the
  DFlash2 drafter does not work with images yet). Our checks: 19/20 on our image set (the same as stock llama.cpp with
  the same files), images after a 117k-token conversation 4/4, the same text output with the projector loaded (50 / 50
  prompts), Claude Code 5/6 plus an image task. The built-in web page is not tested with images.
- **RTX 50 (Blackwell) and H100 / H200 (Hopper).** The engine now has native code for RTX 50 (sm_120) and Hopper
  (sm_90), as well as RTX 20 / 30 / 40, and portable code (compute_90 PTX) for newer cards. Tested on rented Linux machines
  (RTX 5070 12 GB, H100 80 GB): the same model fidelity as our RTX 4070 (mean KL on the quant-challenge golden set
  0.056414 and 0.056407 vs 0.056398; top-1 within 0.02 points), 24 / 24 needles and 20 / 20 exact code copies at 117k
  and 245k tokens, tool calls t1-t4, and no memory spill. CUDA loads only your card's code, so the other cards' code
  costs no VRAM or speed, only download size (Windows zip 679 MB, was 581 MB; Linux tarball 786 MB, was 684 MB).
- **Newer cards** (for example B200, or compute capability 12.1) run the portable code. The driver compiles it at the
  first start and keeps it in its cache: in our test (an RTX 5070 run on that code) the first start took about 1.5
  minutes and later starts about 10 s. The launcher sets a 4 GiB cache for these cards. On Windows this needs a driver
  that supports CUDA 13.4. Not tested by us on such cards.
- **The launcher checks the card** (compute capability) and stops with a clear message on a card the bundle has no code
  for (GTX 10 and older, V100, A100). On a card with less than 12 GB it prints a clearer warning.
- **Linux: the web chat page works** (http://127.0.0.1:8080/); v1.0.4-v1.1.1 Linux engines were built without it.
- A grammar fix from llama.cpp (#32381, Aldehir Rojas): an anchored tool-call trigger pattern no longer falls back to
  a search. Kintsugi's own tool calls use a fixed tag, so they do not change.
- RTX 20 / 30 / 40: no change in output. On our RTX 4070 the v1.1.2 engine gives the same tokens as v1.1 (50 / 50
  prompts) at the same speed.
- Engine source `b9c5b427d`. Windows: `Kintsugi-27B-v1.1.2-win-x64.zip`, sha256 `64c53e48886f95e083f41223296aeb4dc30f8f6630bdca91db6d03d0d190e4e3`. Linux:
  `Kintsugi-27B-v1.1.2-linux-x86_64.tar.gz`, sha256 `46f19175b63e6a425f2f2ff9face014aa1f36f2bba6185bc26203689e756d86a`.

## v1.1.1 (2026-11-21, Linux only)

- **Linux: the engine no longer needs NCCL (libnccl.so.2).** The v1.0.4 and v1.1 Linux engines did not start on a
  machine with only the NVIDIA driver installed (the start stopped with "error while loading shared libraries:
  libnccl.so.2: cannot open shared object file"). The engine is now built without NCCL, and `bin/` also carries the
  OpenMP runtime (`libgomp.so.1`). No other libraries are necessary.
- The model file, the engine source (`5f393adb5`) and the numerics do not change.
- The README in the tarball names the v1.1.1 tarball in its quick start (the v1.1 tarball still said v1.0.4 there).
- Tested on a machine with only the NVIDIA driver (Ubuntu 22.04.5, driver 575.51.03, RTX 4060 Ti 16 GB): it starts and
  passes the release smokes; the output is token-identical to v1.1 on the same machine (50 / 50 prompts).
- Windows: no change. The v1.1.1 release also carries the unchanged v1.1 Windows zip and engine source.
- Linux: `Kintsugi-27B-v1.1.1-linux-x86_64.tar.gz`, sha256 `0d55dd1bc0e943276208ea8343e95d93a42b3f5a025c11c7000c9d95e092d701`.

## v1.1 (2026-11-21)

- **Faster decode with an optional drafter.** Download `dflash-Qwen3.8-27B-Q4_0.gguf` (1.1 GB) from [Hugging
  Face](https://huggingface.co/CaryPalmer/Kintsugi-27B) into `models`. The launcher then uses it (the `spec` line says
  "DFlash2 draft 7"): on an RTX 4070 (the shipped settings), about 25-35 % faster decode at 4k-64k tokens of context,
  about 23 % at 117k, and the same speed at 245k. Without the file, the launcher uses MTP + lookup as before and prints
  one note. `KINTSUGI_DRAFT=mtp|dflash|off` chooses by hand. The drafter is Inco AI's DFlash2 in ggml-org's Q4_0 GGUF,
  unchanged (Apache-2.0).
- **The launcher reads the memory that the NVIDIA driver keeps for itself** ("reserved" in the `kv` line: 272 MiB on
  our Windows RTX 4070, about 410 MiB on Linux RTX 4070s) and keeps the server under the rest. Before, on a card with a
  large reservation, the server could stop with "out of memory" a few requests after the start (seen on Linux with the
  drafter). With the drafter, the launcher also keeps 128 MiB more room for the CUDA graphs of drafting.
- The engine (`5f393adb5`) works with NVIDIA drivers that refuse the default pinned-memory type (Linux 570): it uses
  another type and writes one WARN line. No false "spill at load" message when the GPU memory has room left.
- The `kv` line says why it chose its memory margin. A model file reached through a symbolic link is sized correctly.
- On RTX 20 (Turing) cards, drafting (MTP or DFlash2) is not bit-identical to one-token decoding (near ties can round
  the other way); the fidelity is the same. On RTX 30 / 40 it is bit-identical.
- Windows: `Kintsugi-27B-v1.1-win-x64.zip`, sha256 `20660dcdb2f28d5a58a527ca0d1a4e9a82568f53e6877232c292dfb1c631d8e9`.
- Linux: `Kintsugi-27B-v1.1-linux-x86_64.tar.gz`, sha256
  `e03537ecfc0e53d7ff13e3c6bcec1bea74547a301d13c4d497d9d3b1542b4079`.
- Engine source: `Kintsugi-27B-v1.1-engine-src-5f393adb5.tar.gz`, sha256
  `ded8fd4ee8c67c1088b173bd49a21ab201a1407d1ee64b2bcd01f9d3ebcaf4a6`.

## v1.0.4 (2026-11-21)

- A Linux bundle (x86_64): `Kintsugi-27B-v1.0.4-linux-x86_64.tar.gz`, sha256
  `19e43162561de515713e52158ade72e8164aa42ba40704ef8f5462033c92b28a`. Same engine features, defaults and checks as
  the Windows bundle; launcher `start-server.sh`, stop `stop.sh`. Tested on Ubuntu 22.04 and 24.04 (RTX 4070).
- The Linux engine (`Kintsugi-27B-v1.0.4-engine-src-af70fc544.tar.gz`, sha256
  `553c2222a156f5734be39206b19cb0bbd084d881bc473c9298d340ad807edd00`) works with NVIDIA drivers 570 and newer: on a
  driver older than the 580 family it uses another type of pinned system memory and writes one WARN line (tested on
  driver 570.133, RTX 2080 Ti).
- Windows: no change. The Windows zip stays the v1.0.3 file.

## v1.0.3 (2026-11-20)

- The launcher checks the NVIDIA driver before it starts. With a driver older than 580, it stops and tells you to
  update the driver. Before, an old driver let the engine fall back to the CPU: the server said "ready" but answered
  very slowly, with no message.
- After the model loads, the launcher also checks that the engine uses the GPU. If not, it stops with a clear message.
- The engine files are the same as in v1.0.2.
- Zip: `Kintsugi-27B-v1.0.3-win-x64.zip`, sha256 `ac7b3b541fdff682e596d883bb841bb5fb5e84db4a9c10ad6c1dc51637b1b61b`.

## v1.0.2 (2026-11-20)

- Claude Code and OpenAI Codex work. Before, both stopped on the first request with "System message must be at the
  beginning": Claude Code sends a system message after the first turn, and Codex sends two developer messages. The
  bundle now has its own chat template (`templates\kintsugi.jinja`) that accepts them. For all other requests the
  template gives the same prompt as before: 52 test chats gave byte-identical prompts and answers.
- New harness page (`HARNESSES.md` in the zip; [harnesses/README.md](../harnesses/README.md) here): the settings for
  Claude Code, Codex, Pi and OpenCode. Each harness passed 5 of 6 coding tasks, with no malformed tool calls, no leaked
  tags and no loops.
- `$env:KINTSUGI_CHAT_TEMPLATE = "model"` uses the template inside the model file; a path uses your own template.
- The engine files are the same as in v1.
- Zip: `Kintsugi-27B-v1.0.2-win-x64.zip`, sha256 `15e1fcfb17260ab3daea6edd747f55b332322f175d99d1d5f460e7e35853428a`.

## v1.0.1 (2026-11-20)

- The layer streams `/v1/messages` (Claude Code) and `/v1/responses` (Codex) live. Before, those answers arrived in one
  piece at the end.
- API-key headers (`x-api-key`, `anthropic-*`, `openai-*`) go through the layer.
- `stop.ps1` waits (up to 30 s) for a chat save in progress, so a stop right after a long answer keeps that chat.
- The engine files are the same as in v1.
- Zip: `Kintsugi-27B-v1.0.1-win-x64.zip`, sha256 `e80fa76c23ed51600a0f4972c84dbb2e2a3d8fe45a7f2aa36e4ebfa1b2b4295e`.

## v1 (2026-11-20)

- First public release: the engine (a llama.cpp fork with EXL3 trellis kernels, built for RTX 20 / 30 / 40), the
  launcher, the saved-chat layer, licences and credits.
- Zip: `Kintsugi-27B-v1-win-x64.zip`, sha256 `e69f66d3e18bfc6b3b6d9ebf8aae345c511571162daf6435962398dc68d6ce02`.
