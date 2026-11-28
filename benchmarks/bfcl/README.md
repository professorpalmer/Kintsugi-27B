# BFCL multi-turn: Kintsugi-27B and full-precision Qwen3.8-27B

![Kintsugi-27B vs Qwen3.8-27B BF16 on BFCL multi-turn, in the same setup](../kintsugi-vs-bf16-bfcl.png)

We ran the Berkeley Function Calling Leaderboard (BFCL) v3 multi-turn tasks on Kintsugi-27B and on the model it is
made from, Qwen3.8-27B at full precision (BF16). This is our own measurement of our own model and its base model.

- **2026-11-24 and 11-25:** BF16 in a reference setup (A100, f16 K/V, no drafting), and Kintsugi-27B with its release
  launcher (RTX 3090, launcher defaults). Two different setups.
- **2026-11-28:** Kintsugi-27B again, in the **exact BF16 reference setup** (the same card model, engine build, cache
  precision, server flags, template, layer, client and per-call seeds; only the model file changes). We wrote the
  words for the result before the run.

## Result

| Category (200 entries each) | Kintsugi-27B, BF16 setup | Qwen3.8-27B BF16 | Difference | Kintsugi-27B, release setup |
|---|---:|---:|---:|---:|
| base | 148 | 139 | +9 | 149 |
| missing function | 117 | 94 | +23 | 108 |
| missing parameter | 106 | 101 | +5 | 109 |
| long context | 136 | 127 | +9 | 139 |
| **All 800 entries** | **507 (63.4 %)** | **461 (57.6 %)** | **+46** | **505 (63.1 %)** |

- **In the same setup, Kintsugi-27B is above BF16.** Difference +46 of 800; sign-flip p = 0.00056 by scenario; 95 %
  interval +21 to +71. Kintsugi-27B passes more entries in 63 scenarios, BF16 in 29, and the two are level in 108.
  These words were fixed before the run: "above BF16 in the same setup" only if the lower end of the interval is
  above 0.
- **No setup effect is shown.** Kintsugi-27B in the BF16 setup against Kintsugi-27B in the release setup: +2 of 800,
  p = 0.91, 95 % interval -16 to +20. The setup changes which entries pass (80 entries differ), not the total.
- **Release setup against BF16** (the first comparison, two setups): 505 against 461, +44, p = 0.0011, 95 % interval
  +19 to +69.
- **Run-to-run noise.** A second run of Kintsugi-27B in the release setup, with other per-call seeds, passes 504
  (difference -1 of 800; 13 entries changed).
- **The gap is not one habit.** It is spread over many kinds of failure: wrong final state, a text reply where a call
  was needed, and wrong responses. In the same-setup comparison, the largest kind carries about a fifth of the gap.

## Settings

| | Kintsugi-27B, BF16 setup (11-28) | Qwen3.8-27B BF16 (reference, 11-24 / 25) | Kintsugi-27B, release setup (11-25) |
|---|---|---|---|
| Model file | `Kintsugi-27B-12G.gguf` (the release file, 2.47 bits per weight; sha256 `0510bae8...`, checked on each box) | `Qwen3.8-27B-BF16.gguf` from ggml-org (53,808,282,240 bytes) | `Kintsugi-27B-12G.gguf` |
| Engine | Our engine at commit `af70fc544`, built on the box with the same script as the reference; f16 K/V; no drafting; no two-stage head | The same | The v1.1.7 release engine and launcher, launcher defaults (q4_0 K/V, two-stage head, MTP + lookup drafting) |
| Card | Rented A100 SXM4 (80 GB), one server per card | Rented A100 SXM4 (80 GB) | Rented RTX 3090 (24 GB). At these prompt lengths the K/V cache sits in VRAM as on a 12 GB card. |
| Same for all three | Chat template (`templates/kintsugi.jinja` of the release), the release layer in front of the server, thinking budget 20,480 tokens, the client below | | |

**Sampling (all three runs):** temperature 0.001 (the BFCL default; the release default for chat is 1.0) and
reasoning effort "medium" (the release default). Each model call sends its own seed (from the entry id and the call
index); the same-setup run used the same seed for each call as the BF16 run.

**BFCL:** gorilla `berkeley-function-call-leaderboard` at commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`, the four v3
multi-turn categories (800 entries). Native function calling: BFCL's official `OpenAICompletionsHandler` sends the
functions as OpenAI `tools` to `/v1/chat/completions`, and the server returns `tool_calls`. Scoring is the official
`bfcl evaluate`.

**Our changes to the client** (see [bfcl_run.py](bfcl_run.py); everything else is the official code):
- Each model call sends its own seed (from the entry id and the call index), so no two calls share a seed.
- The reasoning text of each reply is copied into the result file, for reading only.
- The client timeout can be set. The default of the OpenAI SDK is 600 s per request. BF16 on the A100 decodes at about
  28 tokens per second, so two of its long calls timed out. We ran those 2 entries again with a 3,600 s timeout
  (one now passes; Kintsugi-27B fails the other one too). The table uses the repaired run. The same-setup run used
  3,600 s for every entry, which gives the same result as that rule in one pass; no entry timed out.

## What this does not show

- **One benchmark, at one sampler setting.** Each setup ran once (the release setup twice). The cause of the gap is
  not known.
- **BFCL multi-turn is no longer a clean held-out set for us.** The first runs (11-24 / 25) came after the model file
  was frozen. Since 11-26 we have used parts of this set to study the model's habits (missing function) and to check
  the v1.2.3 tool rules (base). The
  same-setup run is the first look at this pairing, with its words written before the run, but new runs on this set
  are not held-out.

## Check the numbers

The per-entry results are in this folder (`id`, `pass`; 1 = the official evaluator passed the entry):
[kintsugi-27b-samesetup.csv](kintsugi-27b-samesetup.csv), [kintsugi-27b.csv](kintsugi-27b.csv),
[kintsugi-27b-repeat.csv](kintsugi-27b-repeat.csv), [qwen3.8-27b-bf16.csv](qwen3.8-27b-bf16.csv). With Python 3 and
numpy:

```
python bfcl_stats.py
```

It prints the tables, the scenario counts, the p values and the intervals above.

## Credits

BFCL is made by the Gorilla team at UC Berkeley (Apache-2.0). Qwen3.8-27B is made by the Qwen team.
