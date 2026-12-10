# Credits

Kintsugi-27B stands on a lot of other people's work. If we missed you, tell us and we will add you.

## The model

- **Qwen team (Alibaba)**: Qwen3.8-27B, the base weights, tokenizer, chat template and the pretrained MTP head
  (Apache-2.0). Every tensor that is not a coded projection comes from their BF16 release.
- **turboderp (exllamav3)**: the EXL3 trellis codec and MCG codebook, the `quantize_exl3` quantizer that made our fits,
  and the CUDA GEMV kernels in our engine (MIT).
- **Albert Tseng, Qingyao Sun, David Hou, Christopher De Sa (QTIP, Cornell RelaxML)**: the trellis quantization method
  that EXL3 builds on.
- **Escha Labs (Zihao Tu, Yangzihao Wang, Jiaming Pan and the escha-mlx authors)**: the Escha W2 format (EXL3 code with
  Hadamard input / output scales) and the `escha-mlx` reference, which our converter uses to compute the codec tables
  and our tests use as ground truth (Apache-2.0). Escha W2 was where this project started.
- **YourHighnessLA (L0xRE)**: the **bit allocation of L0xRE-V2, which Kintsugi-27B uses unchanged** (the choice of 2
  or 3 bits for each projection); the L0xRE / Escha W2 release and its format work, where this project started; and
  the L0xRE runtime, whose int8 prefill design we re-implemented as our fast read.
- **StillDeadcode (Qwen3.8-27B quant challenge)**: the public Hessians we fitted with, and the golden BF16 set and KL
  scorer we measured with (CC BY 4.0). The Hessians come from openly licensed corpora; credit to their publishers
  (Hugging Face FineWeb-Edu, EPFL FineWeb2-HQ, Wikimedia, Common Pile, BigCode The Stack, NVIDIA When2Call and the other
  sources listed on the dataset card).

## The engine

- **The ggml authors and every llama.cpp contributor** (ggml-org, MIT): the engine is a llama.cpp fork.
- **Ajay9o9 (AjHomelab), llama.cpp-escha**: the Escha op for ggml (CPU and CUDA), native dense Qwen3.8-27B W2 support,
  the tensor-core prefill, the MTP verify speed-up (MIT). Our port starts from these commits, with their authorship kept.
- **spiritbuun, buun-llama-cpp**: the ggml port of the exllamav3 kernels that showed the GEMV split without a
  cooperative launch (MIT).
- **PrismML (Pasha Khosravi, Brian / bri-prism, Pooya Khosravi)**: the llama.cpp fork our engine descends from (MIT),
  including the DFlash and speculative-decoding fixes and the GB10 kernel work.
- **sudoingX**: the batch-invariant mode (`GGML_CUDA_BATCH_INVARIANT`) and the planar activation layout; our identity
  checks depend on it.
- **Chirag Patnaik**: DFlash2 support in llama.cpp (local convolution + candidate selector).
- **alesha-pro**: the Mirai S port to ggml in our engine base, and the control-vector projection mode.
- **Mirai Labs**: the Mirai S trellis codec whose port is in the engine base (its kernels are left out of this build).
- **usmaneth**: DFlash fix for borrowed embeddings and head with Hadamard transforms; review fixes.
- **zhaoyilun**: Hadamard inverse on the MTP token-embedding lookup for qwen35.
- **cklxx**: made the CUDA ADD + RMS_NORM + MUL fusion reachable.
- **Empressia**: `input_image` in `function_call_output` for the server.
- **lenny76**: AVX-512 single-token flash attention, PQ2_0 VNNI GEMM, Hadamard tensors kept out of CPU repack.
- **abdulaziz**: PQ2_0 x86 AVX2 / AVX-VNNI kernels and fixes.
- **Scott Guyton**: SSE2 / SSSE3 and SYCL kernels for PTQ1_0 and PQ2_0.
- **Strike3D**: AVX2 / AVX-VNNI kernels for the Q1_0 repack path.
- **Ankit Khandelwal**: vectorized HIP PTQ1_0 dot product.
- **Mark Schatza**: native PQ2_0 unpacking in the HIP MMQ loader.
- **Jason Titus**: Metal PTQ1_0 mat-vec for two to four columns.
- **Tomer Weller**: Metal language 4.0 when the tensor API is there.
- **Aldehir Rojas**: the guard for anchored tool-call trigger patterns in the grammar (llama.cpp #32381), ported
  in v1.1.2.
- **frozenblade1224**: tool definitions held back from the model when `tool_choice` is "none" (llama.cpp PR #30434),
  the approach of the v1.1.5 fix.
- **cwriter**: the check that a saved prompt state has its full size (llama.cpp PR #30137), ported in v1.2.4.
- **sjoelund**: the report of the server that stops at a prompt-cache save when memory is short (llama.cpp issue
  #21436), with the context checkpoints as a second cause: the same failure that v1.2.4 fixes.
- **jpgaribotti (Juan Pablo Garibotti Arias)**: llama.cpp PR #30382, which fixes the same tool-call argument-order
  problem in the same way (optional arguments in any order); our v1.2.4 fix was written separately.
- **sb32445**: two engine speed settings (Kintsugi-27B issue #32), in the engine since v1.2.5 with their authorship
  kept: the K/V look-ahead for the cells in system RAM (`GGML_CUDA_KV_TIER_STAGING_AHEAD`, on by default in the
  launcher with the DFlash2 drafter) and the split GEMV for chosen output widths (`GGML_ESCHA_GEMV_SPLIT_OC`, opt-in).
  In v1.2.6, two more of their changes (pull requests #4 and #6 of the engine fork, authorship kept): the look-ahead
  warning lines of the tiered K/V cache come once per process and state, not again and again; and
  `GGML_ESCHA_GEMV_FAST=1`, an opt-in GEMV kernel path, with the same output bits in our check on an RTX 4070.

## Drafting

- **syv-ai / HyperQwen**: the idea to draft out of the prompt (lookup drafting), on in this bundle.
- **Jian Chen, Yesheng Liang, Zhijian Liu (z-lab, DFlash)**: block-diffusion speculative decoding.
- **Inco AI**: the DFlash2 drafter for Qwen3.8-27B (Apache-2.0).
- **ggml-org**: the Q4_0 GGUF conversion of that drafter, which the launcher uses when you download it (optional,
  from the model page).
- **ggml-org**: the Q8_0 GGUF of Qwen's vision projector (`mmproj-Qwen3.8-27B-Q8_0.gguf`), which the optional
  image mode uses (a separate download from their page).
- **Magnitude (magnitudedev)**: mixed K / V cache types on the tensor-core path. (Credited for the idea; that option is
  under test and not in this build.)

## Runtime pieces

- **NVIDIA**: the CUDA runtime and cuBLAS DLLs in `bin\` (NVIDIA CUDA EULA; not covered by our licences).
- **Bytecode Alliance (wasmtime)** and **VMware Labs (WebAssembly Language Runtimes)**, with **CPython (PSF)**: the
  sandbox of the tool layer (the code interpreter is off in this build).

## Benchmarks we report

HumanEval (OpenAI), AppWorld (Trivedi et al., Stony Brook NLP), WikiText-2 (Merity et al.).

## Kintsugi-27B itself

Cary Palmer ([professorpalmer](https://github.com/professorpalmer)): the fits, the bit map search, the clean rebuild,
the engine port and kernels, the tiered K/V cache, the two-stage head, the launcher, the tool layer, and the
measurements.

## AMD (ROCm / HIP) builds

- **Lazm**: the first Linux RDNA3 test (RX 7900 XTX). Lazm found the RDNA GEMV trap and its source line. On amd-rc1
  Lazm found why a long read stopped on native Linux (#11): the 20th context checkpoint, with a stack of the copy that
  never finished, the same stop on a stock llama.cpp build, and the workaround. This led to the checkpoints-off
  default of amd-rc2. Then Lazm found the cause: the locked-memory limit (`ulimit -l` 8192 KiB), with the control as
  a normal user (only the limit raised: 8/8 at 245,000 tokens with checkpoints on), and the systemd trap (the user
  manager's LimitMEMLOCK keeps a limits.conf line from reaching the session). This is the rule of amd-rc3. The
  amd-rc3 run on the same PC confirmed it (7 PASS, 0 FAIL; 8/8 at 245,000 tokens with checkpoints on, 927 s), and
  Lazm found that the systemd change needs a restart, not only a new login. These runs made amd-v1.0 possible.
  In #43 Lazm wrote six RDNA3 patches that are in the engine of amd-v1.1 (commit author Lazm, MIT):
  1. quantized K/V on the native WMMA flash-attention kernel of RDNA3, with the V sums in fp32;
  2. one kernel for the residual ADD, the control-vector projection and RMS_NORM * weight;
  3. the ADD + RMS_NORM * weight fusion, with a single-pass float4 kernel;
  4. RDNA3 GDN with 4 columns per warp, a transposed concat on dimension 0, and the decode SiLU * up fusion;
  5. an RDNA3 chunked GDN prefill with swizzled LDS, bf16x2 loads, fewer register spills and a split projection;
  6. a warp-per-row RMS_NORM * weight kernel and a fused RMS_NORM * weight + SwiGLU kernel.
  The patches apply to the AMD builds only. On RDNA3 the decode part of patch 1 is off by default (1 to 8 rows use the
  attention kernel of amd-v1.0); `GGML_CUDA_FA_MMA_DECODE_MIN_KV=256` turns it on (not batch-invariant on an
  RX 7900 XTX: with drafting on, the output can differ).
- **Abdelrahman Waref ([awaref.me](https://awaref.me/))**: the first Windows RDNA3 test (RX 7900 XTX,
  amd-test-win1: KL -0.15 % against our CUDA engine, all checks PASS).
- **Mustafa YILDIRIM ([@mustafayildirim](https://github.com/mustafayildirim))**: the first RDNA4 test (Radeon AI PRO
  R9700, Linux). The amd-test-3 run found the missing hipBLASLt library on gfx1201; amd-test-4 passed every check.
- **loadnl**: two full Windows RDNA3 runs on an RX 7900 XT (#7 and #20). The amd-test-5b run (#20) passed every
  check, with KL -0.11 % against our CUDA engine.
- **luluijn**: the first test on a PC with an AMD integrated GPU next to the card (RX 7800 XT, Windows 10, #23),
  which shows how the builds choose the device. The test with `HIP_VISIBLE_DEVICES=1` led to the automatic choice
  of the discrete GPU in amd-rc2. The amd-rc2 run on the same PC confirmed it (8 PASS, 0 FAIL, the card chosen by
  itself, KL -0.03 % against our CUDA engine): the Windows files of amd-v1.0.
- **user12043**: the first report from an AMD processor with Radeon 8060S graphics (gfx1151, Garuda Linux, #33).
  The builds have no code for this chip; the report shows that the self-test then stops at step 1 with a plain
  message.
- **RichardYule**: the first RDNA4 test on native Windows (RX 9070 XT, Windows 11, an integrated GPU next to the
  card, #40). The amd-v1.0 run passed every check (7 PASS, 0 FAIL, the card chosen by itself, KL +0.01 % against our
  CUDA engine), with extra recall checks at 18,269 and 49,410 tokens. Their DFlash2 and MTP numbers of that card in
  #40 (DFlash2 slower than MTP + lookup, with fewer drafts accepted) are why the amd-v1.1 launchers use MTP + lookup
  by default and keep DFlash2 opt-in. The report also shows a context window that
  is smaller than the card allows when other programs hold VRAM at the start; the cause is open in #40.
- **turboderp (exllamav3)**: the ROCm port of the EXL3 kernels: the emulated tensor-core fragments (`ptx_rocm.cuh`)
  and the native RDNA GEMV kernels (the one-row kernel, the multi-row core, and in amd-test-5 the "tiles" core,
  the multi-row design and the fused rotation epilogue), MIT.
- **Piotr Wilkin (ilintar), with Johannes Gäßler**: WMMA flash attention for head size 256 on RDNA
  (ggml-org/llama.cpp #28102); a test switch in the AMD builds.
- **fox5611**: the fixed hipBLAS workspace (ggml-org/llama.cpp #31838); a test switch in the AMD builds.
- **Aman Gupta and gianni-cor (Tether, qvac-fabric), with the ggml authors**: the chunked GDN kernel
  (ggml-org/llama.cpp #29353), which also has an RDNA3 form; a test switch on RDNA3 in the AMD builds.
- **Niko1221 (Strata)**: what Strata's HIP builds show about how to ship ROCm on Windows (the DLLs next to the engine,
  the WDDM memory budget). Ideas only, no code (MIT).
- **AMD (ROCm 7.14, TheRock)**: the ROCm runtime and libraries in `bin/` (their licence texts are in
  `licenses/rocm/`).

## Reports and tests

- **Amel ([@donamelo](https://github.com/donamelo))**: DFlash2 VRAM reports on RTX 3080 Ti with exact settings and logs (v1.1.3 and v1.1.4).
- **Doğukan Ürker ([@DogukanUrker](https://github.com/DogukanUrker))**: the RTX 3060 12 GB Linux report (#15): the full
  262,144-token window on a second 12 GB card, speeds by depth, HumanEval, recall, and the tool-call, model-name,
  layer and log findings fixed in v1.1.5; the Linux launcher patch (a missing-library check, and the layer stops when
  the server stops during the load).

- **xgxx666**: the RTX 5070 report (#17) that led to the v1.1.7 fixes (the drafter load on a full card, the
  system-memory checks).
- **hyf03288**: the Ivy Bridge report (#21) with the exact diagnosis (the `shlx` fault in `ggml-cpu.dll` before the
  first log line), the test of the AVX + F16C library on a real Xeon E3-1230 V2, and the saved-chat layer fix in
  v1.2.1 (the layer now passes the web page's `x-conv*` headers, so a stream can be resumed).
- **XeonG**: the `slots` folder report (#12) that led to the v1.1.6 fix (saved chat states that a chat could never
  use again).
- **Killy (NetSphere lab)**: the voxel-pagoda prompt behind our bad-token check, and the independent test
  (2026-11-27) that found broken answers with the DFlash2 drafter and more than one request on one server (17 of
  1,164 answers at 10 requests per server, 0 with one request or with the drafter off). It led to the v1.2.2 fix (#25).
- **RaZieLRaH**: the report of a server that stopped five times with error 0xC0000409 on an RTX 5070 Ti laptop (#42),
  which led to the restart option of v1.2.6 (`KINTSUGI_RESTART`).
- **HoboStank**: the Hermes Agent section of the harness guide in this repository (`harnesses/README.md`, #41) and
  the [hermes-local-27b](https://github.com/HoboStank/hermes-local-27b) installer it links (pinned to tag v1.0.0).
  The plain model is the default entry; the refusal-vector entry is opt-in. Tested through Hermes on an RTX 5090:
  the plain entry refused 61 of 64 harmful prompts and gave 24 of 24 known answers.

## Citations

DFlash 2 (Inco AI, 2026, https://inco.ai/blog/dflash2/) and DFlash: Block Diffusion for Flash Speculative Decoding
(Jian Chen, Yesheng Liang, Zhijian Liu; ICML 2026). The drafter's card asks for both citations.

No person or company above endorses or sponsors this project.
