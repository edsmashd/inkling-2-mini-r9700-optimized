# Inkling 2 Mini on AMD Radeon AI PRO R9700 (Wave 14B)

A single AMD Radeon AI PRO R9700 in an external USB4 enclosure, attached to a USB4 host, now runs Thinking Machines' 26B Inkling 2 Mini at **147.88 tok/s median** (**162.04 tok/s on code**, **135.63 tok/s on prose**) with full 256K context in **22.53 GiB VRAM**.

Switch global KV layers to uncompressed FP16, and you get **140.91 tok/s median** on Uncensored (**133.72 tok/s** on Aligned, **172.16 tok/s** peak, **199.9 tok/s** on code edits, and **224.6 tok/s** on tool calls) at **15.92 to 16.54 ms/step**. Against the card's measured `571.76 GB/s` physical VRAM copy speed, the `15.5 ms` theoretical floor leaves almost nothing on the floor; this sits right at **94 to 97% of silicon bandwidth**.

Most people write off AMD cards on Windows as second-class hardware for local inference. They are wrong. The silicon was never the bottleneck; the software stack was leaving more than half the card idle.

Everything I needed to build it is in this repository (one-click model download, full source patch, custom `gfx1201` RDNA4 kernels, quantization recipe, calibration file, supervisory router, and raw benchmark logs). Code and recipes are MITNC-1.0 (MIT + NO CLAUDE); the quantized GGUF weights remain Apache 2.0 matching Thinking Machines' release.

---

## One-Click Download & Launch

Because GitHub limits git files to 100 MiB and Release assets to 2 GiB per file, the ~14.3 GiB Full `IQ4_NL` GGUFs are hosted two ways:
1. **Single-file GGUFs on Hugging Face:** [`Smashdowne/Inkling-2-Mini-R9700-IQ4_NL`](https://huggingface.co/Smashdowne/Inkling-2-Mini-R9700-IQ4_NL)
2. **Split Release chunks on GitHub Releases (`v1.0.0`):** auto-stitched and SHA-256 verified by the scripts below.

### Windows 11 (ROCm 10 + R9700 `gfx1201`)

Prerequisites: Git for Windows, Python 3.10+, LLVM-MinGW UCRT `gcc.exe` (`winget install MartinStorsjo.LLVM-MinGW.UCRT`), and AMD ROCm `amdclang.exe` on `PATH` (or set `$env:ROCM_PATH`).

```powershell
git clone https://github.com/edsmashd/inkling-2-mini-r9700-optimized.git
cd inkling-2-mini-r9700-optimized

# 1. Downloads Full IQ4_NL + DSpark Q4_K (HF first, auto-falls back to GitHub Releases + SHA-256 check)
# 2. Clones SaloQT/rdna4-amd-infer @ 0a45dc7, applies our Wave 14B patch + MITNC-1.0 kernels, compiles ie-serve.exe
# 3. Launches the OpenAI-compatible router at http://127.0.0.1:18173/v1
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

Want to pin GPU 1 instead of GPU 0 (useful if an iGPU or second display card occupies index 0), or run lossless FP16 global KV instead of compact `q4rot`?

```powershell
# Compact 22.53 GiB profile (default: q4rot global KV, 147.88 tok/s med, 162.04 code)
.\scripts\start.ps1 -Variant uncensored -GlobKv q4rot -GpuIndex 1

# Lossless 28.17 GiB FP16 256K KV profile (140.91 tok/s med, 172 tok/s peak)
.\scripts\start.ps1 -Variant uncensored -GlobKv f16 -GpuIndex 1
```

### Linux (ROCm + R9700 `gfx1201`)

```bash
git clone https://github.com/edsmashd/inkling-2-mini-r9700-optimized.git
cd inkling-2-mini-r9700-optimized

./scripts/download-models.sh all auto
./scripts/build-linux-rocm.sh
INKLING_HIP_DEVICE=0 python3 router/serve_inkling_router.py
```

---

## Why I Refused Fake Speed

Before any numbers make sense, you should know the non-negotiable rule behind every run in this project: **no speed bought by making the model dumber counts.**

Early in Wave 11 we quantized Inkling 2 Mini down to `IQ3_XXS` (`3.81 bpw`). It flew past our target, hitting **154.14 tok/s median** and **172.92 tok/s peak** across the benchmark panel. We also tested `CoreIQ4` (`4.26 bpw`). If all I wanted was a pretty screenshot for social media, I would have shipped `IQ3_XXS` and walked away.

Instead, we threw `IQ3_XXS` out. When you compress MoE experts down to 3.8 bits, subtle coding bugs, tool-call format drift, and long-horizon reasoning degradation creep in quietly. So I locked the quality bar at **Full `IQ4_NL`** (`4.71 bpw` on Aligned, `4.68 bpw` on Uncensored, calibrated with our own importance matrix for `KLD 0.0135` vs `Q8_0`), full `Q8_0` on attention/loop/embedding tensors, `Q4_K` on `output.weight`, and **zero-loss DSpark rejection sampling**. Then we went looking for the missing speed inside the GPU kernels instead of inside lower bit widths.

---

## Before & After (End-to-End Desktop Client Speed)

Every production number below was measured using the exact client SSE clock (`completion_tokens / (t_end - first_token)`) across our fixed 6-prompt panel (3 coding prompts + 3 technical prose prompts) plus realistic code edits and tool-call loops at `temp=0.6`, matching real UI speed rather than inflated server-only counters (our client parity sits at `100.7% to 100.9%`).

| Configuration | Quant & KV | Context | Overall Median | Code Median | Prose Median | Peak / Tool / Edit | Steady VRAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Baseline (`llama.cpp` Vulkan, Wave 1)** | Uncensored `AD-Q4_K`, `Q8_0` KV | 128K | `49.30 tok/s` | `49.31 tok/s` | `49.28 tok/s` | `49.47 tok/s` | `19.77 GiB` *(slow OOM above 2 chats)* |
| **Baseline (`llama.cpp` ROCm, Wave 1)** | Uncensored `AD-Q4_K`, `F16` KV | 128K | `48.77 tok/s` | `48.19 tok/s` | `48.94 tok/s` | `49.76 tok/s` | `20.89 GiB` |
| **Midpoint (`llama.cpp` ROCm + DFlash2, Wave 3)** | Uncensored `AD-Q4_K` + `DFlash2 Q8_0` | 128K | `70.88 tok/s` | `92.52 tok/s` | `63.83 tok/s` | `124.89 tok/s` | `22.45 GiB` |
| **Native RDNA4 Pre-Tune (`Wave 11b` Full `IQ4_NL`)** | Full `IQ4_NL` (`4.71 bpw`) + DSpark `Q4_K` | 32K–256K | `126.23 tok/s` | `135.35 tok/s` | `117.08 tok/s` | `156.89 tok/s` | `28.17 GiB` |
| **Production (`Wave 14B`, Contiguous `F16` KV)** | **Aligned `IQ4_NL` (`4.71 bpw`), `F16` KV** | **256K** | **`133.72 tok/s`** | **`146.24 tok/s`** | **`124.06 tok/s`** | **`167.7–224.6 tok/s`** | **`28.17 GiB`** |
| **Production (`Wave 14B`, Contiguous `F16` KV)** | **Uncensored `IQ4_NL` (`4.68 bpw`), `F16` KV** | **256K** | **`140.91 tok/s`** | **`149.94 tok/s`** | **`129.65 tok/s`** | **`172.16–199.9 tok/s`** | **`28.17 GiB`** |
| **Production Compact (`Wave 14B` + `q4rot` Global KV)** | **Uncensored `IQ4_NL`, `q4rot` Global + `F16` SWA** | **256K** | **`147.88 tok/s`** | **`162.04 tok/s`** | **`135.63 tok/s`** | **`166.43 tok/s`** | **`22.53 GiB`** (`9.33 GiB` free) |

Additional stress gates passed cleanly on the `Wave 14B` `F16` build:
- **192K Needle-in-a-Haystack Retrieval:** Passed cleanly at `192,047` prompt tokens (`3,306 tok/s` prefill, **`72.3 tok/s` decode** at 192K depth).
- **Deterministic Decode (`temp=0.0`):** `138.1 tok/s` median on Aligned `IQ4_NL`.
- **8-Agent Concurrent Swarm:** **8/8 agents clean**, `138.2 tok/s` aggregate across concurrent chats, **0 OOM crashes**.

---

## How We Got There: The 14-Wave Hill-Climb

I followed `@0xSero`'s `inference-optimisation-skill` loop throughout: compute the physical roofline first, find the bottleneck, change one variable at a time, validate on fixed code + prose prompts with zero skipped sanity checks, and reject anything that hurts quality or regresses under real workload.

Here is every phase, what we pushed each time, and what broke along the way.

### Waves 1–5: Fixing the Multi-Agent Wall on Stock `llama.cpp` (`49 -> 71 tok/s`)

Inkling 2 Mini is an unusual 26B Mixture-of-Experts model (`inkling2_loop`): it has 24 physical layers, and the middle 12 layers loop 3 times per token, producing **48 effective layer passes per token**. On stock `llama.cpp` ROCm over a `2.33 GB/s` USB4 link:
- Baseline sat at **`48.77 tok/s`** (`ROCm`) and **`49.30 tok/s`** (`Vulkan`), because 48 layer passes were firing ~5,700 tiny GPU kernels per token.
- Adding `DFlash2 Q8_0` speculative drafting plus HIP graph capture and P-core pinning (`cpu-mask ff`) pushed Uncensored to **`70.88 tok/s` median** (`92.52 tok/s` code, `124.89 tok/s` burst) and Aligned `Q8_0` to **`49.97 tok/s`**.
- Yet multi-agent stability kept failing: opening parallel agent streams spiked VRAM past `31.86 GiB`, triggering OOM crashes.

**What we built in Waves 4–5:** A lightweight OpenAI supervisory router (`serve_inkling_router.py`) tracking active streams with a `threading.Condition` lock, draining live requests cleanly before switching models while sending SSE heartbeats, plus `--kv-unified` slot sharing so 4 to 6 concurrent agents ran stably (`49.88 tok/s` agg across 6 agents on Uncensored) with **0 OOMs**.

Still, `~71 tok/s` solo was less than half of what `571.76 GB/s` memory bandwidth allowed (~`158 tok/s` unspeculated short-context ceiling, `250+ tok/s` speculated). Every step was choking on kernel launch overhead inside `llama.cpp`.

### Waves 6–8: Calibration, Parity Timing, and Quantization Discipline (`71 -> 87 tok/s`)

To get an honest yardstick, we reverse-engineered the SSE timing formula a local desktop client uses into `validate_dsh_speed.py` so every subsequent run measured real client-visible tokens per second. Then we generated an R9700 synthetic calibration corpus (`calibration/imatrix-calib.txt`) and `inkling2-imatrix.gguf` (`86.55 MiB`, 24 chunks x 512 tokens), lifting `IQ4_XS` on ROCm up to **`86.56 tok/s`** (`101.24 tok/s` code) and passing a `207,029`-token needle check. Even so, ~`85 tok/s` on `llama.cpp` remained launch-bound across those 48 looped passes.

### Waves 9–11: Bare-Metal RDNA4 Port (`87 -> 126 tok/s`)

Next we moved from general-purpose `llama.cpp` to **SaloQT's `rdna4-amd-infer`**, a C11 and hand-written AMDGPU `gfx1201` engine descending from Han Wang's `hanw/amd.c`. That engine already fused Inkling's looped attention, short convolutions (`SConv`), and 2-tier Band-B vocabulary shortlist (`28K -> 60K + 4K` at 0 VRAM). Porting it from Linux to Windows ROCm 10 uncovered five non-obvious blockers:

1. **Eleven `AMD clang 23` VGPR-to-SGPR errors:** Newer ROCm LLVM builds reject implicit scalar conversion on wave indices across five kernel files; wrapping `nk` in `__builtin_amdgcn_readfirstlane(nk)` compiled all 217+ Inkling kernels cleanly with zero register spills.
2. **Multi-GPU DXGI mismatch (`IE_DXGI_ADAPTER`):** Added `IE_DXGI_ADAPTER` in `hip.c` so VRAM checks read the compute card instead of card 0.
3. **Host-memory draft stall (`IE_EMBED_HOST=0`):** Zeroed `d->mk_w1.host = 0` in `model.c` so DSpark Markov transitions stay in VRAM instead of fetching over the `2.33 GB/s` USB4 bus on every draft token, and added load-time `F32 -> Q8_0` quantization for `loop_*` controllers (unlocking `H17` 4x loop fusion).
4. **Windows ROCm 10 HIP VMM crash (`HIP error 1`):** Calling `hipMemSetAccess` to grow virtual KV arenas past 4K crashes Windows ROCm 10. Setting `IE_KV_GROW=0` (and later `IE_KV_VMM=0`) allocates contiguous arenas cleanly and stopped every long-context crash.
5. **The silent CRLF shortlist killer:** Windows git converted `data/inkling2-shortlist/*.ids.txt` from LF to CRLF on checkout. That changed the file bytes, failed the startup SHA-256 check, and silently disabled the entire 2-tier shortlist! Forcing LF endings turned the shortlist back on immediately.

Then we converted Thinking Machines' official `mtp.safetensors` into `Inkling-2-Mini-DSpark-Q4_K.gguf` (`195.18 MiB`, 100% lossless Leviathan rejection sampling) and tuned `Wave 10` (`--draft 5 --draft-pmin 0.55`). That brought Aligned `Full IQ4_NL` (`4.71 bpw`) to **`126.23 tok/s`** and `IQ3_XXS` to **`154.14 tok/s`** (which we promptly rejected on quality grounds).

### Waves 12–14B: Custom RDNA4 Kernels to Hit the Bandwidth Roofline (`126 -> 148 tok/s`)

Now the fun began. Full `IQ4_NL` (`4.71 bpw`) was sitting at `17.28 ms/step` while reading roughly `~4.1 GB` effective per verify step, leaving ~2 ms/step on the table. Five surgical engineering steps closed that gap cleanly:

1. **Wave 12: Fixed `H36a` `egu` Wave-Repack Bug (`hip.c`):** Upstream wave-striped repacking (`K_INK_REPACK_IQ4NL_WAVE_R13`) only processed `ffn_down_exps` (`ed`) and skipped `ffn_gate_up_exps` (`egu`). Enabling wave-repack over both `ed` and `egu` restored full `ok=True` correctness on `IQ4_NL` with coalesced 512-byte wave loads across all 48 MoE passes.
2. **Wave 13: Brand-New Fused `IQ4_NL` Gate/Up + `SITU` + `Q8_0` Kernel (`ie_inkling_r18_iq4nl_situ.inc`, 409 lines):** Wrote `ie_inkling_gexp_iq4nl_wave_situ_compact_r18` (`T=2..16`, `VGPR=64, SGPR=52, spill=0/0, LDS=12032`) and its `T=1` sibling (`VGPR=53, SGPR=42, spill=0/0`). Pre-decoded LUT weights (`wl0..wh3`), LDS-staged `X`, 1-step weight prefetch, and inline `SITU` activation + `quant_wave()` Q8_0 output erased intermediate global `gate_up` memory writes across all 48 MoE layers (**`-1.1 ms/step`**, `+10 to +15 tok/s`). We also enabled `IE_INKLING_Q8_REPACK_ALL=1` across all 24 layers and calibrated ForeSpark (`IE_DS_FS_DVC=1.60`, `IE_DS_FS_D0MIN=1.75`, `IE_SAM_HI_TEMP_ML=9`).
3. **Wave 14: Eliminating Tree Speculation Unfusion (`ie_inkling_r18_tree_zero_unfuse.inc`, 824 lines):** Turning on `IE_DS_TREE=3` originally added a **`+1.35 ms/step` penalty** (`18.04 vs 16.69 ms`) because tree mode disabled `H15` attention+gate fusion, fell back to scalar SWA attention across 40 layers, and broke `H18` (`+48` launches) and `H20` (`+288` launches). Writing three zero-spill tree-aware `gfx1201` kernels (`rel_attn_ver_swa_wmma_tree_r18`, `wo_sconv_post_tree_r18`, `qkv_sconv_kv_tree_r18`) plus unlocking global `H15` dropped tree overhead from **`+1.35 ms/step` down to `+0.11 ms/step`**, lifting Full `IQ4_NL` to `140.91 tok/s` median and `172.16 tok/s` peak.
4. **Wave 14B: LDS X-Staging in Down-Projection & 256-WG Top-K Head:** Staging quantized expert intermediates into LDS (`6,800 B`, `VGPR=76, spill=0/0`) inside `ie_inkling_gexp_iq4nl_wave_ver_r13` cut global activation reads 8x across all 48 MoE down-projections, and wiring `K_INK_Q4K_HEAD_TOPK_256WG_R12` (`IE_INK_HEAD_256WG=1`, hoisted `tanhf`) shaved another **`-0.73 ms/step`**. Step time dropped to **`15.92 to 16.54 ms/step`** (**94 to 97%** of the R9700's `15.5 ms` memory ceiling).
5. **Compact Global KV (`q4rot` + `IE_KV_VMM=0`) & Cross-Pollination (`Nov 28`):** Adding `IE_KV_VMM=0` let `IE_KV_GROW=1` run safely on Windows ROCm 10 without `hipMemSetAccess`, unlocking `IE_INK_GLOB_KV=q4rot` (`4-bit` FWHT-rotated global KV while keeping all 20 SWA attention layers in full FP16). VRAM fell from **`28.17 GiB` down to `22.53 GiB`** (`9.33 GiB` free!) while live desktop parity validation on Uncensored jumped to **`147.88 tok/s` median**, **`162.04 tok/s` code**, and **`135.63 tok/s` prose**.

During final validation we also ported and benchmarked `Chromadera/nib` head-to-head on the same R9700 silicon. Checking Nib's `.hip` source revealed `__builtin_nontemporal_load` (`TH_LOAD_NT`) bypassing RDNA4's 64 MiB MALL cache on Inkling's 3x-looped layers; swapping those 5 weight sites to cached loads gave Nib an instant `+8.9% to +11.6%` decode speedup (`96.3 -> 107.5 tok/s` at `temp=0.6`, `169.3` peak), while Nib's batched multi-slot HIP Graphs (`186.2 tok/s` across 8 slots) and FP8 WMMA prefill (`6,068 tok/s`) give a clear roadmap for the next round.

---

## Dead Ends & Known Regressions (Skip These)

- **`IE_INKLING_Q4K_REPACK=1`:** Known output-head regression on `R74`; leave disabled.
- **`IE_INKLING_GRAPH=2`:** Only accelerates `T=1` single-token decode and slows `T=2..8` speculative verification; leave disabled.
- **`Q4_0` on MoE experts:** Identical 18 bytes per 32 weights as `IQ4_NL`, strictly worse perplexity; keep `IQ4_NL`.
- **`IQ3_XXS` (`3.81 bpw`):** Fast (`154.14 tok/s`), degrades reliability; rejected.
- **`IE_KV_GROW=1` without `IE_KV_VMM=0` on Windows ROCm 10:** Crashes past 4K context with `hipMemSetAccess` (`HIP error 1`).
- **`data/inkling2-shortlist/*.ids.txt` checked out as CRLF:** Breaks SHA-256 silently and turns off the Band-B draft shortlist. Our build script normalizes LF automatically.

---

## Repository Contents & Licensing

See [SPEC.md](SPEC.md) for hardware calculations, kernel register/LDS tables, patched file inventory, and quantization layout, and [NOTICE.md](NOTICE.md) for strict license separation:

- **`LICENSE` (MITNC-1.0):** `kernels/` (`1,233` lines of RDNA4 `gfx1201` kernels), `patches/rdna4-amd-infer-wave14b.patch` (`+285 / -61` lines across `hip.c`, `model.c`, `gen.c`, `serve.c`, and `.inc` files), `router/serve_inkling_router.py`, `scripts/`, `calibration/`, `configs/`, `benchmarks/`.
- **`LICENSE-APACHE-2.0` (Apache 2.0):** `Inkling-2-Mini-Aligned-IQ4_NL-fast.gguf`, `Inkling-2-Mini-Uncensored-IQ4_NL-fast.gguf`, `Inkling-2-Mini-DSpark-Q4_K.gguf`, `inkling2-imatrix.gguf` (hosted in GitHub Releases and on [Hugging Face](https://huggingface.co/Smashdowne/Inkling-2-Mini-R9700-IQ4_NL)).
- **Clean Upstream Handling:** Upstream `SaloQT/rdna4-amd-infer` (`hanw/amd.c`) currently declares no open-source `LICENSE` file, so zero upstream source files or compiled upstream binaries are mirrored here. Instead, `scripts/build-windows-rocm10.ps1` and `scripts/build-linux-rocm.sh` pull upstream cleanly from GitHub at pinned commit `0a45dc7`, apply our MITNC-1.0 patch and MITNC-1.0 kernels, and compile locally.

---

## Credits

- **SaloQT (`SaloQT/rdna4-amd-infer`)**: For building the RDNA4 `gfx1201` engine, wave-interleaved repacks, `H17` loop fusion, Band-B shortlist, ForeSpark, and OPT-Tree framework.
- **Han Wang (`hanw/amd.c`)**: For the original bare-metal C11 inference engine at the foundation of `rdna4-amd-infer`.
- **`@0xSero` / Sybil Solutions (`sybil-solutions/inference-optimisation-skill`)**: For the roofline-first, interleaved A/B optimization discipline that kept every experiment honest.
- **Thinking Machines (`thinkingmachines/Inkling-2-Mini`)**: For Inkling 2 Mini and the DSpark speculative drafter weights (`mtp.safetensors`).
- **Georgi Gerganov & `ggml-org/llama.cpp`**: For `llama-imatrix`, `llama-quantize`, `IQ4_NL`, and calibration tooling.

Any questions or issues running this on your R9700, just open an issue on the repo.

Cheers,  
**Edward Ashdown**
