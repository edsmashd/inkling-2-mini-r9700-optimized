# Technical Specification: Inkling 2 Mini on AMD Radeon AI PRO R9700 (`gfx1201`)

## 1. Hardware & Roofline Model

| Property | Measured Value | Notes |
| --- | --- | --- |
| **Target GPU** | AMD Radeon AI PRO R9700 (32 GiB) | RDNA4 `gfx1201`, wave32, FP16/BF16 WMMA, 64 MiB MALL (Infinity Cache) |
| **Dedicated VRAM** | `32,624 MiB` (`31.86 GiB`) | Zero display overhead when isolated (`HIP_VISIBLE_DEVICES` / `IE_DXGI_ADAPTER`) |
| **Device-to-Device Copy Bandwidth** | `571.76 GB/s` | Measured ROCm copy probe (theoretical peak `640 GB/s`) |
| **FP32 Compute** | `15.99 TFLOP/s` | Decode is strongly memory-bandwidth bound |
| **Host eGPU Link (USB4/PCIe Tunnel)** | `2.33 GB/s` H2D, `3.04 GB/s` D2H | No P2P; zero shared-RAM spillover mandatory (`~200x` slower if spilled) |
| **Physical Step Floor (Full `IQ4_NL`)** | `~15.5 ms/step` | `~4.1 GB` active expert + attention/head reads / `571.76 GB/s` + launch/sync |
| **Achieved Step Time (Wave 14B)** | **`15.92 – 16.54 ms/step`** | **94% – 97%** of hardware VRAM bandwidth roofline |

---

## 2. Model & Quantization Spec (`Full IQ4_NL`)

- **Architecture:** `inkling2_loop` (`26.4B` total parameters, `24` physical layers; `blk.6..17` looped `3x` = **`48` effective passes/token**, ~3.4B–5.4B active parameters/token).
- **Context & KV:** `262,144` tokens (`256K`). Only 8 layers use Global attention (`layers 5, 11, 17, 23` per loop structure, or 4/24 physical layers); 20 layers use Sliding Window Attention (`SWA`).
- **Tensor Allocation Strategy:**
  - `ffn_gate_up_exps` + `ffn_down_exps`: **`IQ4_NL`** (`4.68–4.71 bpw`, imatrix-calibrated via `calibration/imatrix-calib.txt` -> `inkling2-imatrix.gguf`, `KLD = 0.0135` vs `Q8_0`).
  - `attn_*`, `loop_*`, `token_embd`: **`Q8_0`** (high-precision routing, attention, and loop message states).
  - `output.weight` (LM head): **`Q4_K`** (paired with `K_INK_Q4K_HEAD_TOPK_256WG_R12` + 2-tier Band-B vocabulary shortlist).
  - `loop_*` controllers at load time (`model.c`): converted `F32 -> Q8_0` to unlock `H17` 4x fused loop kernel.
- **Speculative Drafter (`Inkling-2-Mini-DSpark-Q4_K.gguf`, `195.18 MiB`):**
  - Architecture: `dspark` (converted from Thinking Machines `mtp.safetensors`).
  - Layout: `29` `Q4_K` tensors + `Q8_0` `markov.w1` pinned cleanly to VRAM (`IE_EMBED_HOST=0`, `d->mk_w1.host = 0`).
  - Acceptance mechanism: **100% lossless Leviathan rejection sampling**, drafted up to `--draft 5` with `--draft-pmin 0.55`, ForeSpark (`IE_DS_FORESPARK=1`, `DVC=1.60`, `D0MIN=1.75`), and OPT-Tree (`IE_DS_TREE=3`, `P2=0.10`), plus 0-VRAM Band-B vocab shortlist (`28K -> 60K + 4K`).

---

## 3. Custom RDNA4 `gfx1201` Kernel Inventory (MITNC-1.0)

Verified via `llvm-readelf --notes` at **`0/0` VGPR/SGPR spills** and **`priv = 0`**:

### `kernels/ie_inkling_r18_iq4nl_situ.inc` (`409` lines)
- `ie_inkling_gexp_iq4nl_wave_situ_compact_r18` (`T=2..16`, `VGPR=64, SGPR=52, spill=0/0, LDS=12032 B`)
- `ie_inkling_gexp_iq4nl_wave_situ_t1_r18` (`T=1`, `VGPR=53, SGPR=42, spill=0/0`)
- Design: Consumes wave-striped `H36a` `IQ4_NL` `ffn_gate_up_exps` weights via pre-decoded 4-bit lookup (`wl0..wh3`, `ink_r13_rp_iq4_dot_pre`), stages quantized `X` activations in LDS, prefetches 1 step ahead, computes inline `SITU` gating activation, and quantizes directly to `Q8_0` (`quant_wave()`), eliminating global intermediate `gate_up` round-trips across all 48 MoE passes (`-1.1 ms/step`).

### `kernels/ie_inkling_r18_tree_zero_unfuse.inc` (`824` lines)
- `ie_inkling_rel_attn_ver_swa_wmma_tree_r18` (`VGPR=101, SGPR=67, spill=0/0, LDS=21504 B`): 16x16 FP16 WMMA SWA tree verification attention + optional fused `H15` `OP_GATE(sigmoid) + Q8_0` across all 40 SWA passes.
- `ie_inkling_wo_sconv_post_tree_r18` (`VGPR=60, SGPR=89, spill=0/0, LDS=512 B`): LDS-resident tree-aware `H18` `W_o + SConv(4-tap) + Post`, saving 48 kernel launches/step.
- `ie_inkling_qkv_sconv_kv_tree_r18` (`VGPR=88, SGPR=97, spill=0/0, LDS=132 B`): tree-aware `H20` `QKV + tree-depth q_clip + inline k_dyn/v_dyn + K/V SConv + vclip + f16 KV`, saving 288 launches/step.

---

## 4. Upstream Patch Summary (`patches/rdna4-amd-infer-wave14b.patch`)

Applies cleanly to `SaloQT/rdna4-amd-infer` commit `0a45dc7` (`+285 / -61` lines across 12 files):
- `engine/kernels/ie_inkling_kernels.c`, `ie_inkling_r3_g17.inc`, `ie_inkling_r6_iq3_situ_pf.inc`, `ie_inkling_r7_dense_pf.inc`, `ie_inkling_r7_iq4nl_pf.inc`, `ie_inkling_r7_pf_worklist_iq3.inc`, `ie_inkling_r18_h20_q4.inc`:
  - Wrap `nk` in `__builtin_amdgcn_readfirstlane(nk)` fixing `11` `AMD clang 23.0.0git` `illegal VGPR to SGPR copy` build errors.
  - Dispatch `H15` fusion in global tree attention (`K_INK_REL_ATTN_VER_GLOB_WMMA_TREE_R12`) and tree-zero-unfuse `H18`/`H20`/SWA kernels.
- `engine/kernels/ie_inkling_r13_repack_iq4_q8.inc`:
  - Stage `exp_mid_q8` in LDS (`6,800 B`, `VGPR=76, spill=0/0`, 4 WGs/CU) in `ie_inkling_gexp_iq4nl_wave_ver_r13`, cutting global activation reads 8x across 48 MoE down-projections.
- `engine/src/hip.c`:
  - Add `IE_DXGI_ADAPTER` selection for multi-GPU hosts.
  - Fix `H36a` wave-repack (`K_INK_REPACK_IQ4NL_WAVE_R13`) to iterate over **both** `ed` (`ffn_down_exps`) and `egu` (`ffn_gate_up_exps`).
  - Extend `H37` `Q8_0` inline-scale wave repack across all 24 layers (`IE_INKLING_Q8_REPACK_ALL=1`).
  - Wire R18 fused `IQ4_NL+SITU` dispatch, Wave 14 zero-unfusion tree dispatch, and `K_INK_Q4K_HEAD_TOPK_256WG_R12` (`IE_INK_HEAD_256WG=1`) for `temp > 0` (`K <= 32`).
- `engine/src/model.c`:
  - Add `loop.start`/`loop.end`/`loop.count` GGUF metadata fallbacks and per-layer `blk.{6..17}.loop_msg_query.weight` wiring.
  - Quantize `loop_*` controllers `F32 -> Q8_0` at load time.
  - Pin DSpark Markov weights strictly on VRAM (`d->mk_w1.host = 0`) when `IE_EMBED_HOST=0`.
- `engine/src/gen.c`: Add `IE_DS_FS_DVC`, `IE_DS_FS_D0MIN`, and `IE_SAM_HI_TEMP_ML` runtime calibration knobs.
- `engine/src/serve.c`: Raise `ie_sock_timeout` from `30s -> 300s` for queued 8-agent swarm bursts.

---

## 5. Production Runtime Matrix

| Profile | `IE_INK_GLOB_KV` | `IE_KV_GROW` | `IE_KV_VMM` | VRAM Used (256K) | `dsh` Median / Code / Prose | Best Use |
| --- | --- | --- | --- | ---: | --- | --- |
| **`wave14b_q4rot_compact_256k`** *(Default)* | `q4rot` | `1` | `0` | **`22.53 GiB`** (`9.33 GiB` free) | **`147.88 / 162.04 / 135.63 tok/s`** (`166.43` peak) | Daily driver, 256K swarm, max headroom |
| **`wave14b_f16_lossless_256k`** | *(unset / `f16`)* | `0` | `0` | **`28.17 GiB`** (`3.69 GiB` free) | **`140.91 / 149.94 / 129.65 tok/s`** (`172.16` peak, `224.6` tool) | Pure `f16` KV fidelity across all layers |

*(Both profiles preserve identical Full `IQ4_NL` model weights and identical `DSpark Q4_K` lossless rejection sampling; `q4rot` rotates + compresses only the 8 global KV passes while leaving all 20 SWA layers in FP16.)*

---

## 6. Head-to-Head vs `Chromadera/nib` & Cross-Pollination (`2026-11-28`)

Tested natively on Windows 11 ROCm 10 on the exact same R9700 card (`benchmarks/results/nib-vs-wave14b-r9700.json`, `cross-pollination-r9700.json`):
- **Solo Decode (`temp=0.6`):** `Wave 14B` wins at `140.9–147.9 tok/s` median vs `Nib` stock `96.3 tok/s`.
- **Applying Our MALL Cache Discovery to `Nib`:** Switching `__builtin_nontemporal_load` (`TH_LOAD_NT`) to cached `TH_LOAD_RT` across Nib's 5 looped/MoE weight kernels immediately raised Nib from **`96.3 -> 107.5 tok/s`** (`+11.6%`, `112.4 -> 139.8` code, `169.3` peak) at `temp=0.6`, and `105.3 -> 114.7 tok/s` (`+8.9%`, `176.9` peak) at `temp=0.0`.
- **Applying `Nib`'s Batched & Quantized Ideas Here:** Adding `IE_KV_VMM=0` immediately unblocked `q4rot` global KV in `Wave 14B` (`28.17 -> 22.53 GiB`), while batched multi-slot HIP graphs (`Nib`: `186.2 tok/s` across 8 slots vs serialized `138.2 tok/s`) and FP8 WMMA prefill (`6,068 tok/s`) remain high-value future work.
