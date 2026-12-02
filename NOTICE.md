# Third-Party Notices & Legal Separation

## 1. Original Code & Recipe Assets (MIT License)

Unless noted otherwise below, every file in this repository (`kernels/`, `patches/`, `router/`, `scripts/`, `benchmarks/`, `calibration/`, `configs/`, `README.md`, `SPEC.md`) is authored by **Edward Ashdown** (2026) and released under the **MIT License** (`LICENSE`).

## 2. GGUF Model Weights (Apache License 2.0)

The released quantized GGUF artifacts hosted in GitHub Releases and on Hugging Face (`Smashdowne/Inkling-2-Mini-R9700-IQ4_NL`):

- `Inkling-2-Mini-Aligned-IQ4_NL-fast.gguf`
- `Inkling-2-Mini-Uncensored-IQ4_NL-fast.gguf`
- `Inkling-2-Mini-DSpark-Q4_K.gguf`
- `inkling2-imatrix.gguf`

are derivative quantizations / exports of **Thinking Machines' Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`) and its DSpark Multi-Token Prediction (MTP) weights (`mtp.safetensors`), redistributed under the **Apache License, Version 2.0** (`LICENSE-APACHE-2.0`).

**Modifications per Apache 2.0 Section 4(b):**
- Aligned and Uncensored 26B `inkling2_loop` models were requantized with a synthetic calibration imatrix (`calibration/imatrix-calib.txt`, `inkling2-imatrix.gguf`) using `llama-quantize` so all 48 MoE layers' `ffn_gate_up_exps` and `ffn_down_exps` use Full `IQ4_NL` (`4.68–4.71 bpw`), attention/loop/embedding tensors remain `Q8_0`, and `output.weight` uses `Q4_K`.
- `Inkling-2-Mini-DSpark-Q4_K.gguf` was converted from Thinking Machines' `mtp.safetensors` (`arch="dspark"`, 29 `Q4_K` tensors + `Q8_0` `markov.w1`).

## 3. Upstream Engine Attribution (Not Redistributed)

The bare-metal C11 + AMDGPU `gfx1201` inference engine modified by `patches/rdna4-amd-infer-wave14b.patch` builds on:

- **[`SaloQT/rdna4-amd-infer`](https://github.com/SaloQT/rdna4-amd-infer)** (commit `0a45dc7`) by **SaloQT**
- **[`hanw/amd.c`](https://github.com/hanw/amd.c)** by **Han Wang** (`hanw`)

Because upstream `hanw/amd.c` and `SaloQT/rdna4-amd-infer` do **not** declare an open-source license file at this time, **this repository intentionally does not copy, mirror, or redistribute upstream `amd.c` / `rdna4-amd-infer` source files or compiled binaries (`.exe`, `.hsaco`)** containing upstream object code. Instead, `patches/rdna4-amd-infer-wave14b.patch` distributes only our clean unified diff and MIT-licensed kernel additions; users run `scripts/build-windows-rocm10.ps1` or `scripts/build-linux-rocm.sh` to clone upstream directly from GitHub, apply our MIT patch, and compile locally on their own machine.

## 4. Methodology & Quantization Credits

- **`sybil-solutions/inference-optimisation-skill`** (`@0xSero` / Sybil Solutions): Roofline-first, single-variable interleaved A/B hill-climbing discipline.
- **`ggml-org/llama.cpp`**: `llama-imatrix`, `llama-quantize`, `IQ4_NL` non-linear 4-bit quantization (`iq3s_grid.h` carries ggml's MIT header).
