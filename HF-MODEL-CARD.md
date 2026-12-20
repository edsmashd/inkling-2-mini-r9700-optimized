---
license: apache-2.0
base_model:
  - thinkingmachines/Inkling-2-Mini
tags:
  - inkling2_loop
  - gguf
  - iq4_nl
  - dspark
  - rdna4
  - rocm
  - amd
  - r9700
  - gfx1201
  - speculative-decoding
library_name: gguf
---

# Inkling 2 Mini: Full `IQ4_NL` + DSpark `Q4_K` (AMD R9700 Optimized)

Quantized Apache 2.0 GGUF artifacts built for **AMD Radeon AI PRO R9700 (RDNA4 `gfx1201`, 32 GiB)** using our custom RDNA4 kernels, Windows ROCm 10 / Linux ROCm build recipe, and supervisory multi-agent router:

**Full Recipe, Kernels & One-Click Scripts (MITNC-1.0):** [`https://github.com/edsmashd/inkling-2-mini-r9700-optimized`](https://github.com/edsmashd/inkling-2-mini-r9700-optimized)

---

## Included Artifacts

| File | Size | Precision & Tensor Recipe | Purpose |
| --- | ---: | --- | --- |
| `Inkling-2-Mini-Aligned-IQ4_NL-fast.gguf` | `14.30 GiB` | `4.71 bpw`, MoE=`IQ4_NL` (`imatrix`, `KLD 0.0135` vs `Q8_0`), Attn/Loop/Emb=`Q8_0`, Head=`Q4_K` | Main Aligned model |
| `Inkling-2-Mini-Uncensored-IQ4_NL-fast.gguf` | `14.23 GiB` | `4.68 bpw`, MoE=`IQ4_NL`, Attn/Loop/Emb=`Q8_0`, Head=`Q4_K` | Uncensored variant |
| `Inkling-2-Mini-DSpark-Q4_K.gguf` | `195.18 MiB` | `arch="dspark"`, `29` `Q4_K` tensors + `Q8_0` `markov.w1` | Lossless Leviathan speculative drafter |
| `inkling2-imatrix.gguf` | `86.55 MiB` | `24` chunks x `512` tokens calibration imatrix | Reproducible quantization calibration |

---

## Verified End-to-End Speed on AMD R9700 (`gfx1201`)

Measured through a local desktop client's SSE clock (`temp=0.6`, 6-prompt code + prose panel + code-edit + 8-agent swarm):

- **Compact 256K (`q4rot` global KV + `F16` SWA, `22.53 GiB` VRAM):** **`147.88 tok/s` median** (`162.04 tok/s` code, `135.63 tok/s` prose, `166.43 tok/s` peak)
- **Lossless 256K (`F16` KV everywhere, `28.17 GiB` VRAM):** **`140.91 tok/s` median** Uncensored / **`133.72 tok/s`** Aligned (`172.16 tok/s` peak, `199.9 tok/s` code edits, `224.6 tok/s` tool calls, `15.92–16.54 ms/step` = `94–97%` of `571.76 GB/s` bandwidth ceiling)
- **Long Context:** Passed `192,047`-token needle retrieval (`3,306 tok/s` prefill, `72.3 tok/s` decode)
- **Multi-Agent Stability:** `8/8` concurrent swarm agents, `0` OOMs

---

## Quick Download

```powershell
# Or clone the GitHub repo and run .\scripts\download-models.ps1 for auto SHA-256 verification
hf download Smashdowne/Inkling-2-Mini-R9700-IQ4_NL --local-dir ./models
```

---

## License & Attribution

These quantized GGUF weights and DSpark export are derivative works of **Thinking Machines' `Inkling-2-Mini`** and `mtp.safetensors`, provided under the **Apache License 2.0**. Please check `SHA256SUMS.txt` in the linked GitHub repo to verify file integrity after download.
