# `.basalt` model file

One file holds everything the engine, the server and the vision sidecar load: weights, tokenizer and chat template, MTP or DSpark
drafter, 8-bit hyper-connection copies, vision projector, and the GGUF metadata with default sampling. Flags and the expert profile are
not in it.

- **Layout:** a 64 KiB header (magic `BASALTMF`, version 2, up to 511 named sections with offset, size and SHA-256), then sections aligned
  to 2 MiB. Authoritative: [model_format.hpp](../include/basalt/core/model_format.hpp).
- **Versions:** the engine reads version 2 only. Version 1 files convert with
  [tools/migrations/basalt_v1_to_v2.py](../tools/migrations/README.md), without a download. What changed:
  [file format changes](basalt-file-changelog.md).

## Build a pack from a GGUF

```sh
python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \
    [--mtp-source DIR [--mtp-dense FILE]] [--draft-vocab FILE] [--compat-bf16] [--name NAME]
```

`--help` describes every input. `--compat-bf16` converts GGUF projections stored as BF16 in another type. A pack built this way
without the official tuned drafter is slower than the official file.

`--ignore-meta PREFIX` (repeatable) skips GGUF metadata whose namespace this build does not know - a weight-editing tool's
provenance keys, for one - with a warning instead of refusing the file. The refusal stays the default because a rotated-basis
GGUF (MACaQ) marks itself with an unrecognized namespace, and converting one silently would serve wrong results.

A QSA layer's `attn_q`/`attn_k`/`attn_v`/`attn_output` are served only as quantized tensors. When one of them is stored as
BF16, F16 or F32 - the GSQ-RCO Qwen4-35B-A3B GGUFs keep `attn_k`/`attn_v` in BF16 - the converter rounds it once to Q8_0
and records the round and its error in `meta.conversions`, so the pack serves without a manual rewrite. Q8_0 is a native
form; the 20 matrices cost about 20 MiB.

Each pack's sections, inputs and converter command are on the page for its model.

## GPU-accelerated NVFP4 rounding (optional)

The checkpoint converters round routed experts to NVFP4 with `tools/convert/checkpoint_qwen35moe.py`, which calls
`fp4q_cuda.rows_bf16()` for every expert matrix when `tools/convert/fp4q_cuda.dll` exists. Build it once per machine from
[tools/convert/fp4q_cuda.cu](../tools/convert/fp4q_cuda.cu) with your card's architecture:

```sh
nvcc -O3 -fmad=false -arch=sm_89 --shared -o fp4q_cuda.dll fp4q_cuda.cu   # Ada (RTX 40-series)
nvcc -O3 -fmad=false -arch=sm_120 --shared -o fp4q_cuda.dll fp4q_cuda.cu  # Blackwell
```

`-fmad=false` is required: it keeps the GPU arithmetic in the numpy reference's order, so the codes and scales come out
bit-identical on the GPU and the CPU. Without the DLL - or when the GPU cannot answer - the converter falls back to its
CPU path per matrix, again bit-identical; the DLL only buys speed on the rounding step of checkpoint conversions. The
`fp4q_cuda.dll/.lib/.exp` artifacts are gitignored. On this fork's Ada builds the tested command line is the `sm_89` one
(verified 2026-12-06: GPU path active, identical to the CPU reference).

## DeepSeek pack

Sections, the DSpark drafter and how to attach it: [DeepSeek packs](model-file/deepseek.md#deepseek-pack).

## DeepSeek NVFP4 pack

Built from NVIDIA's checkpoint: [DeepSeek packs](model-file/deepseek.md#deepseek-nvfp4-pack).

## Flash-Next packs

NVFP4, QAD and FP4-Local: [Flash-Next packs](model-file/qwen38-flash-next.md).

EXL3 (converted from an ExLlamaV3 checkpoint): [Flash-Next EXL3 pack](model-file/qwen38-flash-next.md#flash-next-exl3-pack).

## Qwen3.8-27B pack

Sections, both checkpoints and the `NVFP4_PLANES` tensor type: [Qwen3.8-27B pack](model-file/qwen38-27b.md).

## Qwen3.6-35B-A3B pack

Built from the BF16 checkpoint with GPU-quantized NVFP4 routed experts: [Qwen3.6-35B-A3B pack](model-file/qwen36-35b-a3b.md).

## Hy4-flash NVFP4 pack

The NVFP4 pack: [Hy4-flash packs](model-file/hy4-flash.md#hy4-flash-nvfp4-pack). The test pack from a Q4_K_M GGUF is on the same page.

## Inkling 2 Mini pack

[Inkling 2 Mini pack](model-file/inkling2.md).

## Gemma 4 pack

[Gemma 4 pack](model-file/gemma4.md).

## ERNIE-5.5-Flash pack

[ERNIE-5.5-Flash pack](model-file/ernie55.md).
