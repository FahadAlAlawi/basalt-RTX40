<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

> [!NOTE]
> **This fork runs Basalt on NVIDIA Ada GPUs (compute capability 8.9)** — the RTX 40-series, plus the Ada datacenter
> cards (L4, L40S, RTX 6000 Ada) — where upstream requires Blackwell (sm_120/121). Same OpenAI and Anthropic server,
> same experts-in-system-RAM memory model, so a 16 GB card runs the mixture-of-experts models that do not fit in VRAM.
> Ada support is **additive**: every Blackwell kernel is untouched (guarded by `__CUDA_ARCH__` and a runtime capability
> check), and the Blackwell build stays bit-for-bit upstream. Verified on an **RTX 4080 (16 GB VRAM) with 64 GB of
> system RAM**: the CPU and GPU suites (119 / 172) pass and the quality gate is byte-identical to the pre-port engine.
> Build with `-DBASALT_CUDA_ARCHITECTURES=89`; the port design is in [ADA_PORT_NOTES.md](ADA_PORT_NOTES.md), the engine
> at [jesdga95/basalt](https://github.com/jesdga95/basalt).

Basalt is a local inference engine for large language models. This fork makes it run on Ada, on Linux and Windows x64:
what fits lives in VRAM, the experts of a mixture-of-experts model live in system RAM and are computed by the CPU pool,
and the server speaks the OpenAI and Anthropic APIs.

<p align="center"><img src="docs/img/frontend-rtx40.png" alt="The Basalt web UI streaming a reply on an RTX 4080 16 GB" width="720"></p>
<p align="center"><em>The web UI streaming a reply on an RTX 4080 (16 GB VRAM): Qwen3.8-Flash-Next UD-IQ3_XXS (81.6 GB), 74.5% of its experts in system RAM.</em></p>

## Tested on Ada

Four packs, measured on an **RTX 4080 (16 GB VRAM) with 64 GB of system RAM**, one slot, greedy decoding, each pack's
shipped configuration. These are 4080 numbers: a 4090, L40S or RTX 6000 Ada is faster in both columns, a 4050-4060
slower — decode scales with the card more than prefill does.

| Pack | Size | Decode | Prefill | Source |
|---|---|---|---|---|
| `Gemma-4-26B-A4B-it-NVFP4-F8` | 17.16 GiB | 160 tok/s | 2,200 tok/s | [Google](https://huggingface.co/google/gemma-4-26B-A4B-it), ready-converted [pack](https://huggingface.co/jesdga/Gemma-4-Basalt) |
| `Inkling-2-Mini-Original` | 18.26 GiB | 116 tok/s | 3,570 tok/s | [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini), converted here |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS` | 81.6 GiB | 89 tok/s | 2,020 tok/s | [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) weights, [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) quant, converted here |
| `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` | 81.7 GiB | 91 tok/s | 1,940 tok/s | [ukisai](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)'s Swift build of Qwen3.8-Flash-Next, converted here |

Decode is the mean of a 300-token generation at short context and two summaries over 2K and 8K prompts; prefill is the
mean of a 2K and an 8K prompt read. Decode lands in the band upstream measures on Blackwell cards; prefill is lower,
because below compute capability 12.0 the prompt experts run the grouped native kernels instead of the FP4 tensor cores.
The two 81.6 GB packs do not fit in 16 GB of VRAM at all: what does not fit lives in that system RAM and is computed by
the CPU pool, which is why the 64 GB matters for them.

## What runs, and how far it is verified

| Model | Status on Ada |
|---|---|
| Gemma 4 (26B A4B, 31B, 12B) | runs end to end — chat, tools, thinking, images, its assistant drafter |
| Inkling 2 Mini | runs end to end |
| Qwen3.8-Flash-Next | runs end to end; its other quantization formats pass the kernel parity suite |
| DeepSeek-V4.1-Flash, Qwen3.8-27B, Hy4-flash | kernel parity passes; an end-to-end run needs the pack |
| ERNIE-5.5-Flash | kernels pass parity, no pack loaded here — experimental on this line |

- **Context**: the models' own limits are honoured (262,144 for Gemma 4, 1,048,576 for Flash-Next), and prompt reads
  scale at about 2,200 down to 1,430 tok/s from 8K to 214K tokens. **Above roughly 24K tokens treat context as
  capacity, not quality**: on the official Gemma 4 pack and on other packs of the same geometry the model starts
  ignoring trailing instructions or ending turns empty. Upstream's quality suite runs at 5,120 tokens, so this is not
  covered there either; what was ruled out is in [ADA_PORT_NOTES.md](ADA_PORT_NOTES.md).
- **Video** is implemented in the engine (Qwen3.8-Flash-Next) but has not been exercised on this fork.

## Requirements

- An Ada GPU (compute capability 8.9): RTX 40-series, or L4 / L40S / RTX 6000 Ada. A Blackwell card builds from the
  same tree without the arch flag; a mixed rig is `-DBASALT_CUDA_ARCHITECTURES=120;89`.
- Linux x86-64 with AVX2, or Windows 10 1903+ x64.
- CUDA 13, CMake 3.24+, Python 3.10+; GCC 13+ on Linux, Visual Studio 2022 on Windows.
- Enough system RAM for the experts that do not fit in VRAM: the 81.6 GB packs above ran in 64 GB, and a 16 GB card
  needs roughly that much to hold them comfortably.

## Quick start

```sh
git clone https://github.com/FahadAlAlawi/basalt-RTX40 && cd basalt-RTX40
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all
cmake --build build -j
pip install -r requirements.txt
hf download jesdga/Gemma-4-Basalt Gemma-4-26B-A4B-it-NVFP4-F8.basalt --local-dir models
```

`-DBASALT_MODELS` is required: `all`, or the ids to build, such as `-DBASALT_MODELS=gemma4,qwen4exp`
([building](docs/building.md#building-only-some-models)). On Windows add `-G Ninja` to the first line and run it from
an x64 Visual Studio 2022 prompt ([platforms](docs/platforms.md#building-on-windows)).

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Gemma-4-26B-A4B-it-NVFP4-F8.basalt", "gpu": "0", "kv": "fp8" }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

The server listens on 127.0.0.1. Every setting: [configuration](docs/configuration/index.md); more examples:
[example configurations](docs/configuration/examples.md). With a second card set `"gpu": "0,1"` and
`"gpu-mode": "peer"` — Ada, Blackwell or mixed; `gpu-mode` stays unset with one card.

## Releases

Prebuilt Linux x64 and Windows x64 archives, built for the 40-series, are on the
[releases](https://github.com/FahadAlAlawi/basalt-RTX40/releases) page, tagged
`Basalt-RTX40-v<major>.<minor>.<patch>` — this line's own numbering: a minor per upstream wave, a patch per fork fix.
Archives follow the same name, and `version-rtx40.txt` in each is the string the binaries report.

## Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [platforms](docs/platforms.md).
- **Build:** [building](docs/building.md), [Ada port notes](ADA_PORT_NOTES.md).
- **Models:** [models](docs/models/index.md), [Gemma 4](docs/models/gemma4.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md), [the `.basalt` file](docs/model-file.md).
- **Quality:** [precision](docs/precision/index.md), [the quality suite](docs/precision/quality-suite.md).

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), the project Basalt forks;
  [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), whose kernels are adapted;
  [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT); ideas from
  [NInfer](https://github.com/Neroued/ninfer). Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Google](https://huggingface.co/google) (Gemma 4), Thinking Machines Lab (Inkling 2 Mini),
  [Qwen](https://huggingface.co/Qwen) and [Unsloth](https://huggingface.co/unsloth) (Qwen3.8-Flash-Next and its GGUF),
  and ukisai (the Swift build, under its own `swift-open-license-1.0`), each under the licence on its card.
- **Engine:** [jesdga95/basalt](https://github.com/jesdga95/basalt) and its
  [contributors](https://github.com/jesdga95/basalt/graphs/contributors).

## License

MIT, see [LICENSE](LICENSE).
