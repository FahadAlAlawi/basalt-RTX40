<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

> [!NOTE]
> **This fork runs Basalt on NVIDIA Ada GPUs (compute capability 8.9)** - the RTX 40-series, plus the Ada datacenter
> cards (L4, L40S, RTX 6000 Ada) - where upstream requires Blackwell (sm_120/121). Same OpenAI and Anthropic server,
> same memory model: a 16 GB card runs the mixture-of-experts models that do not fit in VRAM, because the experts the
> card cannot hold live in system RAM, and the ones that fit in neither are read in place from the pack file on disk.
>
> Ada support is **additive**: every Blackwell kernel is untouched (guarded by `__CUDA_ARCH__` and a runtime capability
> check), so the Blackwell build stays bit-for-bit upstream. Verified on an **RTX 4080 (16 GB VRAM) with 64 GB of system
> RAM**: the CPU and GPU suites (119 / 172) pass and the quality gate is byte-identical to the pre-port engine. Build with
> `-DBASALT_CUDA_ARCHITECTURES=89`; the port design is in [ADA_PORT_NOTES.md](ADA_PORT_NOTES.md), the engine at
> [jesdga95/basalt](https://github.com/jesdga95/basalt).

Basalt is a local inference engine for large language models. This fork makes it run on Ada, on Linux and Windows x64.
The server speaks the OpenAI and Anthropic APIs, so an existing OpenAI or Anthropic client works unchanged.

<p align="center"><img src="docs/img/frontend-rtx40.png" alt="The Basalt web UI streaming a reply on an RTX 4080 16 GB" width="720"></p>
<p align="center"><em>The web UI streaming a reply on an RTX 4080 (16 GB VRAM): Qwen3.8-Flash-Next UD-IQ3_XXS (81.6 GB), 74.5% of its experts in system RAM.</em></p>

## How a 16 GB card runs a model that does not fit

The experts of a mixture-of-experts model are addressed one lookup at a time, so the engine can keep them in four
places, fastest first, and uses all four at once:

- **VRAM on the main card**: as many experts as the VRAM left after the KV cache and the prompt workspaces holds. This
  is the fast tier and the one decode speed follows.
- **A second card**, as an expert peer (`--gpu 0,1 --gpu-mode peer`): the two cards may be Ada, Blackwell or mixed in
  one build. Opt-in, not automatic.
- **System RAM**, computed by the CPU pool: where the experts the card cannot hold go by default, and what makes an
  81.6 GB pack run beside a 16 GB card.
- **The pack file on disk**, read in place through the OS file cache, when RAM runs out as well. It works, and it is the
  slow tier: the engine reports it as `N experts on SSD (X GiB) · free X GiB RAM` and turns the console's Experts
  heading amber.

Decode reads each token's experts once and prefill streams them once per prompt chunk, so a small card loses more
prefill than decode - which is the shape of the table below.

## Tested on Ada

Four packs, measured on an **RTX 4080 (16 GB VRAM) with 64 GB of system RAM**, one slot, greedy decoding, each pack's
shipped configuration. These are 4080 numbers: a 4090, L40S or RTX 6000 Ada is faster in both columns and a 4050-4060
slower, and decode follows the card more closely than prefill does. No run in this table put an expert on the SSD.

| Pack | Size | Decode | Prefill | Source |
|---|---|---|---|---|
| `Gemma-4-26B-A4B-it-NVFP4-F8` | 17.16 GiB | 160 tok/s | 2,200 tok/s | [Google](https://huggingface.co/google/gemma-4-26B-A4B-it), ready-converted [pack](https://huggingface.co/jesdga/Gemma-4-Basalt) |
| `Inkling-2-Mini-Original` | 18.26 GiB | 116 tok/s | 3,570 tok/s | [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini), converted here |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS` | 81.6 GiB | 89 tok/s | 2,020 tok/s | [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) weights, [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) quant, converted here |
| `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` | 81.7 GiB | 91 tok/s | 1,940 tok/s | [ukisai](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)'s Swift build of Qwen3.8-Flash-Next, converted here |

Decode is the mean of a 300-token generation at short context and two summaries over 2K and 8K prompts; prefill is the
mean of a 2K and an 8K prompt read. Decode is in the band upstream measures on its small Blackwell cards (a 5060 Ti runs
the 26B A4B at 144 to 218 tok/s) and trails a 5090 by a wide margin; prefill is about a third of Blackwell's, because
below compute capability 12.0 the prompt experts run the grouped native kernels instead of the FP4 tensor cores.

## What runs, and how far it is verified

| Model | Status on Ada |
|---|---|
| Gemma 4 26B A4B (`gemma4`) | runs end to end: chat, tools, thinking, images, its assistant drafter |
| Gemma 4 31B and 12B (`gemma4`) | same adapter and build, not run here: the 31B does not fit 16 GB, the 12B is untested |
| Inkling 2 Mini (`inkling2`) | runs end to end |
| Qwen3.8-Flash-Next (`qwen4exp`) | runs end to end; its other quantization formats pass the kernel parity suite |
| DeepSeek-V4.1-Flash (`deepseek41`), Qwen3.8-27B (`qwen35`), Hy4-flash (`hy4flash`) | kernel parity passes; an end-to-end run needs the pack |
| ERNIE-5.5-Flash (`ernie55`) | kernels pass parity, no pack loaded here - experimental on this line |

- **Context**: each model keeps its own limit. Gemma 4 is 262,144. Qwen3.8-Flash-Next is 262,144, and `--rope-scaling
  yarn` extends it. Inkling 2 Mini reaches 1,048,576. On Gemma 4 the prompt read falls from about 2,200 tok/s at 8K to
  1,430 tok/s at 214K tokens.
- **Long context is capacity, not quality, above roughly 24K tokens**: on the official Gemma 4 pack and on other packs
  of the same geometry the model starts ignoring trailing instructions, or ends a turn empty. Upstream's quality suite
  runs at 5,120 tokens, so this is not covered there either; what was ruled out is in
  [ADA_PORT_NOTES.md](ADA_PORT_NOTES.md).
- **Video** is implemented in the engine (Qwen3.8-Flash-Next) but has not been exercised on this fork.
- **Two Ada cards** are ported but were not exercised on two physical Ada cards here.

## Requirements

- An Ada GPU (compute capability 8.9): RTX 40-series, or L4 / L40S / RTX 6000 Ada. A Blackwell card builds from the same
  tree without the arch flag, and a mixed rig is `-DBASALT_CUDA_ARCHITECTURES=120;89`.
- Linux x86-64 with AVX2, or Windows 10 1903+ x64. This line is developed and verified on Windows x64.
- CUDA 13, CMake 3.24+, Python 3.10+; GCC 13+ on Linux, Visual Studio 2022 on Windows.
- System RAM for the experts that do not fit in VRAM. No RAM figure is a hard requirement: when RAM runs short too, the
  remaining experts stay in the pack file on disk and are read through the OS file cache, at a large cost in speed. The
  two 81.6 GB packs above ran in 64 GB with every expert in VRAM or RAM and none on the SSD; less RAM still loads them,
  with part of the experts read from the file per token.

## Quick start

```sh
git clone https://github.com/FahadAlAlawi/basalt-RTX40 && cd basalt-RTX40
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all
cmake --build build -j
pip install -r requirements.txt
hf download jesdga/Gemma-4-Basalt Gemma-4-26B-A4B-it-NVFP4-F8.basalt --local-dir models
```

`-DBASALT_MODELS` is required: `all`, or a semicolon list of architecture ids, for example
`-DBASALT_MODELS="gemma4;qwen4exp"` ([building](docs/building.md#building-only-some-models)). On Windows, add `-G Ninja`
to the first line and run it from an x64 Visual Studio 2022 prompt ([platforms](docs/platforms.md#building-on-windows)).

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
[example configurations](docs/configuration/examples.md).

## Tuning a small card

- **`kv`**: `fp8` or `int8` roughly halves the KV cache, and the VRAM it frees goes to experts. Flash-Next also takes
  `q4_0` and `k8v4`.
- **`max-context`**: the KV cache grows with it, so a smaller context keeps more experts on the card. 8,192 is the
  default.
- **`parallel`**: up to 64 slots share one KV pool; more slots mean a larger cache for the same context.
- **`ram-reserve-mib`**: RAM left to the rest of the system (2,048 by default). The expert tiers take what is above it.
- **`vram-reserve-mib`**: VRAM kept for graphs, scratch and the head, 700 MiB by default.

## Releases

Prebuilt Linux x64, Linux Arm64 and Windows x64 archives, built for the 40-series, are on the
[releases](https://github.com/FahadAlAlawi/basalt-RTX40/releases) page, tagged
`Basalt-RTX40-v<major>.<minor>.<patch>`. That is this line's own numbering: a minor per upstream wave, a patch per fork
fix. Archives follow the same name, and `version-rtx40.txt` in each is the string the binaries report.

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
