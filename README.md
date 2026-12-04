<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png">
    <img src="assets/basalt-lockup-light.png" alt="Basalt" width="480">
  </picture>
</p>

<h1 align="center">Basalt for NVIDIA RTX 40-Series</h1>

<p align="center">
  Run powerful local AI models on NVIDIA RTX 40-series GPUs.
</p>

<p align="center">
  <a href="https://github.com/FahadAlAlawi/basalt-RTX40/releases">Download the latest release</a>
</p>

## Bring local AI to your RTX 40-Series GPU

Basalt is a local AI inference engine for running large language models on your own computer. This version extends support to NVIDIA RTX 40-series GPUs, making it possible to run models locally without relying on a cloud service.

Whether you want to chat with AI, work with long prompts, or connect your own applications, Basalt provides a local server with **OpenAI-compatible and Anthropic-compatible APIs**.

Your models run on your own hardware, and your conversations can stay on your machine.

<p align="center">
  <img src="docs/img/frontend-rtx40.png" alt="Basalt running locally on an NVIDIA RTX 4080" width="720">
</p>

## Why use this version?

- **RTX 40-Series support** - Run Basalt on NVIDIA RTX 40-series graphics cards.
- **Run large models locally** - Use system memory alongside GPU memory to run models larger than your graphics card's VRAM.
- **Fast local inference** - Get high-speed generation on supported models, depending on your GPU and system configuration.
- **Familiar API support** - Connect applications that support OpenAI or Anthropic API formats.
- **Windows and Linux** - Available for supported 64-bit Windows and Linux systems.
- **Ready-to-use releases** - Download a prebuilt version without compiling the project yourself.

## Performance

The following results were measured on an **NVIDIA RTX 4080 with 16 GB VRAM and 64 GB system RAM**.

| Model | Model size | Generation speed | Prompt processing |
|:--|--:|--:|--:|
| Gemma 4 26B A4B | 17.16 GiB | 199 tokens/s | 2,190 tokens/s |
| Inkling 2 Mini | 18.26 GiB | 133 tokens/s | 4,600 tokens/s |
| Qwen3.8-Flash-Next | 81.6 GiB | 91 tokens/s | 3,530 tokens/s |
| Swift Qwen3.8-Flash-Next | 81.7 GiB | 90 tokens/s | 3,470 tokens/s |

Generation speed is the mean of three 512-token completions at short context. Prompt processing is the mean of 8K, 16K and 32K prompt reads, two of each, with the prompt cache off so every read is a real prefill. Prompt processing rises with prompt length: at a 32K read the same systems reach 4,773 tokens/s (Inkling 2 Mini), 4,329 (Qwen3.8-Flash-Next) and 4,271 (Swift Qwen3.8-Flash-Next).

A smaller context also helps the two 81.6 GiB models, because the VRAM the KV cache gives back holds more experts: with `max-context` at 32,768 they reach 97 and 92 tokens/s generation and about 4,950 tokens/s on a 32K read.

The table above was measured on v0.3.1 (512-token completions). On v0.3.2 the same box measures, for warm short-reply decode with the engine's own timings: Gemma 4 26B A4B 332 tokens/s, Inkling 2 Mini 98-119, Qwen3.8-Flash-Next 62-77, Swift Qwen3.8-Flash-Next 80-88, **Qwen4-35B-A3B 220-226**, DeepSeek V4.1 Flash 10-16. Qwen4-35B-A3B is new here (156 tokens/s on the previous build); Flash-Next solo decode runs lower than v0.3.1 because upstream's shared batching engine replaced the old solo path (see the release notes' known limitation).

These results are from one specific system and configuration. Actual performance will vary depending on your GPU, available system memory, model, and settings.

## Supported GPUs

This fork targets NVIDIA Ada-generation GPUs (compute capability 8.9) exclusively, including:

- GeForce RTX 4050
- GeForce RTX 4060
- GeForce RTX 4070
- GeForce RTX 4080
- GeForce RTX 4090
- NVIDIA L4
- NVIDIA L40 and L40S
- NVIDIA RTX 6000 Ada Generation

Blackwell systems (12.0/12.1) are served by upstream, which covers them better; this tree no longer builds for
them. Every card here is an Ada one: the build refuses anything else at start, and the prebuilt releases on the
Releases page are built for the RTX 40-series (compute capability 8.9).

## Tested models

The following models have been successfully tested with this version:

| Model | Status |
|:--|:--|
| Gemma 4 26B A4B | Tested |
| Inkling 2 Mini | Tested |
| Qwen3.8-Flash-Next | Tested |
| Swift Qwen3.8-Flash-Next | Tested |
| DeepSeek V4.1 Flash | Tested |
| Qwen4-35B-A3B | Tested |

The engine also builds the other model families the upstream tree carries (Qwen3.5 / Qwen3.5-MoE, Hy4-Flash, GLM-5-Next, ERNIE 5.5); model availability depends on having a converted pack - see the [conversion tools](tools/convert/) and the [Models documentation](docs/models/index.md) for more information.

## Download and get started

The easiest way to get started is to download the latest prebuilt release.

1. Visit the [Releases page](https://github.com/FahadAlAlawi/basalt-RTX40/releases).
2. Download the archive for your operating system.
3. Extract the downloaded files.
4. Follow the [Getting Started guide](docs/running.md).
5. Download a supported model and start using Basalt.

**You do not need to compile the project yourself** when using a prebuilt release.

## System requirements

- A supported NVIDIA GPU listed above.
- Windows 10 (version 1903 or later) or a compatible 64-bit Linux distribution.
- Sufficient system RAM for the model you want to run.
- Python 3.12 or newer for the local server.
- NVIDIA drivers and other runtime requirements described in the [platform documentation](docs/platforms.md).

Larger models generally require more system memory. Your available hardware will affect which models you can run and their performance.

## Documentation

- [Running Basalt](docs/running.md)
- [Configuration](docs/configuration/index.md)
- [Supported platforms](docs/platforms.md)
- [Available models](docs/models/index.md)
- [Example configurations](docs/configuration/examples.md)
- [Building from source](docs/building.md)

## Credits and acknowledgements

This project is based on [Basalt](https://github.com/jesdga95/basalt), with additional work to bring support to NVIDIA RTX 40-series GPUs.

Special thanks to the original Basalt contributors and the projects whose work helps make this version possible:

- [Basalt](https://github.com/jesdga95/basalt)
- [Strata](https://github.com/Niko1221/Strata)
- [Infernix](https://github.com/Wallawalla47/Infernix)
- [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
- [NInfer](https://github.com/Neroued/ninfer)

Model names and trademarks belong to their respective owners. Model files are provided under their respective licenses. Please review each model's license before use.

See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) for third-party license information.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.