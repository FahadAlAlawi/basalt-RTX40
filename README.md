
# Basalt-RTX40

### Bring powerful local AI inference to NVIDIA RTX 40-Series GPUs.

**Basalt-RTX40** is a dedicated NVIDIA Ada Lovelace (`sm_89`) adaptation of [Basalt](https://github.com/jesdga95/basalt), bringing high-performance local LLM inference to GeForce RTX 40-Series desktop and laptop GPUs.
Run advanced AI models directly on your own hardware, with optimized GPU execution, speculative decoding, efficient memory management, and support for OpenAI-compatible and Anthropic-compatible APIs.

<p align="center">
  <img src="docs/img/frontend-rtx40.png" alt="Basalt-RTX40 local AI interface" width="850">
</p>

## Why Basalt-RTX40?

The original Basalt project targets NVIDIA Blackwell GPUs. This fork brings its inference engine and optimizations to the RTX 40-Series, making Basalt available to users running NVIDIA Ada Lovelace hardware.

- **Dedicated RTX 40-Series support** — Built for Ada Lovelace GPUs (`sm_89`).
- **High-performance inference** — Optimized CUDA kernels and speculative decoding for fast generation.
- **Large model support** — Combine GPU VRAM and system RAM to run models that exceed available graphics memory.
- **Efficient MoE execution** — Optimized expert handling and memory management for Mixture-of-Experts models.
- **Long-context inference** — Designed to handle large prompts and extended conversations.
- **Modern API compatibility** — OpenAI-compatible and Anthropic-compatible interfaces for connecting your applications.
- **Local and private** — Run inference on your own machine without sending prompts to external AI services.

## Performance

Measured on an **NVIDIA GeForce RTX 4080 (16 GB VRAM)** with **64 GB system RAM**.

| Model | Prefill (PP) | Generation (TG) |
|:--|--:|--:|
| Gemma 4 26B A4B | 1,988 tokens/s | 292 tokens/s |
| Inkling 2 Mini | 4,586 tokens/s | 247 tokens/s |
| Qwen3.8-Flash-Next UD-IQ3_XXS | 3,869 tokens/s | 95 tokens/s |
| Swift Qwen3.8-Flash-Next IQ3_S | 4,460 tokens/s | 93 tokens/s |
| DeepSeek V4.1 Flash IQ2_XXS | 729 tokens/s | 20 tokens/s |
| Qwen4-35B-A3B | 8,333 tokens/s | 249 tokens/s |

**Benchmark notes:**
- Prefill results are from real 8K, 16K, and 32K prompt workloads.
- Generation results cover conversational, structured, and prose workloads.
- The highest Prefill and Generation results are reported independently; they do not represent simultaneous throughput.
- Results depend on model quantization, context length, memory configuration, and workload.

### Qwen4-35B-A3B on RTX 4080

A 45.4 GB NVFP4 model pack can run end-to-end on an RTX 4080 by combining GPU and system memory.

With DFlash 2 speculative decoding enabled, a dedicated 32K benchmark achieved:

- **223–230 tokens/s** generation.
- Approximately **500 tokens/s** prompt processing.

These results demonstrate the potential of running models larger than the GPU's physical VRAM through optimized memory management.

## Supported GPUs

Basalt-RTX40 supports NVIDIA Ada Lovelace (`sm_89`) GPUs.

### Desktop

- GeForce RTX 4090
- GeForce RTX 4080 SUPER
- GeForce RTX 4080
- GeForce RTX 4070 Ti SUPER
- GeForce RTX 4070 Ti
- GeForce RTX 4070 SUPER
- GeForce RTX 4070
- GeForce RTX 4060 Ti
- GeForce RTX 4060

### Laptop

- GeForce RTX 4090 Laptop GPU
- GeForce RTX 4080 Laptop GPU
- GeForce RTX 4070 Laptop GPU
- GeForce RTX 4060 Laptop GPU

All listed GPUs are supported by this fork.

**Important:** This project targets RTX 40-Series GPUs. NVIDIA RTX 50-Series / Blackwell users should use the [original Basalt project](https://github.com/jesdga95/basalt).

## Supported models

Basalt supports multiple model architectures, including:

- Gemma
- Inkling
- Qwen
- DeepSeek
- GLM
- ERNIE
- Hy4

Compatibility depends on the model architecture, conversion format, and available model pack.

## Get started

Ready to run local AI on your RTX 40-Series GPU?

1. Open the [Releases](https://github.com/FahadAlAlawi/basalt-RTX40/releases) page.
2. Download the package for your operating system.
3. Extract the archive.
4. Follow the [Getting Started Guide](docs/running.md).
5. Configure your model and start local inference.

Prebuilt releases are available so you can get started without compiling the project yourself.

## Requirements

- Supported NVIDIA GeForce RTX 40-Series GPU.
- Compatible NVIDIA graphics driver.
- CUDA Toolkit 13 runtime requirements.
- Windows x64 or supported Linux environment.
- Python 3.12 or newer for the local server.
- Sufficient system RAM for your selected model.

**[Download NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)**

Actual model capacity and performance depend on available GPU memory, system RAM, quantization, and context length.

## Documentation

- [Running Basalt](docs/running.md)
- [Configuration](docs/configuration/index.md)
- [Supported Platforms](docs/platforms.md)
- [Models](docs/models/index.md)
- [Example Configurations](docs/configuration/examples.md)
- [Building from Source](docs/building.md)

## Based on Basalt

Basalt-RTX40 is an independent fork of [Basalt](https://github.com/jesdga95/basalt), adapted and maintained to bring its inference capabilities to NVIDIA RTX 40-Series GPUs.

Special thanks to the original Basalt contributors and the projects that make this work possible:

- [Basalt](https://github.com/jesdga95/basalt)
- [Strata](https://github.com/Niko1221/Strata)
- [Infernix](https://github.com/Wallawalla47/Infernix)
- [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)
- [NInfer](https://github.com/Neroued/ninfer)

## License

MIT License. See [LICENSE](LICENSE) for details.
