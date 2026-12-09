
# Basalt-RTX40

### Bring powerful local AI inference to NVIDIA RTX 40-Series GPUs.

**Basalt-RTX40** is an independent NVIDIA Ada Lovelace (`sm_89`) adaptation of [Basalt](https://github.com/jesdga95/basalt), bringing high-performance local LLM inference to GeForce RTX 40-Series desktop and laptop GPUs.
Run advanced AI models directly on your own hardware with optimized GPU execution, speculative decoding, efficient memory management, and OpenAI-compatible and Anthropic-compatible APIs.

> **Release status:** use the [latest release](https://github.com/FahadAlAlawi/basalt-RTX40/releases/latest).
> Each release note says what changed and what was verified; anything older is superseded.

<p align="center">
  <img src="docs/img/Qwen4_max-running1.png" alt="Qwen4 running a single AI agent" width="800" />
  <br />
  <sub><strong>Single-Agent Execution</strong> - Qwen4 running an individual AI agent. (Default = --max-running 1)</sub>
</p>

<p align="center">
  <img src="docs/img/Qwen4.gif" alt="Qwen4 running four AI agents in parallel" width="800" />
  <br />
  <sub><strong>Parallel Multi-Agent Execution</strong> - Qwen4 running four AI agents simultaneously. (--max-running 4)</sub>
</p>

<p align="center">
  <img src="docs/img/frontend-rtx40.png" alt="Basalt-RTX40 web interface" width="800" />
  <br />
  <sub><strong>Basalt-RTX40 Web Interface</strong> - on NVIDIA RTX 40-Series GPUs.</sub>
</p>

## Why Basalt-RTX40?
The original Basalt project targets NVIDIA Blackwell GPUs. This fork brings its inference engine and optimizations to NVIDIA Ada Lovelace, extending Basalt to the entire RTX 40-Series lineup.

- **Dedicated RTX 40-Series support** — Built specifically for Ada Lovelace GPUs (`sm_89`).
- **Current model packs** — loads the packs published today, including the 0.7.0+ layout with `dense_i8` projections, an int8 head and FP8 hyper-connections.
- **High-performance inference** — Optimized CUDA execution and speculative decoding for faster generation.
- **Beyond VRAM limitations** — Utilize GPU VRAM, system RAM, and supported storage-backed memory tiers to run models larger than available graphics memory.
- **Efficient MoE execution** — Optimized expert handling and memory management for Mixture-of-Experts models.
- **Long-context inference** — Support for large prompts and extended conversations.
- **Modern API compatibility** — OpenAI-compatible and Anthropic-compatible interfaces for existing AI applications.
- **Local and private** — Run inference on your own hardware without sending prompts to external AI inference services.

## Memory Management
Basalt uses a multi-tier memory architecture to extend model capacity beyond physical GPU memory.
| Memory Tier | Role |
|:--|:--|
| **GPU VRAM** | Provides fast access to GPU-resident model data and inference resources. |
| **System RAM** | Accommodates additional model data that cannot fit in GPU memory. |
| **NVMe SSD** | Provides an additional storage-backed tier for model data exceeding available RAM. |

This approach allows larger models to run across available hardware resources rather than requiring the entire model to fit in GPU VRAM.
Actual performance depends on memory bandwidth, PCIe transfer speeds, storage performance, model architecture, quantization, and context length.

## Performance
Measured on an **NVIDIA GeForce RTX 4080 (16 GB VRAM)** with **64 GB system RAM**, using
`basalt-bench` (cold, no prompt cache).

| Model | Prefill (PP) | Generation (TG) |
|:--|--:|--:|
| Gemma 4 26B A4B | 1,970 tokens/s | 291 tokens/s |
| Inkling 2 Mini | 4,756 tokens/s | 362 tokens/s |
| Qwen3.8-Flash-Next UD-IQ3_XXS | 2,705 tokens/s | 164 tokens/s |
| Swift Qwen3.8-Flash-Next IQ3_S | 2,789 tokens/s | 164 tokens/s |
| DeepSeek V4.1 Flash IQ2_XXS | 176 tokens/s * | 14 tokens/s * |
| Qwen4-35B-A3B | 8,915 tokens/s | 277 tokens/s |

**Benchmark notes:**
- Prefill results cover real 8K, 16K, and 32K prompt workloads.
- Generation results cover conversational, structured, and prose workloads.
- The highest Prefill and Generation results are reported independently; they do not represent simultaneous throughput.
- Results vary depending on model quantization, context length, memory configuration, and workload.
- Per-model results with the full measurement protocol are in the
  [release notes](https://github.com/FahadAlAlawi/basalt-RTX40/releases).
- \* DeepSeek V4.1 Flash: 8K prefill and one conversational generation only. The model loads and runs
  normally, but the full benchmark matrix cannot complete on a 64 GB machine - the pack is 258 GB and the
  engine's RAM guard stops the run rather than starve Windows. Its throughput row is a single cold arm, not
  a comparable maximum.

### Qwen4-35B-A3B on RTX 4080
A **45.4 GB NVFP4 model pack** can run end-to-end on an RTX 4080 by combining GPU VRAM and system memory.
With DFlash 2 speculative decoding enabled, a dedicated 32K benchmark achieved:

- **223–230 tokens/s** generation.
- Approximately **500 tokens/s** prompt processing.
This demonstrates how optimized memory management and speculative decoding can extend local inference beyond the physical VRAM capacity of a GPU.

## Supported GPUs
Basalt-RTX40 targets NVIDIA Ada Lovelace (`sm_89`) architecture.

### Desktop GPUs
- GeForce RTX 4090
- GeForce RTX 4080 SUPER
- GeForce RTX 4080
- GeForce RTX 4070 Ti SUPER
- GeForce RTX 4070 Ti
- GeForce RTX 4070 SUPER
- GeForce RTX 4070
- GeForce RTX 4060 Ti
- GeForce RTX 4060

### Laptop GPUs
- GeForce RTX 4090 Laptop GPU
- GeForce RTX 4080 Laptop GPU
- GeForce RTX 4070 Laptop GPU
- GeForce RTX 4060 Laptop GPU
- GeForce RTX 4050 Laptop GPU

All listed RTX 40-Series GPUs are supported by this fork.

**Important:** This project targets NVIDIA RTX 40-Series GPUs. RTX 50-Series / Blackwell users should use the [original Basalt project](https://github.com/jesdga95/basalt).

## Supported Models
Basalt supports multiple model architectures, including:

- Gemma
- Inkling
- Qwen
- DeepSeek
- GLM
- ERNIE
- Hy4

Compatibility depends on the model architecture, quantization format, conversion requirements, and available model pack.
Not every model or quantization is supported in every configuration. Actual model capacity depends on available GPU memory, system RAM, and context length.
For model-specific information, see the [Models documentation](docs/models/index.md).

## Quick Start
Get Basalt-RTX40 running on your machine in a few steps.

### 1. Download
Download the [latest release](https://github.com/FahadAlAlawi/basalt-RTX40/releases/latest) - for Windows x64, Linux x64 and Linux arm64.
Extract the downloaded archive to your preferred location.

### 2. Download a Model
Choose a compatible model and download its supported model pack.
Make sure the model's quantization and memory requirements are suitable for your GPU and available system RAM.

### 3. Configure
Open the configuration file and set the model path and inference options according to your hardware.
For configuration details and available options, see the [Configuration Guide](docs/configuration/index.md).

### 4. Start Basalt
Launch the server using the included startup script or the documented command for your platform.
Once the server starts, it will expose its API endpoint locally.

### 5. Connect and Chat
Open the local web interface in your browser and start chatting.
You can also connect external applications using the OpenAI-compatible or Anthropic-compatible API.

**Need help?** See the [Running Basalt Guide](docs/running.md) for detailed instructions.

## Requirements
- NVIDIA GeForce RTX 40-Series GPU.
- Compatible NVIDIA graphics driver.
- CUDA Toolkit 13, for the `cublas64_13.dll` and `cublasLt64_13.dll` runtime. The archive ships no CUDA libraries, so a driver-only install is not enough.
- Windows x64 or a supported Linux environment.
- Python 3.12 or newer for the local server.
- Sufficient system RAM and storage for your selected model.

**[Download NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)**
Actual model capacity and performance depend on available GPU memory, system RAM, storage performance, quantization, and context length.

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
