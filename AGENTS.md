# AGENTS.md

Basalt is a local inference engine built for NVIDIA Blackwell (sm_120) on Linux and Windows x64. A model runs on one Blackwell GPU, optionally with more GPUs as peer expert tiers, and, for the mixture-of-experts models, system RAM holding the rest (a dense model runs fully on one GPU). The C++/CUDA engine is in `src/` and `include/`, each model's own code under `src/models/<model>`, and the Python server with an OpenAI- and Anthropic-compatible API is in `serve/`.

## Rules

[CONTRIBUTING.md](CONTRIBUTING.md) is the project's rulebook and applies to agents in full: scope, platform and model layering, one fast path, what every change must include, benchmark hygiene, commits and docs. The rules below are only for agents.

- **Design the end state first.** Before writing code, design the architecture properly and read similar code. If a model already implements the feature, reuse that logic or make it shared. Do not propose features or improvements before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about Basalt.
- **Prevent duplicate PRs and require evidence.** Before proposing or opening a PR, check open issues and PRs for the same work. Don’t claim ABBA or KLD validation is complete unless the underlying run evidence is available, verifiable, and tied to the candidate and baseline revisions.
- **No amends, no force-pushes.** Always make new commits.
- **PR merges.** Use rebase and merge so commit messages keep their titles (prefer rebase and merge for larger commits; squash is fine for smaller commits).
- **Don't push or publish anywhere** (GitHub, HF, any remote) without the user's approval.
- **Don't write tools nobody asked for.**

## Where things live (this fork: basalt-ada)

The fork keeps its working material in folders with fixed meanings, so you never have to hunt:

| Path | What it holds |
|---|---|
| `src\`, `include\`, `cmake\`, `tests\`, `tools\`, `data\`, `assets\`, `docs\`, `serve\` | upstream engine layout, unchanged |
| `models\` | the .basalt model packs (plus `inkling2-bc\` source tree). **Read-only for agents: never create, delete, rename or modify anything here - the user owns this folder.** |
| `bin\` | the built basalt binaries this tree serves from (launcher entry point) |
| `build-tests\` | the active CMake build tree (all `scripts\build_*.bat` build here) |
| `configs\` | every serve/bench profile JSON (one per launcher; `.totals.json` run histories live in `configs\results\`) |
| `configs\results\` | result JSON + `.totals.json` from finished bench runs (history, not inputs) |
| `scripts\` | build/rebuild/probe batch scripts; logs they write land in the root |
| Root `.bat` files | launchers: `run_basalt_<N>_<model>-<type>.bat` start the server for that model (1-9, one per pack; ports in the JSONs, DeepSeek on :8094). Desktop shortcuts in `Desktop\Basalt\` drive the same profiles |
| `notes\` | the fork's own history: `ADA_STATUS.md` (current state + measured numbers), `ADA_PORT_NOTES.md` (porting decisions), `AGENT_HANDOFF.md`, `RUN_GEMMA4.md`, `release_v0.2.1.md` |
| `ada-ab\`, `ada-port\` | A/B experiment records and the founding port patch (provenance, keep) |
| `agent-files\`, `plans\` | per-run agent artifacts and plans (append-only history) |
| `gate\` | quality-gate corpus (`base.kld`, wikitext) + per-version gate result dirs; reruns compare against them |
| `local_bench\` | bench prompts + engine_bench.py |
| `dist\` | release packaging dir |

Read `notes/ADA_STATUS.md` first for current state and measured baselines before touching engine behavior; `CONTRIBUTING.md` remains the engineering rulebook. GPU policy: GPU 0 is always the RTX 4080 (compute only), never the display A1000.

