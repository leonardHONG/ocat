# ocat

ocat is an experimental single-GPU LLM inference runtime focused on CUDA
kernels, KV-cache management, and autoregressive decoding. It targets SM80
and newer NVIDIA GPUs and supports Llama/Qwen-like dense decoder-only models.

The project is under active development.

## Design

- [Architecture](docs/architecture.md) — layers, design principles, milestones
- [v0 scope](docs/v0_scope.md) — strict boundaries for M0 to M2
- [Non-goals](docs/non_goals.md)
- [ADRs](docs/adr/) — decisions that would be expensive to reverse

## Building

Requirements: CMake 3.26+, a C++20 compiler, and CUDA 11.8+. Blackwell targets
require CUDA 12.8+.

Linux or WSL2:

```bash
./scripts/build.sh
```

Windows, from a VS 2022 Developer PowerShell:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```
