# ocat

ocat is an experimental single-GPU LLM inference runtime focused on CUDA
kernels, KV-cache management, and autoregressive decoding. It targets SM89
and newer NVIDIA GPUs and supports Llama/Qwen-like dense decoder-only models.

The project is in the skeleton stage: interfaces and design documents are in
place, implementation starts with milestone M0.

## Design

- [Architecture](docs/architecture.md) — layers, design principles, milestones
- [v0 scope](docs/v0_scope.md) — strict boundaries for M0 to M2
- [Non-goals](docs/non_goals.md)
- [ADRs](docs/adr/) — decisions that would be expensive to reverse

## Building

Linux or WSL2 only, with CUDA 12.8 or newer. If you use WSL2, clone the
repository into the WSL ext4 filesystem rather than under /mnt, otherwise
build IO is several times slower.

```bash
./scripts/build.sh
```
