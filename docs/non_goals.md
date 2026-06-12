# Non-goals

ocat 的目标是把单卡 CUDA decode path 的每一层吃透，做到可验证、可测量、可复现。它不是要在第一天替代 vLLM、SGLang 或 llama.cpp。下面这些事我们明确不做，大部分是 M6 之前不做，少数是永远不做。

**多 GPU 和多节点。** 消费卡没有 NVLink，PCIe 上做 TP 得不偿失。最远考虑到双卡 pipeline parallel，那也是 M6 之后的事。

**MoE 和 MLA。** 两者难在不同的层：MoE 难在 expert 路由和 grouped GEMM，MLA 会直接侵入 KV 布局和 attention kernel。都很有价值，都不属于现在。

**多模态、embedding 模型、reranker，以及任意 HuggingFace 架构的兼容。** v0 只支持 Llama 和 Qwen 的 dense decoder-only 模型。Gemma 也不在列，它的 softcap、滑窗变体和 norm 位置差异不是第一阶段该吃的复杂度。

**LoRA 和 RL rollout。**

**完整的 OpenAI 兼容 API。** streaming、logprobs、chat template、usage 统计这些都重要，但都不训练核心推理能力。M6 之前最多提供一个薄的 generate 接口。

**CPU、AMD、Metal、Vulkan 后端。** CUDA-only 是 ADR 级别的决定。一个人维护多后端的结局是所有后端都停在半成品。

**Windows 原生构建。** 开发可以在 Windows 上进行，构建目标只有 Linux 和 WSL2。

**Kubernetes 和生产 serving 运维。**

**beam search。**
