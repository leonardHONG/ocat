# v0 范围

长期架构可以雄心勃勃，第一个能跑的闭环必须极小。这份文件定义 M0 到 M2 的严格边界，超出边界的需求一律推迟，不讨论。

## M0：Python reference 和 schema

这一阶段没有任何 CUDA 代码。目标是把模型描述和正确性基础设施先立起来，让后面所有 C++ 工作都有 golden 可对。

要做的事：

- ModelSpec、LayerPlan、FusedLayerPlan 三个 schema 定型
- 转换工具能解析 Qwen3-0.6B 和一个 Qwen2.5 小模型的 config，正确识别 q_norm、k_norm、tie_word_embeddings、qkv_bias 和 rope scaling
- 纯 PyTorch 的 reference 实现，算子顺序和 ocat 完全一致，每层 hidden state 可以一对一比较
- golden dump 工具：fp32 精度，attention 实现固定为 eager，输出 prefill logits、teacher-forced 逐步 decode logits 和逐层 hidden state

验收就一条：对 Qwen3-0.6B 跑通整套 dump 和 compare 流程。

## M1：C++ engine 骨架

第一个真正跑在 GPU 上的版本。单请求，batch 等于 1，BF16，contiguous KV，greedy 采样。GEMM 用 cuBLASLt，自研的只有四个小算子：RMSNorm 带 residual 融合和 Qwen3 的 qk_norm、RoPE、SiLU-mul、greedy argmax。

CLI 是 Python 包一层 pybind，tokenizer 留在 Python 侧。纯 C++ 命令行工具连同 C++ tokenizer 一起后置，这件事看起来小，实际不小，不要让它拖 M1。

验收标准：

1. teacher-forced 对齐通过。每一步喂 reference 的 token 比较 logits，要求容差带内且 greedy top-1 完全一致。自由生成只跑 32 个 token 做冒烟，不作为门禁，因为自由对比在长序列上必然发散，发散不代表实现错了。
2. 每层 hidden state 可以 dump，出问题能逐层二分。
3. decode 稳定运行 128 token，稳态没有 cudaMalloc，没有显存泄漏。
4. 每步延迟可测，Nsight timeline 可分析。
5. weight MBU 达到 50% 即可。更高的数字是 M3 之后的事，现在不追。

有一个变量要尽早实测：cuBLASLt 在 n 等于 1 时的 GEMV 表现。BF16 下它通常够用，但如果实测拖累 MBU，自研 GEMV 就提前，这本来就是计划内的能力。

## M2：paged KV 和 static batching

把 KV cache 换成 paged NHD 后端，block table 上 GPU，batch 支持 1、2、4、8 的静态混合长度运行。contiguous 后端保留，并成为 paged 路径的对照组：同样的输入，两个后端输出必须一致。

这一阶段还有一项功课：花一两天用最小原型验证 FlashInfer 的纯 C++ 集成路径。结论直接决定 M4 的 chunked prefill 走集成还是走自写朴素 kernel 的过渡路线。

## M0 到 M2 一律不做

paged 之外的调度、continuous batching、CUDA Graph、HTTP 接口、FP8、INT4、prefix cache、top-p、投机解码、MoE、多卡。

## 工程约定

构建只在 Linux 和 WSL2 上进行，Windows 原生构建不支持。用 WSL 的话请把仓库 clone 进 ext4 文件系统，在 /mnt 路径下编译会慢好几倍。换行符由 .gitattributes 统一为 LF。

CI 没有 GPU，所以线上只做编译检查和纯 Python 单测，CUDA 正确性测试和性能基准在本地跑，推送前执行 scripts/prepush_gpu.sh。
