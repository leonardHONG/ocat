# ocat 架构

ocat 是一个单卡优先的 CUDA LLM 推理运行时。它不打算成为另一个大而全的 serving 框架，而是把 vLLM 和 SGLang 最核心的 runtime 机制、llama.cpp 的轻量工程形态浓缩进一个窄但完整的系统：每一层都可验证、可测量、可单独替换。

我们对标的不是这三个项目的功能列表，而是它们各自最难的那部分。从 vLLM 学 paged KV cache 和 continuous batching，从 SGLang 学低开销调度和 cache-aware 的思路，从 llama.cpp 学轻量、可本地运行的工程纪律，从 TensorRT-LLM 学为特定硬件做执行规划。不做的事情见 non_goals.md。

Linux x86_64 和 Windows x64 共用 Core、CUDA kernel 和 Artifact；平台差异限制在文件、路径和打包边界。

## 分层

```
Frontend       CLI、benchmark、未来的薄 HTTP 层
Engine Core    请求生命周期，submit/step API
Scheduler      token-budget 调度，decode 优先，chunked prefill
KV Cache       paged NHD block 池，GPU 常驻 block table
Model Runner   机械执行 KernelInvocation 序列，CUDA Graph 重放
Kernels        按 SM 架构分族 dispatch，cuBLASLt 加自研融合算子
Memory         一次性 arena 分配，稳态零 malloc
```

Frontend 层负责一切和文本有关的事：tokenize、detokenize、chat template 都在这里完成，引擎内部只见 token id。这条边界让 C++ 侧永远不需要 tokenizer。

Engine Core 暴露的 API 从第一天就是 submit 和 step 两个动作。单请求生成只是 batch 等于 1 的特例，这样后面引入 continuous batching 时公开接口不需要任何改动。

Scheduler 的策略是统一的：所有请求共享一个 token budget，decode 优先，长 prompt 必须切块。但执行路径是分开的，prefill chunk 和 decode step 的 kernel 形态完全不同，调度器把它们分别交给 Model Runner。一句话概括：policy unified, kernels separated。

KV Cache 的默认布局是 NHD，块地址由 block id 推导，元数据里不出现裸指针。即使在纯 BF16 模式下，池子也为 FP8 的 scale 预留了区域，启用量化时布局不需要推倒重来。最早的 contiguous 布局永久保留，作为 paged 路径出问题时的二分工具。

Model Runner 不是通用图执行器，也不理解模型类型。ExecutionPlanner 在加载阶段把 dense decoder 编译为 prefill 计划和按 batch bucket 划分的 decode 计划；每个计划是已经确定 kernel、buffer、scalar 和 launch 配置的 KernelInvocation 序列。Model Runner 只做绑定与执行，decode 的稳态目标是一整步捕获成一张 CUDA Graph 直接重放。

Kernel 层按 sm_80、sm_86、sm_89、sm_90a、sm_100 和 sm_120 分族。GeForce Blackwell 与数据中心 Blackwell 分开验证。

## 窄腰

ExecutionPlanner 是整个系统的窄腰。它读入 ModelSpec、ModelArtifact、DeviceInfo 和 PlannerConfig，输出包含 prefill/decode ExecutionPlan 的 ExecutableModel。所有横切决策，包括 dtype、KV 布局、权重布局、kernel provider、graph bucket、架构分派和显存预算，都在这一处一次决定。推理框架最容易腐烂的地方就是这些决策散落在 runtime 分支和 kernel 里互相耦合，窄腰的存在就是为了堵住这件事。

权重融合是窄腰决策的典型例子。ModelSpec 只保留模型语义，ModelArtifact 使用规范化的 WeightRole 和 byte offset 描述转换后的权重；融合张量在转换工具里物化并记录在 artifact 中，加载器只做映射和绑定，不在热路径拼接。ExecutionPlan 通过固定 BufferSlot 和 offset 引用这些权重。

## 设计原则

这十条是项目的基准线，改动其中任何一条都需要新的 ADR。

1. ExecutionPlanner 是窄腰。
2. NHD 是默认 KV 布局，XPacked 只是实验性内部布局。
3. Engine API 从第一天就是 submit 和 step。
4. Correctness 主测试使用 teacher forcing。
5. Python tokenizer 先行，C++ tokenizer 后置。
6. Contiguous KV 永久保留为 debug backend。
7. 热路径零 malloc、零同步、零 Python。
8. Benchmark 从第一天包含 MBU、MFU 和 host overhead。
9. 每个 CUDA kernel 必须有 test、bench 和 notes。
10. v0 只支持 Llama 和 Qwen 的 dense 模型，runtime 不允许按 family 分支。

## 硬性不变量

热路径上：decode 循环里没有 Python，稳态没有 cudaMalloc 和 cudaFree，没有每 token 的 host 同步，没有 CPU 采样。所有随步变化的元数据都放在固定地址的 GPU buffer 里。

调度上：CPU 为下一步做的准备要和 GPU 当前步的执行重叠，调度器单步耗时的 p95 不超过 200 微秒。元数据双缓冲，host 不允许改写 GPU 可能正在读的 buffer。EOS 检测允许滞后一步，多算一个 token 的代价远小于每步同步。

内存上：KV 按 block 粒度分配，没写满的 block 不参与前缀共享，block table 常驻 GPU。

度量上：单流短上下文看 weight MBU，长上下文看 KV 带宽利用率，prefill 看 MFU。tokens/s 告诉你发生了什么，MBU 和 MFU 告诉你离硬件上限还有多远。CPU 时间和 GPU 时间分开统计，GPU idle gap 用 Nsight Systems 看。

## 里程碑

| 阶段 | 内容 | 关键验收 |
|---|---|---|
| M0 | Python reference 和 schema | Qwen3-0.6B 的 config 能完整解析，teacher-forced golden 能 dump |
| M1 | C++ engine 骨架 | teacher-forced 对齐通过，热路径无分配，ocat-bench 能跑 |
| M2 | paged KV 和 static batching | paged 与 contiguous 输出一致，混合长度 batch 正确 |
| M3 | decode graph 和 host 开销纪律 | launch gap 显著下降，调度 p95 小于 200 微秒 |
| M4 | continuous batching 和 chunked prefill | ShareGPT 负载下 TTFT 和 TPOT 可比 vLLM、SGLang |
| M5 | FP8 KV | 长上下文显存下降，teacher-forced 精度可接受 |
| M6 | 权重量化路径 | 与 llama.cpp 同精度公平对比 |

M2 里有一项必须提前做的功课：用最小原型验证 FlashInfer 能否以纯 C++ 方式集成。它维护的接口面是 Python 和 torch，直接消费它的 CUDA 模板头意味着自己管理实例化和 workspace。如果验证下来太重，M4 的 chunked prefill 改用一个朴素但正确的 append-attention kernel 过渡，慢没有关系，它只是 fallback。

M6 内部的顺序是 weight-only FP8 先行，然后 W4A16，最后 W8A8。weight-only FP8 是拿到两倍单流上限最便宜的一步，并且和 FP8 KV 共享反量化基础设施。在 M6 之前，任何与 llama.cpp 量化模型的单流对比都要注明精度不对等。

更远的事，包括 prefix cache、薄 HTTP 服务、structured output、投机解码、MoE 和 MLA，都排在 M6 之后再议。MoE 和 MLA 要分开看：前者难在 expert 路由，后者会侵入 KV 布局和 attention kernel，是两件事。
