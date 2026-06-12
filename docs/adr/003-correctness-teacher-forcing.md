# ADR-003: Correctness 主测试使用 teacher forcing

状态：已采纳，2026-06

## 背景

自由生成的逐 token 对比是个坏测试。BF16 与参考实现之间的微小浮点差异迟早让某一步的 top-1 翻转，之后整个序列发散。这不说明实现有错，只说明生成路径本身是混沌的。用它做门禁，要么误报不断，要么被迫放宽到没有意义。

## 决定

正确性测试分四层：逐层 hidden state 对比、prefill logits 对比、teacher-forced decode 对比、自由生成冒烟。前三层是门禁，每一步都喂参考实现的 token，比较 logits 的误差带、top-1 一致率和 KL 散度。自由生成只跑短序列，要求不崩、不出 NaN、不死循环，不比内容。

golden 的生成规则固定：HF 参考用 fp32，attention 实现固定为 eager，不与 sdpa 或 flash attention 混用。显存不够退到 bf16 时必须在 golden 元数据里记录。greedy 测试无随机，sampling 测试固定 seed。

## 后果

测试结果稳定可复现，出问题可以逐层二分定位。代价是 golden dump 流程要先于一切 CUDA 工作完成，这正是 M0 排在最前面的原因。
