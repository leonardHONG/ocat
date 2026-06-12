# ocat benchmark harness

固定基准从第一天进流程，每次优化前后都跑同一套矩阵，结果存 JSON 进版本管理，防回归靠对比历史而不是靠记忆。

单流对标 llama.cpp，serving 对标 vLLM 和 SGLang。对比必须同精度：BF16 比 BF16，FP8 比 FP8，W4 比 W4。在权重量化落地之前，与 llama.cpp 量化模型的对比只能作为参考，必须注明精度不对等。

## 矩阵

模型取 Qwen3 的 0.6B、1.7B、8B 和 Llama 3.x 8B。精度先 BF16，量化路径落地后逐项加入。batch 取 1 到 16，输入长度从 128 到 8192，输出长度从 32 到 512。

## 指标

tokens/s 告诉你发生了什么，MBU 和 MFU 告诉你离硬件上限还有多远，所以两类都要。单流短上下文看 weight MBU，长上下文看 KV 带宽利用率，prefill 看 MFU。host 侧单独统计调度、构建 batch 和元数据更新的耗时，GPU idle gap 用 Nsight Systems 量。

每次运行输出一条 JSON 记录：

```json
{
  "model": "Qwen/Qwen3-0.6B",
  "gpu": "RTX 4090",
  "dtype": "bf16",
  "batch": 1,
  "input_len": 512,
  "output_len": 128,

  "ttft_ms": 0.0,
  "itl_ms": 0.0,
  "tokens_per_sec": 0.0,

  "decode_mbu": 0.0,
  "prefill_mfu": 0.0,
  "kv_bandwidth_util": 0.0,

  "gpu_idle_gap_percent": 0.0,
  "scheduler_p50_us": 0.0,
  "scheduler_p95_us": 0.0,
  "kernel_count_per_token": 0
}
```

阶段目标：M1 的 MBU 过 50% 就算合格，M3 之后冲 70% 到 80%，量化路径落地后再谈 85% 以上。早期不追高数字，先把测量本身做对。

## 计划中的命令

```bash
ocat bench --engine ocat  --model qwen3-0.6b.ocat --batch 1 --input-len 512 --output-len 128
ocat bench --engine vllm  --model Qwen/Qwen3-0.6B --batch 1 --input-len 512 --output-len 128
ocat report bench/*.json
```

计时用 CUDA events，排除 warmup。宏观瓶颈用 Nsight Systems，单 kernel 分析用 Nsight Compute。
