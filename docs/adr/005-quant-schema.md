# ADR-005: 量化 schema 现在定型，实现后置

状态：已采纳，2026-06

## 背景

v0 只跑 BF16，但 FP8 KV、weight-only FP8、W4A16、W8A8 都在路线图上。如果 artifact 格式和 KV 池布局不提前给量化留位置，每上一种量化就要破坏一次格式，转换过的模型全部作废。

## 决定

artifact 里的 quant.json 现在就固定 schema，BF16 模型写 none：

```json
{
  "format_version": 1,
  "weight_quant": {
    "type": "none",
    "group_size": null,
    "scale_dtype": null,
    "zero_point": false,
    "layout": null
  },
  "activation_quant": { "type": "none" },
  "kv_quant": {
    "type": "none",
    "scale_granularity": null,
    "scale_dtype": null
  }
}
```

FP8 KV 启用时 kv_quant 写 fp8_e4m3，scale 粒度为 per_block_per_kv_head，scale 用 fp32。W4A16 启用时 weight_quant 写 int4 加 group_size 和 layout 字段。

KV 池在 BF16 模式下也预留 scale 区域，布局由 KVCacheLayoutPlan 在 plan 时一次定死，启用 FP8 KV 不改池子结构。scale 的粒度选 per-block per-kv-head：每页一个 scale 太粗，逐通道太重，这是折中点，后续可以在此基础上细化。K 比 V 难量化，RoPE 会带来通道级离群值，接口允许 K 和 V 使用不对称格式。

benchmark 必须执行同精度对比原则：BF16 比 BF16，FP8 比 FP8，W4 比 W4。在权重量化落地之前，所有与 llama.cpp 量化模型的单流对比都要注明精度不对等。

## 后果

量化落地时只填实现，不动格式。代价是现在就要想清楚 scale 粒度和池布局，这份思考已经完成并固化在 kv_cache.h。
