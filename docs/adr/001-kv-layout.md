# ADR-001: NHD 是默认 KV cache 布局

状态：已采纳，2026-06

## 背景

最初的设计沿用了 vLLM 早期 PagedAttention kernel 的 x-packed 布局。那个布局是为特定向量化 decode kernel 设计的，问题在于它会锁死后续路线：现代 paged attention kernel 和 FlashInfer 的页式 KV 都以 NHD 为约定，选了 x-packed，以后想接 FlashInfer 做对照、fallback 或 chunked prefill 过渡，就要么转换布局要么放弃。

## 决定

NHD 是 ocat 的默认公共 KV 布局，每个 block 内按 token、kv_head、head_dim 排列，block 内直接就是一段 FlashAttention 兼容的连续 K/V。x-packed 只允许作为内部实验布局存在，由 ExecutionPlanner 为特定自研 kernel 选择。互操作和 fallback 路径必须始终保持 NHD 兼容。

## 后果

接 FlashInfer 或 FA 系 kernel 时零转换成本。自研 kernel 如果证明 x-packed 在某些 shape 上更快，可以局部启用，但它永远不是公共 ABI。
