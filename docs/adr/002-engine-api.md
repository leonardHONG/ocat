# ADR-002: Engine API 从第一天就是 submit 和 step

状态：已采纳，2026-06

## 背景

最初的草案是 per-request 驱动：先 prefill，再循环 decode_step 直到结束。这个形态在引入 continuous batching 时必然被推翻，因为那时驱动执行的是引擎而不是请求。

## 决定

公开 API 只有两个核心动作：submit 提交请求并返回 id，step 推进引擎一步并返回新产生的 token。单请求生成是 batch 等于 1 的特例，用一个便捷的 generate 包装。step 的内部实现可以从单请求一路演化到 continuous batching，公开接口不变。

引擎只接受和产出 token id。tokenize 和 detokenize 全部发生在 Frontend 层。

## 后果

M1 到 M4 的调度演化不破坏任何公开接口。代价是 M1 的实现要多写一点请求簿记，这个代价一次性付清。
