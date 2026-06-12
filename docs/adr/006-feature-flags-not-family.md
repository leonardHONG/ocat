# ADR-006: Runtime 按 feature flag 分支，不按 model family 分支

状态：已采纳，2026-06

## 背景

ModelSpec 里有一个 ModelFamily 枚举。这种枚举有一个常见的堕落路径：今天 runtime 里写一句按 family 判断的分支图方便，半年后 model_runner 和 kernel 里长满了它，ExecutionPlanner 想集中决策的初衷就名存实亡了。Qwen3 与 Llama 的差异本质上是几个特性的有无，不是一个不可分解的整体。

## 决定

family 只在 Python 转换工具里使用，用于权重名映射和 config 解析。转换时把 HF config 的原始字段解析成 ModelSpec 上的 resolved flags，比如 qk_norm、qkv_bias、tie_word_embeddings、rope 的 scaling 类型。ModelSpec 不镜像原始 config，只存解析后的唯一真相。

C++ runtime 和所有 kernel 只允许按 feature flag 分支，禁止按 family 分支。新模型如果只是已有特性的新组合，runtime 一行都不用改。

## 后果

支持一个新的 dense 模型变成纯转换层的工作。代价是新特性必须先建模成 flag 再实现，这是好的强制。
