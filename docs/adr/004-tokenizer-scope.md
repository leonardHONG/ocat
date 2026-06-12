# ADR-004: Python tokenizer 先行，C++ tokenizer 后置

状态：已采纳，2026-06

## 背景

一个纯 C++ 的命令行工具意味着 C++ 侧要有完整的 tokenizer：tokenizer.json 解析、byte-level BPE、normalizer、特殊 token、chat template、流式 detokenize 的 UTF-8 边界处理。这串东西看起来像配角，工作量却足以拖垮 M1 的范围。而 M1 的目标是引擎正确性，不是打包形态。

## 决定

v0 的 CLI 是 Python 包一层 pybind：Python 负责 tokenize 和 detokenize，引擎只见 token id。纯 C++ CLI 连同 tokenizers-cpp 或等价方案的集成一起后置，等单二进制打包成为当期目标时再做。

## 后果

M1 范围不膨胀，正确性工作不被打断。单二进制的长期方向不受影响，只是顺序问题。
