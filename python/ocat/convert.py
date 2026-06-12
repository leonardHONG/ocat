"""Offline conversion: HuggingFace checkpoint -> ocat artifact.

Artifact layout (no custom binary format in v0; safetensors + JSON):

    model.ocat/
      config.json        # ModelSpec fields (incl. qkv_bias / qk_norm /
                         # tie_word_embeddings / rope_scaling)
      tokenizer.json
      weights.safetensors  # fused qkv / gate_up, target layout
      layout.json
      quant.json         # schema reserved now (M4: fp8 weight-only / W8A8 / W4A16)
      manifest.json
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="ocat-convert", description=__doc__)
    parser.add_argument("--model", required=True, help="HF model id or local path")
    parser.add_argument("--out", required=True, help="output artifact directory")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "f16"])
    args = parser.parse_args()

    # TODO(M0): config parse -> weight name mapping -> fuse qkv/gate_up ->
    # layout transform -> write artifact + manifest.
    raise NotImplementedError(f"ocat-convert: not implemented (M0); args={args}")


if __name__ == "__main__":
    main()
