"""Plan phase 5: GGUF export of a saved checkpoint, with llama.cpp.

llama.cpp's `convert_hf_to_gguf.py` writes a BF16 GGUF, and `llama-quantize` makes
each requested quantization from it. The Modal stage (`export_gguf` in
modal_app.py) runs these commands in an image that has llama.cpp built at
LLAMA_CPP_COMMIT. This module only builds the commands, so they can be tested
without llama.cpp.

The Hugging Face Hub rejects files over 50 GB, and the BF16 GGUF of a 35B model is
~70 GB. Any output over SPLIT_THRESHOLD_BYTES is split with `llama-gguf-split` into
SPLIT_MAX_SIZE parts, which llama.cpp loads directly from the first part.
"""
from __future__ import annotations

import os

# Pinned llama.cpp revision: its converter registers Qwen3_5ForCausalLM and
# Qwen3_5MoeForCausalLM (conversion/qwen.py), the classes AblateBench checkpoints use.
LLAMA_CPP_COMMIT = "279ba5e94eafd82b0ef120dcfae8ba09af4ddc12"
LLAMA_CPP_DIR = "/llama.cpp"

QUANT_TYPES = (
    "Q2_K", "Q3_K_M", "Q4_0", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0",
    "IQ4_XS", "F16", "BF16",
)
SPLIT_THRESHOLD_BYTES = 48 * 1000**3
SPLIT_MAX_SIZE = "45G"


def parse_quant_types(spec: str) -> list[str]:
    """"q4_k_m, Q8_0" -> ["Q4_K_M", "Q8_0"], each checked against QUANT_TYPES."""
    types = [t.strip().upper() for t in spec.split(",") if t.strip()]
    unknown = [t for t in types if t not in QUANT_TYPES]
    if not types or unknown:
        raise ValueError(f"unknown quant types {unknown or spec!r}; choose from {QUANT_TYPES}")
    return list(dict.fromkeys(types))


def output_stem(checkpoint_path: str, repo_id: str = "") -> str:
    """Base name of the output folder and files: the target repo's name without "-gguf",
    else the checkpoint folder's name (which different models can share)."""
    name = repo_id.split("/")[-1].removesuffix("-gguf")
    return name or os.path.basename(checkpoint_path.rstrip("/"))


def gguf_paths(out_dir: str, stem: str, quant_types: list[str]) -> tuple[str, dict[str, str]]:
    """(BF16 path, {quant type: path}). A requested BF16 output is the converted file."""
    bf16 = os.path.join(out_dir, f"{stem}-BF16.gguf")
    return bf16, {q: (bf16 if q == "BF16" else os.path.join(out_dir, f"{stem}-{q}.gguf"))
                  for q in quant_types}


def convert_command(checkpoint_path: str, bf16_path: str, llama_dir: str = LLAMA_CPP_DIR) -> list[str]:
    return [
        "python", os.path.join(llama_dir, "convert_hf_to_gguf.py"), checkpoint_path,
        "--outtype", "bf16", "--outfile", bf16_path,
    ]


def quantize_command(bf16_path: str, out_path: str, quant_type: str,
                     llama_dir: str = LLAMA_CPP_DIR) -> list[str]:
    return [os.path.join(llama_dir, "build", "bin", "llama-quantize"), bf16_path, out_path, quant_type]


def split_command(path: str, llama_dir: str = LLAMA_CPP_DIR, max_size: str = SPLIT_MAX_SIZE) -> list[str]:
    """Split `path` (x.gguf) into x-00001-of-0000N.gguf parts next to it."""
    return [
        os.path.join(llama_dir, "build", "bin", "llama-gguf-split"), "--split",
        "--split-max-size", max_size, path, path[: -len(".gguf")],
    ]


def needs_split(size_bytes: int) -> bool:
    return size_bytes > SPLIT_THRESHOLD_BYTES
