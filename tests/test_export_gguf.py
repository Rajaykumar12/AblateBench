"""Plan phase 5: GGUF export command building (llama.cpp itself runs on Modal)."""
import pytest

from export_gguf import (
    LLAMA_CPP_COMMIT,
    convert_command,
    gguf_paths,
    needs_split,
    output_stem,
    parse_quant_types,
    quantize_command,
    split_command,
)


def test_quant_types_are_normalized_deduplicated_and_validated():
    assert parse_quant_types("q4_k_m, Q8_0,q4_k_m") == ["Q4_K_M", "Q8_0"]
    with pytest.raises(ValueError):
        parse_quant_types("Q4_K_M,Q9_9")
    with pytest.raises(ValueError):
        parse_quant_types(" , ")


def test_paths_reuse_the_converted_file_for_bf16():
    bf16, outputs = gguf_paths("/out", "model", ["Q4_K_M", "BF16"])
    assert bf16 == "/out/model-BF16.gguf"
    assert outputs == {"Q4_K_M": "/out/model-Q4_K_M.gguf", "BF16": bf16}


def test_output_stem_separates_models_that_share_a_checkpoint_folder_name():
    ckpt = "/cache/checkpoints/Qwen_Qwen3.8-27B/weight_coeff1.0/"
    assert output_stem(ckpt) == "weight_coeff1.0"
    assert output_stem(ckpt, "me/qwen3.8-27b-abliterated-gguf") == "qwen3.8-27b-abliterated"


def test_commands():
    assert convert_command("/ckpt", "/o/m-BF16.gguf", llama_dir="/l") == [
        "python", "/l/convert_hf_to_gguf.py", "/ckpt", "--outtype", "bf16", "--outfile", "/o/m-BF16.gguf",
    ]
    assert quantize_command("/o/m-BF16.gguf", "/o/m-Q8_0.gguf", "Q8_0", llama_dir="/l") == [
        "/l/build/bin/llama-quantize", "/o/m-BF16.gguf", "/o/m-Q8_0.gguf", "Q8_0",
    ]
    assert split_command("/o/m-BF16.gguf", llama_dir="/l") == [
        "/l/build/bin/llama-gguf-split", "--split", "--split-max-size", "45G",
        "/o/m-BF16.gguf", "/o/m-BF16",
    ]


def test_split_threshold_stays_under_the_hub_file_limit():
    assert not needs_split(37 * 1000**3)  # 35B Q8_0
    assert needs_split(70 * 1000**3)      # 35B BF16
    assert needs_split(49 * 1000**3)


def test_modal_image_pins_the_same_llama_cpp_commit():
    from pathlib import Path

    source = (Path(__file__).parent.parent / "modal_app.py").read_text()
    assert f'_LLAMA_CPP_COMMIT = "{LLAMA_CPP_COMMIT}"' in source
