from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path

import pytest

from heterodecode.rtl_oracle import selector_oracle


def test_randomized_selector_order_and_scores() -> None:
    randomizer = random.Random(17)
    for _ in range(100):
        query = [randomizer.randint(-8, 7) for _ in range(16)]
        summaries = [
            [randomizer.randint(-8, 7) for _ in range(16)] for _ in range(12)
        ]
        selected = selector_oracle(query, summaries, 4)
        assert len(selected) == 4
        assert selected == sorted(selected, key=lambda item: (-item[1], item[0]))


def test_checked_rtl_testbench() -> None:
    if not shutil.which("iverilog") or not shutil.which("vvp"):
        pytest.skip("iverilog is not installed")
    root = Path(__file__).parents[1]
    output = root / "build" / "kv_block_selector_tb"
    output.parent.mkdir(exist_ok=True)
    subprocess.run(
        [
            "iverilog",
            "-g2012",
            "-o",
            str(output),
            str(root / "rtl" / "topk_unit.sv"),
            str(root / "rtl" / "kv_block_selector.sv"),
            str(root / "fpga" / "rtl" / "heterodecode_fpga_top.sv"),
            str(root / "rtl" / "tb" / "kv_block_selector_tb.sv"),
        ],
        check=True,
    )
    result = subprocess.run(["vvp", str(output)], check=True, text=True, capture_output=True)
    assert "PASS" in result.stdout


@pytest.mark.parametrize(
    ("module", "testbench"),
    [
        ("packed_int4_dot_product", "packed_int4_dot_product_tb"),
        ("attention_value_accumulator", "attention_value_accumulator_tb"),
    ],
)
def test_decode_datapath_rtl(module: str, testbench: str) -> None:
    if not shutil.which("iverilog") or not shutil.which("vvp"):
        pytest.skip("iverilog is not installed")
    root = Path(__file__).parents[1]
    output = root / "build" / testbench
    output.parent.mkdir(exist_ok=True)
    subprocess.run(
        [
            "iverilog",
            "-g2012",
            "-o",
            str(output),
            str(root / "rtl" / f"{module}.sv"),
            str(root / "rtl" / "tb" / f"{testbench}.sv"),
        ],
        check=True,
    )
    result = subprocess.run(
        ["vvp", str(output)],
        check=True,
        text=True,
        capture_output=True,
    )
    assert "PASS" in result.stdout
