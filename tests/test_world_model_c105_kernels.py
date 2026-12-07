"""Seal the three C105 kernel copies used by data-api and toolbox."""

from hashlib import sha256
from pathlib import Path

from pwb.world_model import (
    c105_event_kernel,
    c105_nav_kernel,
    c105_text_kernel,
)


def test_c105_modules_match_the_cross_repository_seals():
    expected = {
        c105_event_kernel: "c7d246051c654e6a0f166bed80995fbb82f20d301738dac6551e43a74bee1c51",
        c105_nav_kernel: "5955caca59e0419bca8533fd5b45a3c055621b98a7c2c420f4583f8771ecf227",
        c105_text_kernel: "c768664db8513ddc1bdb928b31265130543ac9a6ae58e4985d64bb797e732cdc",
    }
    for module, digest in expected.items():
        assert sha256(Path(module.__file__).read_bytes()).hexdigest() == digest
