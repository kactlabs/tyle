"""Shared helpers for the tyle tests."""

import shutil
import tempfile
import unittest
from pathlib import Path

import tyle
from tyle import constants as C

ROOT = Path(__file__).resolve().parent.parent


def base_metadata(**overrides):
    """Smallest metadata dict that satisfies the writer's required keys."""
    md = {
        "tyle.arch": "llama",
        "tyle.name": "test",
        "tyle.context_length": tyle.Typed(C.VT_U32, 128),
        "tyle.embedding_length": tyle.Typed(C.VT_U32, 8),
        "tyle.block_count": tyle.Typed(C.VT_U32, 1),
        "tyle.head_count": tyle.Typed(C.VT_U32, 1),
        "tyle.head_count_kv": tyle.Typed(C.VT_U32, 1),
        "tyle.target_isa": ["avx2"],
        "tyle.tokenizer.model": "bpe",
        "tyle.tokenizer.tokens": ["a", "b"],
    }
    md.update(overrides)
    return md


class TmpDirTestCase(unittest.TestCase):
    """Gives each test a temporary directory, removed afterwards."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tyle_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def path(self, name="model.tyle") -> str:
        return str(self.tmp / name)

    def write_and_load(self, tensors, path=None, **file_kwargs):
        """Write `tensors` to a file and load it back. Returns the loaded TyleFile."""
        path = path or self.path()
        metadata = file_kwargs.pop("metadata", None) or base_metadata()
        tyle.write(tyle.TyleFile(metadata=metadata, tensors=tensors, **file_kwargs), path)
        return tyle.load(path)
