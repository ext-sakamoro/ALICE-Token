#!/usr/bin/env python3
"""Python-side tests for the `python` feature (src/ffi.rs, mod python).

Builds the crate as a Python extension for the interpreter running this script
(`cargo rustc --lib --crate-type cdylib --features pyo3`, PYO3_PYTHON = this
interpreter), imports it as `alice_token`, checks that the byte-level tokenizer maps each byte
to its own id, that a tiktoken vocabulary written below applies its merge
(byte pair encoding), that decode inverts encode, that encode_parallel returns
the same ids as encode for every chunk size, and that a bad vocabulary and a zero
chunk size are refused.

The extension is built in the debug profile on purpose: debug assertions make
pyo3 abort on a misaligned pyclass (contents aligned above CPython's 16 bytes),
which a release build would run as silent undefined behaviour (src/python.rs
also asserts the alignment of every pyclass at compile time).

Usage: python3 scripts/test_python_bindings.py
Exit 1 when the build fails, when a test fails or when no test ran.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODULE = None  # set by load_module()


def build_extension() -> pathlib.Path:
    env = dict(os.environ)
    env["PYO3_PYTHON"] = sys.executable
    target_dir = pathlib.Path(env.get("CARGO_TARGET_DIR", ROOT / "target"))
    cmd = ["cargo", "rustc", "--lib", "--crate-type", "cdylib", "--features", "python"]
    profile = "debug"
    if sys.platform == "darwin":
        # the interpreter provides the Python symbols at import time; maturin passes the same
        # two arguments (a dependency's build script cannot add link arguments to this cdylib)
        cmd += ["--", "-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"]
    print("+", " ".join(cmd), f"(PYO3_PYTHON={sys.executable})", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    out = target_dir / profile
    for name in ("libalice_token.so", "libalice_token.dylib", "alice_token.dll"):
        if (out / name).is_file():
            return out / name
    raise SystemExit(f"no extension library found in {out}")


def load_module(lib: pathlib.Path, workdir: pathlib.Path):
    suffix = ".pyd" if sys.platform == "win32" else ".so"
    dest = workdir / f"alice_token{suffix}"
    shutil.copyfile(lib, dest)
    spec = importlib.util.spec_from_file_location("alice_token", dest)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {dest}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import base64

SAMPLES = [b"", b"hello", b"Hello, world! 123", "日本語と emoji 🐍".encode(), bytes(range(256))]


def tiktoken_vocab(merges: list[bytes]) -> str:
    """tiktoken text format: one "<base64 token> <rank>" line per token; ranks 0..255 are the single bytes."""
    lines = [f"{base64.b64encode(bytes([b])).decode()} {b}" for b in range(256)]
    lines += [f"{base64.b64encode(m).decode()} {256 + i}" for i, m in enumerate(merges)]
    return "\n".join(lines) + "\n"


class ByteLevelTests(unittest.TestCase):
    def test_each_byte_is_its_own_id(self):
        tok = MODULE.AliceTokenizer()
        self.assertEqual(tok.vocab_size, 256)
        for s in SAMPLES:
            with self.subTest(s=s[:12]):
                self.assertEqual(tok.encode(s), list(s))
                self.assertEqual(bytes(tok.decode(list(s))), s)

    def test_without_pretokenizer_too(self):
        tok = MODULE.AliceTokenizer(use_gpt4_pattern=False)
        self.assertEqual(tok.encode(b"hello world"), list(b"hello world"))


class TiktokenTests(unittest.TestCase):
    def test_a_merge_is_applied(self):
        tok = MODULE.AliceTokenizer(tiktoken_vocab([b"he", b"ll"]))
        self.assertEqual(tok.vocab_size, 258)
        self.assertEqual(tok.encode(b"hello"), [256, 257, ord("o")])
        self.assertEqual(bytes(tok.decode([256, 257, ord("o")])), b"hello")
        for s in SAMPLES:
            with self.subTest(s=s[:12]):
                self.assertEqual(bytes(tok.decode(tok.encode(s))), s)

    def test_bad_vocabulary_raises(self):
        with self.assertRaises(ValueError):
            MODULE.AliceTokenizer("not base64 !!! x\n")


class ParallelTests(unittest.TestCase):
    def test_parallel_matches_serial(self):
        tok = MODULE.AliceTokenizer(tiktoken_vocab([b"he", b"ll"]))
        text = b"hello hello, well hello there " * 40 + "\u3042\u3044 hello".encode()
        for chunk in (1, 7, 64, len(text)):
            with self.subTest(chunk=chunk):
                self.assertEqual(tok.encode_parallel(text, chunk), tok.encode(text))

    def test_zero_chunk_size_raises(self):
        with self.assertRaises(ValueError):
            MODULE.AliceTokenizer().encode_parallel(b"abc", 0)


def main() -> int:
    global MODULE
    print(f"python {sys.version.split()[0]} ({sys.executable})", flush=True)
    lib = build_extension()
    with tempfile.TemporaryDirectory() as tmp:
        MODULE = load_module(lib, pathlib.Path(tmp))
        suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun == 0:
        print("no test ran", file=sys.stderr)
        return 1
    print(f"python bindings: {result.testsRun} tests, {len(result.failures)} failures, {len(result.errors)} errors")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
