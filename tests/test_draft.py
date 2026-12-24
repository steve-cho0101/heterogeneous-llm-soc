"""Guessing tokens: sw/llm/draft.c against ref/draft.py, guess for guess."""

import ctypes
import pathlib
import subprocess

import numpy as np
import pytest

from ref import draft

ROOT = pathlib.Path(__file__).resolve().parent.parent
LIB = ROOT / "build" / "llm" / "libdraft.so"


@pytest.fixture(scope="module")
def c_guess():
    LIB.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-o", str(LIB),
                    str(ROOT / "sw/llm/draft.c")], check=True)
    fn = ctypes.CDLL(str(LIB)).draft_guess

    def guess(text, table, limit):
        buf = np.zeros(len(text) + 4, np.uint16)
        buf[:len(text)] = text
        words = np.ascontiguousarray(table.words, np.uint32)
        n = fn(buf.ctypes.data_as(ctypes.c_void_p), len(text), words.ctypes.data_as(ctypes.c_void_p),
               table.bits, table.threshold, limit)
        assert buf[len(text) + limit:].max(initial=0) == 0      # nothing written past the limit
        return buf[len(text):len(text) + n].tolist()
    return guess


@pytest.mark.parametrize("vocab,bits,threshold", [(4, 6, 26), (30, 8, 10), (49152, 12, 26), (6, 3, 1)])
def test_same_guesses(c_guess, vocab, bits, threshold):
    rng = np.random.default_rng(vocab)
    # Text with habits, so that both kinds of match happen
    texts = []
    for _ in range(12):
        t = rng.integers(0, vocab, 40).tolist()
        while len(t) < 300:
            i = int(rng.integers(0, len(t) - 8))
            t += t[i:i + int(rng.integers(2, 12))] + rng.integers(0, vocab, int(rng.integers(0, 3))).tolist()
        texts.append(t)
    table = draft.pack(draft.count([(t, 1, 1) for t in texts[:8]]), bits, threshold)
    lengths = set()
    for t in texts:
        for n in [1, 2, 3, 4, 5, 6, 7, *rng.integers(8, len(t), 40)]:
            limit = int(rng.integers(0, 4))
            want = draft.guess(t[:n], table, limit)
            assert c_guess(t[:n], table, limit) == want
            lengths.add(len(want))
    assert lengths == {0, 1, 2, 3}


def test_table():
    table = draft.pack([(h, h % 50000, 1 + h % 255) for h in range(1, 40000, 7)], 10, 26)
    assert np.count_nonzero(table.words[1::2]) == 512           # half full, so every search ends
    for h in range(1, 7 * 512, 7):
        assert table.find(h) == (h % 50000, 1 + h % 255)
    assert table.find(2) is None
