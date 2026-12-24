"""The model program (sw/llm), built natively, against the Python reference:
same tokens and the same hash of the logits, with and without them at prompt
positions."""

import pathlib
import subprocess

import pytest

from ref import export
from ref import model as M
from ref.quantize import quantize

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "llm" / "test"


@pytest.fixture(scope="module")
def host():
    OUT.mkdir(parents=True, exist_ok=True)
    exe = OUT / "host"
    src = [ROOT / "sw/llm" / f for f in ("host.c", "model.c", "ops.c")]
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(exe), *map(str, src)], check=True)
    return exe


def run(host, name, qm, prompt, steps, modes=(False, True)):
    img = OUT / f"{name}.img"
    for all_logits in modes:
        img.write_bytes(export.build(qm, prompt, steps, all_logits))
        out = subprocess.run([str(host), str(img)], capture_output=True, text=True, check=True).stdout
        assert out == export.expected(qm, prompt, steps, all_logits)


def test_small(host):
    from tests.test_ref import SMALL_PROMPT
    run(host, "small", quantize(M.get("small")), SMALL_PROMPT, 64)


def test_small_chat(host):
    from tests.test_ref import SMALL_PROMPT
    run(host, "small_chat", quantize(M.get("small_chat")), SMALL_PROMPT, 64)


def test_small_chat4(host):
    from tests.test_ref import SMALL_PROMPT
    run(host, "small_chat4", quantize(M.get("small_chat4")), SMALL_PROMPT, 64)


@pytest.mark.skipif(not (M.MODELS / "stories15M.bin").exists(), reason="run `make models`")
def test_stories15M(host):
    from ref.tokenizer import Tokenizer
    tok = Tokenizer(M.MODELS / "tokenizer.bin")
    run(host, "stories", quantize(M.get("stories15M")), tok.encode("Lily wanted a red ball"), 80)


@pytest.mark.skipif(not (M.MODELS / "smollm2/model.safetensors").exists(), reason="run `make chat-model`")
def test_chat(host):
    from tests.test_ref import CHAT_PROMPT
    run(host, "smollm2", quantize(M.get("smollm2")), CHAT_PROMPT, 60, modes=(False,))


@pytest.mark.skipif(not (M.MODELS / "smollm2-360m/model.safetensors").exists(), reason="run `make chat-model CHAT=smollm2-360m`")
def test_chat_360m(host):
    from tests.test_ref import CHAT_PROMPT
    run(host, "smollm2-360m", quantize(M.get("smollm2-360m")), CHAT_PROMPT, 50, modes=(False,))
