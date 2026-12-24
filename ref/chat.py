"""Chat with SmolLM2-Instruct (135M or 360M) in the fixed-point model (or float).

    python3 -m ref.chat                              # or: make ref-chat
    python3 -m ref.chat --ask "What is the capital of France?" --mode float

Greedy decoding. The conversation stays in the KV cache, up to 512 tokens.
"""

import argparse
import sys

import numpy as np

from . import model as M
from .run import make
from .tokenizer import BpeTokenizer

SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"    # the model's default
# For make chat: with the default, the models (360M above all) often refuse easy questions
BRIEF = "Answer the question directly and briefly."


def turn(tok: BpeTokenizer, text: str, first: bool = True, system: str = SYSTEM) -> list[int]:
    """The tokens of a user's message, up to where the model answers. After the
    first turn they also close the previous answer."""
    start, end = tok.special["<|im_start|>"], tok.special["<|im_end|>"]

    def message(role, body):
        return [start, *tok.encode(f"{role}\n{body}"), end, *tok.encode("\n")]

    before = message("system", system) if first else [end, *tok.encode("\n")]
    return before + message("user", text) + [start, *tok.encode("assistant\n")]


class Chat:
    def __init__(self, net, tok: BpeTokenizer, system: str = SYSTEM):
        self.net, self.tok, self.system, self.pos = net, tok, system, 0

    def ask(self, text: str, limit: int = 200, on_token=None) -> list[int]:
        """The answer's tokens, without the stop token."""
        ids = turn(self.tok, text, self.pos == 0, self.system)
        room = self.net.cfg.seq_len - self.pos - len(ids)
        if room < 1:
            raise ValueError("the conversation is full")
        logits = None
        for t in ids:
            logits = self._forward(t)
        out = []
        while True:
            t = int(np.argmax(logits))
            if t in self.net.cfg.stop:
                break
            out.append(t)
            if on_token:
                on_token(t)
            if len(out) >= min(limit, room):
                self._forward(t) if self.pos < self.net.cfg.seq_len else None
                break
            logits = self._forward(t)
        return out

    def _forward(self, t):
        logits = self.net.forward(t, self.pos)
        self.pos += 1
        return logits


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["float", "fixed"], default="fixed")
    p.add_argument("--ask", help="one question, then exit")
    p.add_argument("--system", default=BRIEF)
    p.add_argument("--model", choices=list(M.CHAT_MODELS), default="smollm2-360m")
    p.add_argument("--limit", type=int, default=200, help="tokens per answer")
    a = p.parse_args()
    net = make(a.mode, M.get(a.model))
    tok = BpeTokenizer(M.MODELS / a.model / "tokenizer.json")
    chat = Chat(net, tok, a.system)

    def show(t):
        sys.stdout.buffer.write(tok.decode(0, t))
        sys.stdout.flush()

    if a.ask:
        chat.ask(a.ask, a.limit, show)
        print()
        return
    print(f"{M.CHAT_MODELS[a.model]}, {a.mode} point. An empty line ends.")
    while True:
        try:
            text = input("\n> ").strip()
        except EOFError:
            text = ""
        if not text:
            return
        try:
            chat.ask(text, a.limit, show)
        except ValueError as e:
            print(f"({e}; starting a new one)")
            chat = Chat(net, tok, a.system)
            chat.ask(text, a.limit, show)
        print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
