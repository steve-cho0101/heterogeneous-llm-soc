#!/usr/bin/env python3
"""Chat with SmolLM2-Instruct, 135M or 360M, on the simulated SoC (make chat).

    python3 scripts/chat.py <simulator> <llm_demo.hex> <tokens per answer> <smollm2 | smollm2-360m>

One simulation runs for the whole conversation: each message is written into
the SoC's memory (tb/soc_tb.sv, +CHAT), and the earlier ones stay in its KV
cache. After every answer the Python reference is given the same message, and
the tokens are compared. $PROMPT: ask that and exit.
"""

import os
import re
import sys
import time

from demo import CLOCK, ROOT, guesses, sim_lines, style
from ref import export, model as M
from ref.chat import BRIEF, Chat, turn
from ref.fixed_model import FixedModel
from ref.tokenizer import BpeTokenizer

TTY = sys.stdout.isatty()


class SimChat:
    def __init__(self, sim, hexf, image, tok, seq_len):
        self.tok, self.seq_len = tok, seq_len
        self.at = 0                     # tokens in the KV cache
        self.unfed = []                 # an answer's last token, if the limit cut it
        r, w = os.pipe()
        self.stdin = os.fdopen(w, "w")
        self.lines = sim_lines([sim, f"+HEX={hexf}", f"+IMAGE={image}", "+CHAT", "+MAX_CYCLES=100000000000"], stdin=r)
        self.log = []
        self.marks = self._until_asked(lambda toks, pos: None)[1]
        os.close(r)

    def _until_asked(self, progress):
        """Tokens printed and marks (position, cycle, counters) up to the next request for a message."""
        text, marks = "", []
        for line in self.lines:
            self.log = self.log[-5:] + [line]
            before, mark, rest = line.partition("MARK ")
            if not mark:
                if re.fullmatch(r"[T\d, ]+", line):
                    text += line
                continue
            text += before
            f = rest.split()
            marks.append((int(f[0]), int(f[1]), {k: int(v) for k, v in (x.split("=") for x in f[2:])}))
            toks = [int(t) for t in text.replace("T ", ",").split(",") if t.strip()]
            progress(toks, marks[-1][0])
            if marks[-1][0] == -2:
                return toks, marks
        raise RuntimeError("the simulation stopped:\n" + "\n".join(self.log))

    def ask(self, text, limit, on_token, on_read):
        """The answer's tokens and the marks; None if the conversation is full."""
        new = self.unfed + turn(self.tok, text, first=self.at == 0, system=BRIEF)
        n = self.at + len(new)
        if n >= self.seq_len:
            return None
        steps = min(self.seq_len, n - 1 + limit)
        # The program prints every token after the first one of a message (the very first too)
        echo = len(new) - (self.at > 0)
        shown = 0

        def progress(toks, pos):
            nonlocal shown
            if pos >= 0 and len(toks) <= echo:
                on_read(pos - self.at, len(new))
            for t in toks[echo + shown:]:
                on_token(t)
                shown += 1

        self.stdin.write(f"{n} {steps} {self.at} {' '.join(map(str, new))}\n")
        self.stdin.flush()
        toks, marks = self._until_asked(progress)
        assert toks[:echo] == new[self.at > 0:], "the program read other tokens"
        out = toks[echo:]
        cut = n - 1 + len(out) == steps
        self.at = n + len(out) - cut    # a cut answer's last token has not been through the model
        self.unfed = out[-1:] if cut else []
        return out, marks

    def close(self):
        self.stdin.close()
        for _ in self.lines:
            pass


def main():
    if len(sys.argv) != 5 or sys.argv[4] not in M.CHAT_MODELS:
        sys.exit(__doc__)
    sim, hexf, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
    model = sys.argv[4]
    image = ROOT / f"build/llm/{model}_chat.img"
    once = os.environ.get("PROMPT")
    weights = M.get(model)        # (exits if it is not downloaded)
    print(f"Loading {M.CHAT_MODELS[model]} ...", flush=True)
    qm = export.quantize(weights)
    del weights
    data = export.build(qm, [], 0, chat=True, table=guesses(model))
    image.parent.mkdir(parents=True, exist_ok=True)
    if not image.exists() or image.read_bytes() != data:
        image.write_bytes(data)
    del data
    tok = BpeTokenizer(M.MODELS / model / "tokenizer.json")

    def start():
        return SimChat(sim, hexf, image, tok, qm.cfg.seq_len), Chat(FixedModel(qm), tok, BRIEF)

    chat, ref = start()
    if not once:
        print(f"Chatting with the simulated SoC: a few seconds per word, up to {limit} tokens per answer.")
        print("Your first message takes longer: it comes with about 20 tokens of introduction. An empty line ends.")
    ok = True
    while True:
        try:
            text = once or input("\n> ").strip()
        except EOFError:
            text = ""
        if not text:
            break

        def on_read(i, n):
            if TTY:
                print("\r" + style("2", f"reading {i}/{n} tokens"), end="", flush=True)

        started = False

        def on_token(t):
            nonlocal started
            if not started and TTY:
                print("\r\033[K", end="")
            started = True
            sys.stdout.flush()
            sys.stdout.buffer.write(tok.decode(0, t))
            sys.stdout.buffer.flush()

        t0 = time.time()
        got = chat.ask(text, limit, on_token, on_read)
        if got is None:
            if chat.at == 0:
                print("(that message is too long)")
            else:
                print("(the conversation is full: starting a new one)")
                chat.close()
                chat, ref = start()
            if once:
                sys.exit(1)
            continue
        out, marks = got
        wall = time.time() - t0
        same = ref.ask(text, limit) == out
        ok &= same
        hashes = [m for m in marks if m[0] < -2]            # one per pass: its logits are done
        first = hashes[0][1] - marks[0][1]
        # Tokens of the passes after the first (the stop token too; a pass has several if guesses were right)
        n = len(out) + (chat.unfed == []) - (hashes[1][0] - hashes[0][0]) if len(hashes) > 1 else 0
        each = (hashes[-1][1] - hashes[0][1]) / n if n else first
        print("\n" + style("2" if same else "31",
              ("matches the reference" if same else "MISMATCH with the reference") +
              f" | at {CLOCK / 1e6:.0f} MHz: first token {first / CLOCK * 1e3:.0f} ms, {CLOCK / each:.0f} tokens/s"
              f" | here: {wall:.0f} s"))
        if once:
            break
    chat.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
