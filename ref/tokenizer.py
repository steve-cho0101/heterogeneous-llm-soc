"""llama2.c's tokenizer (run.c: encode, decode): sentencepiece BPE by scores,
with byte fallback. And SmolLM2's: GPT-2 style byte-level BPE by merge rank."""

import json
import pathlib
import struct
import unicodedata

BOS = 1


class Tokenizer:
    def __init__(self, path: pathlib.Path, vocab_size: int = 32000):
        data = path.read_bytes()
        off = 4                                     # after the longest token's length
        self.vocab: list[bytes] = []
        self.scores: list[float] = []
        for _ in range(vocab_size):
            score, n = struct.unpack_from("<fi", data, off)
            off += 8
            self.vocab.append(data[off:off + n])
            off += n
            self.scores.append(score)
        self.lookup = {}
        for i, piece in enumerate(self.vocab):      # first id wins, as with bsearch on unique strings
            self.lookup.setdefault(piece, i)

    def encode(self, text: str, bos: bool = True) -> list[int]:
        tokens = [BOS] if bos else []
        raw = text.encode("utf-8")
        if raw:
            tokens.append(self.lookup[b" "])
        # one token per UTF-8 code point, or its bytes (+3) if it has none
        i = 0
        while i < len(raw):
            j = i + 1
            while j < len(raw) and (raw[j] & 0xC0) == 0x80 and j - i < 4:
                j += 1
            cp = raw[i:j]
            if cp in self.lookup:
                tokens.append(self.lookup[cp])
            else:
                tokens.extend(b + 3 for b in cp)
            i = j
        # merge the best-scoring adjacent pair until none merges (BOS included, as in run.c)
        while True:
            best, best_i, best_id = -1e10, -1, -1
            for k in range(len(tokens) - 1):
                tid = self.lookup.get(self.vocab[tokens[k]] + self.vocab[tokens[k + 1]], -1)
                if tid != -1 and self.scores[tid] > best:
                    best, best_i, best_id = self.scores[tid], k, tid
            if best_i == -1:
                break
            tokens[best_i:best_i + 2] = [best_id]
        return tokens

    def decode(self, prev: int, token: int) -> bytes:
        piece = self.vocab[token]
        if prev == BOS and piece.startswith(b" "):
            piece = piece[1:]
        if len(piece) == 6 and piece.startswith(b"<0x") and piece.endswith(b">"):
            return bytes([int(piece[3:5], 16)])
        return piece


class BpeTokenizer:
    """tokenizer.json of SmolLM2: single digits, GPT-2's word split, byte-level BPE."""

    def __init__(self, path: pathlib.Path):
        t = json.loads(path.read_text(encoding="utf-8"))
        self.special = {a["content"]: a["id"] for a in t["added_tokens"]}
        self.vocab = t["model"]["vocab"]
        merges = (m.split(" ") if isinstance(m, str) else m for m in t["model"]["merges"])
        self.rank = {tuple(m): i for i, m in enumerate(merges)}
        # GPT-2's printable stand-in for each byte
        keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
        rest = [b for b in range(256) if b not in keep]
        self.char = {**{b: chr(b) for b in keep}, **{b: chr(256 + i) for i, b in enumerate(rest)}}
        byte = {c: b for b, c in self.char.items()}
        self.pieces = {i: bytes(byte[c] for c in p) for p, i in self.vocab.items() if i not in self.special.values()}
        self.pieces.update({i: s.encode() for s, i in self.special.items()})

    @staticmethod
    def words(text: str) -> list[str]:
        """The split before BPE: digits alone, then GPT-2's pattern,
        's|'t|'re|'ve|'m|'ll|'d| ?letters| ?other|spaces (the last one joins the next word)."""
        def kind(c):
            cat = unicodedata.category(c)[0]
            return "S" if c.isspace() and not "\x1c" <= c <= "\x1f" else cat if cat in "LN" else "O"

        out, i, n = [], 0, len(text)
        while i < n:
            for s in ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d"):
                if text.startswith(s, i):
                    j = i + len(s)
                    break
            else:
                j = i + (text[i] == " " and i + 1 < n and kind(text[i + 1]) in "LO")
                k = kind(text[j])
                if k == "N":
                    j += 1
                else:
                    while j < n and kind(text[j]) == k:
                        j += 1
                    if k == "S" and j < n and kind(text[j]) != "N" and j - i > 1:
                        j -= 1
            out.append(text[i:j])
            i = j
        return out

    def encode(self, text: str) -> list[int]:
        """Plain text: a special token's name in it is not special."""
        out = []
        for word in self.words(text):
            w = [self.char[b] for b in word.encode("utf-8")]
            while len(w) > 1:
                r, i = min((self.rank.get(p, 1 << 30), i) for i, p in enumerate(zip(w, w[1:])))
                if r == 1 << 30:
                    break
                w[i:i + 2] = [w[i] + w[i + 1]]
            out += [self.vocab[p] for p in w if p in self.vocab]    # a few control bytes have no token
        return out

    def decode(self, prev: int, token: int) -> bytes:
        return self.pieces[token]
