"""llama2.c's tokenizer (run.c: encode, decode): sentencepiece BPE by scores,
with byte fallback."""

import pathlib
import struct

BOS = 1


class Tokenizer:
    def __init__(self, path: pathlib.Path, vocab_size: int = 32000):
        data = path.read_bytes()
        (self.max_token_length,) = struct.unpack_from("<i", data, 0)
        off = 4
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
