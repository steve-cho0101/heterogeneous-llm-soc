"""Float weights: llama2.c's checkpoint format (run.c, memory_map_weights),
and the small random model used for long simulations."""

import dataclasses
import pathlib
import struct

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


@dataclasses.dataclass
class Config:
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    seq_len: int

    @property
    def head_size(self) -> int:
        return self.dim // self.n_heads


@dataclasses.dataclass
class Weights:
    cfg: Config
    token_embedding: np.ndarray   # (vocab, dim); also the classifier
    rms_att: np.ndarray           # (layer, dim)
    wq: np.ndarray                # (layer, dim, dim): rows are outputs
    wk: np.ndarray
    wv: np.ndarray
    wo: np.ndarray
    rms_ffn: np.ndarray           # (layer, dim)
    w1: np.ndarray                # (layer, hidden, dim)
    w2: np.ndarray                # (layer, dim, hidden)
    w3: np.ndarray                # (layer, hidden, dim)
    rms_final: np.ndarray         # (dim,)


HEADER = struct.Struct("<7i")


def load(path: pathlib.Path) -> Weights:
    data = path.read_bytes()
    fields = HEADER.unpack_from(data)
    cfg = Config(*fields)
    if cfg.vocab_size < 0:
        raise ValueError("unshared classifier weights are not supported")
    if cfg.n_kv_heads != cfg.n_heads:
        raise ValueError("grouped-query attention is not supported")
    f = np.frombuffer(data, dtype="<f4", offset=HEADER.size)
    d, h, L, v, hs = cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.vocab_size, cfg.head_size
    pos = 0

    def take(*shape):
        nonlocal pos
        n = int(np.prod(shape))
        a = f[pos:pos + n].reshape(shape)
        pos += n
        return a

    w = Weights(cfg=cfg, token_embedding=take(v, d), rms_att=take(L, d), wq=take(L, d, d),
                wk=take(L, d, d), wv=take(L, d, d), wo=take(L, d, d), rms_ffn=take(L, d),
                w1=take(L, h, d), w2=take(L, d, h), w3=take(L, h, d), rms_final=take(d))
    pos += cfg.seq_len * hs      # freq_cis_real and freq_cis_imag (unused, as in run.c)
    if pos != f.size:
        raise ValueError(f"{path}: {f.size - pos} floats left over")
    return w


def save(w: Weights, path: pathlib.Path) -> None:
    c = w.cfg
    parts = [HEADER.pack(c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.n_kv_heads, c.vocab_size, c.seq_len)]
    for a in (w.token_embedding, w.rms_att, w.wq, w.wk, w.wv, w.wo, w.rms_ffn, w.w1, w.w2, w.w3, w.rms_final):
        parts.append(np.ascontiguousarray(a, dtype="<f4").tobytes())
    parts.append(np.zeros(c.seq_len * c.head_size, dtype="<f4").tobytes())
    path.write_bytes(b"".join(parts))


# The small model: same structure, random weights. For long simulations and
# end-to-end tests that do not need meaningful text.
SMALL = Config(dim=64, hidden_dim=176, n_layers=2, n_heads=4, n_kv_heads=4, vocab_size=512, seq_len=64)


def random_model(cfg: Config = SMALL, seed: int = 0) -> Weights:
    r = np.random.default_rng(seed)
    d, h, L, v = cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.vocab_size

    def mat(*shape):            # rows are outputs: std 1/sqrt(fan_in) keeps activations O(1)
        return (r.standard_normal(shape) / np.sqrt(shape[-1])).astype(np.float32)

    return Weights(cfg=cfg, token_embedding=mat(v, d), rms_att=(1 + 0.1 * r.standard_normal((L, d))).astype(np.float32),
                   wq=mat(L, d, d), wk=mat(L, d, d), wv=mat(L, d, d), wo=mat(L, d, d),
                   rms_ffn=(1 + 0.1 * r.standard_normal((L, d))).astype(np.float32),
                   w1=mat(L, h, d), w2=mat(L, d, h), w3=mat(L, h, d),
                   rms_final=(1 + 0.1 * r.standard_normal(d)).astype(np.float32))


def get(name: str) -> Weights:
    """'stories15M' (downloaded by scripts/download.py) or 'small' (random, seed 0)."""
    if name == "small":
        return random_model()
    path = MODELS / f"{name}.bin"
    if not path.exists():
        raise SystemExit(f"{path} missing: run `make models`")
    return load(path)
