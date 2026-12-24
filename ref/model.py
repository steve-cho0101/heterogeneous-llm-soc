"""Float weights: llama2.c's checkpoint format (run.c, memory_map_weights),
SmolLM2-Instruct, 135M and 360M (safetensors), and the small random models used for long
simulations."""

import dataclasses
import json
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
    rope_theta: float = 10000.0
    stop: tuple = (1,)            # tokens that end generation (stories15M: BOS)

    @property
    def head_size(self) -> int:
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:      # grouped-query attention: n_heads / n_kv_heads heads share a K and V
        return self.n_kv_heads * self.head_size

    def kv_head(self, h: int) -> int:
        return h * self.n_kv_heads // self.n_heads


@dataclasses.dataclass
class Weights:
    cfg: Config
    token_embedding: np.ndarray   # (vocab, dim); also the classifier
    rms_att: np.ndarray           # (layer, dim)
    wq: np.ndarray                # (layer, dim, dim): rows are outputs
    wk: np.ndarray                # (layer, kv_dim, dim)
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


CHAT_MODELS = {"smollm2": "SmolLM2-135M-Instruct", "smollm2-360m": "SmolLM2-360M-Instruct"}


def from_smollm2(path: pathlib.Path, seq_len: int = 512) -> Weights:
    """SmolLM2-Instruct, 135M or 360M (sizes from the file). Its RoPE rotates elements (j, j + hs/2) of a head;
    ours rotates (2j, 2j + 1), so the rows of Wq and Wk are reordered."""
    raw = np.memmap(path, np.uint8, "r")
    (n,) = struct.unpack("<Q", raw[:8].tobytes())
    head = json.loads(raw[8:8 + n].tobytes())
    vocab, dim = head["model.embed_tokens.weight"]["shape"]
    layer0 = "model.layers.0."
    c = Config(dim=dim, hidden_dim=head[layer0 + "mlp.gate_proj.weight"]["shape"][0],
               n_layers=sum(k.endswith("mlp.gate_proj.weight") for k in head), n_heads=dim // 64,
               n_kv_heads=head[layer0 + "self_attn.k_proj.weight"]["shape"][0] // 64, vocab_size=vocab, seq_len=seq_len, rope_theta=100000.0, stop=(0, 1, 2))      # endoftext, im_start, im_end
    hs = c.head_size

    def get(name):
        t = head[name + ".weight"]
        assert t["dtype"] == "BF16", t                # the upper half of a float32
        a, b = t["data_offsets"]
        half = np.frombuffer(raw[8 + n + a:8 + n + b].tobytes(), "<u2")
        return (half.astype(np.uint32) << 16).view(np.float32).reshape(t["shape"])

    def layers(name):
        return np.stack([get(f"model.layers.{l}.{name}") for l in range(c.n_layers)])

    def pairs(w):
        order = np.arange(hs).reshape(2, hs // 2).T.ravel()               # 0, hs/2, 1, hs/2 + 1, ...
        return w.reshape(c.n_layers, -1, hs, c.dim)[:, :, order].reshape(w.shape)

    w = Weights(cfg=c, token_embedding=get("model.embed_tokens"), rms_att=layers("input_layernorm"),
                wq=pairs(layers("self_attn.q_proj")), wk=pairs(layers("self_attn.k_proj")),
                wv=layers("self_attn.v_proj"), wo=layers("self_attn.o_proj"),
                rms_ffn=layers("post_attention_layernorm"), w1=layers("mlp.gate_proj"),
                w2=layers("mlp.down_proj"), w3=layers("mlp.up_proj"), rms_final=get("model.norm"))
    assert w.wk.shape == (c.n_layers, c.kv_dim, c.dim) and w.w2.shape == (c.n_layers, c.dim, c.hidden_dim)
    return w


# The small model: same structure, random weights. For long simulations and
# end-to-end tests that do not need meaningful text.
SMALL = Config(dim=64, hidden_dim=176, n_layers=2, n_heads=4, n_kv_heads=4, vocab_size=512, seq_len=64)
# The chat model's structure: shared K/V heads, and a hidden size over the units' 1024 elements
SMALL_CHAT = Config(dim=96, hidden_dim=1152, n_layers=2, n_heads=6, n_kv_heads=2, vocab_size=512, seq_len=64,
                    rope_theta=100000.0)
# ... and the 360M one's: 15 heads share 5, and W2 in 4 blocks
SMALL_CHAT4 = Config(dim=240, hidden_dim=2560, n_layers=2, n_heads=15, n_kv_heads=5, vocab_size=512, seq_len=64,
                     rope_theta=100000.0)


def random_model(cfg: Config = SMALL, seed: int = 0) -> Weights:
    r = np.random.default_rng(seed)
    d, h, L, v, kv = cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.vocab_size, cfg.kv_dim

    def mat(*shape):            # rows are outputs: std 1/sqrt(fan_in) keeps activations O(1)
        return (r.standard_normal(shape) / np.sqrt(shape[-1])).astype(np.float32)

    return Weights(cfg=cfg, token_embedding=mat(v, d), rms_att=(1 + 0.1 * r.standard_normal((L, d))).astype(np.float32),
                   wq=mat(L, d, d), wk=mat(L, kv, d), wv=mat(L, kv, d), wo=mat(L, d, d),
                   rms_ffn=(1 + 0.1 * r.standard_normal((L, d))).astype(np.float32),
                   w1=mat(L, h, d), w2=mat(L, d, h), w3=mat(L, h, d),
                   rms_final=(1 + 0.1 * r.standard_normal(d)).astype(np.float32))


def get(name: str) -> Weights:
    """'stories15M' or a chat model (downloaded by scripts/download.py), or 'small',
    'small_chat' or 'small_chat4' (random, seed 0)."""
    if name == "small":
        return random_model()
    if name == "small_chat":
        return random_model(SMALL_CHAT)
    if name == "small_chat4":
        return random_model(SMALL_CHAT4)
    if name in CHAT_MODELS:
        path = MODELS / name / "model.safetensors"
        if not path.exists():
            raise SystemExit(f"{path} missing: run `make chat-model CHAT={name}`")
        return from_smollm2(path)
    path = MODELS / f"{name}.bin"
    if not path.exists():
        raise SystemExit(f"{path} missing: run `make models`")
    return load(path)
