#!/usr/bin/env python3
"""Download stories15M and its tokenizer (llama2.c) into models/, or the chat model.

    python3 scripts/download.py            # or: make models
    python3 scripts/download.py chat       # or: make chat-model CHAT=smollm2 (SmolLM2-135M-Instruct, 270 MB)
    python3 scripts/download.py chat-360m  # or: make chat-model (SmolLM2-360M-Instruct, 724 MB)
    python3 scripts/download.py text       # text for the tables of guesses (make draft, 33 MB)

Files are checked against pinned SHA-256 hashes; run.c is only used to check
the float reference (make ref-float-check).
"""

import hashlib
import pathlib
import sys
import urllib.request

LLAMA2C = "https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb"
FILES = {
    "stories15M.bin": ("https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin",
                       "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a"),
    "tokenizer.bin": (f"{LLAMA2C}/tokenizer.bin", "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361"),
    "run.c": (f"{LLAMA2C}/run.c", "9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd"),
}
SMOLLM2 = ("https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/"
           "12fd25f77366fa6b3b4b768ec3050bf629380bac")
CHAT_FILES = {
    "smollm2/model.safetensors": (f"{SMOLLM2}/model.safetensors",
                                  "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"),
    "smollm2/tokenizer.json": (f"{SMOLLM2}/tokenizer.json",
                               "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
}
SMOLLM2_360M = ("https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/"
                "a10cc1512eabd3dde888204e902eca88bddb4951")
CHAT_360M_FILES = {
    "smollm2-360m/model.safetensors": (f"{SMOLLM2_360M}/model.safetensors",
                                       "e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e"),
    "smollm2-360m/tokenizer.json": (f"{SMOLLM2_360M}/tokenizer.json",
                                    "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
}

TEXT_FILES = {
    "text/tinystories.txt": ("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
                             "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories-valid.txt",
                             "94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4"),
    "text/dolly.jsonl": ("https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/"
                         "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
                         "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"),
}


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    out = pathlib.Path(__file__).resolve().parent.parent / "models"
    out.mkdir(exist_ok=True)
    bad = False
    for name, (url, want) in {"chat": CHAT_FILES, "chat-360m": CHAT_360M_FILES,
                              "text": TEXT_FILES}.get("".join(sys.argv[1:]), FILES).items():
        path = out / name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            print(f"downloading {name}")
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(path)
        got = sha256(path)
        if want is None:
            print(f"{name}: sha256 {got} (not pinned)")
        elif got != want:
            print(f"{name}: sha256 {got}, expected {want}")
            bad = True
        else:
            print(f"{name}: ok")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
