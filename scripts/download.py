#!/usr/bin/env python3
"""Download stories15M and its tokenizer (llama2.c) into models/.

    python3 scripts/download.py            # or: make models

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


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    out = pathlib.Path(__file__).resolve().parent.parent / "models"
    out.mkdir(exist_ok=True)
    bad = False
    for name, (url, want) in FILES.items():
        path = out / name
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
