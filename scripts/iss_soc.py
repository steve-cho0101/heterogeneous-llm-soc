#!/usr/bin/env python3
"""The core's reference model (core/scripts/iss.py) with the SoC's memory.

    python3 scripts/iss_soc.py build/sw/uncached.hex > build/iss/uncached.trace

iss.py models 64 KiB at address 0. Here every 32-bit address is memory and
reads 0 until written, as in tb/axi_mem.sv; TOHOST still ends the program.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "core" / "scripts"))
import iss  # noqa: E402


class SocMachine(iss.Machine):
    def __init__(self, image: list[int]):
        super().__init__(image)
        self.far: dict[int, int] = {}          # bytes outside the first 64 KiB

    def load(self, addr: int, size: int) -> int:
        if addr + size <= iss.RAM_BYTES:
            return super().load(addr, size)
        return sum(self.far.get(addr + i, 0) << (8 * i) for i in range(size))

    def store(self, addr: int, size: int, value: int) -> None:
        if addr == iss.TOHOST_ADDR or addr + size <= iss.RAM_BYTES:
            return super().store(addr, size, value)
        for i in range(size):
            self.far[addr + i] = (value >> (8 * i)) & 0xFF


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: iss_soc.py <program.hex>")
    image = [int(w, 16) for w in open(sys.argv[1]).read().split()]
    m = SocMachine(image)
    out = sys.stdout
    try:
        for _ in range(10_000_000):
            out.write(m.step() + "\n")
        sys.exit("iss_soc.py: instruction limit reached")
    except iss.Halt as h:
        sys.stderr.write(f"exit code {h.code}\n")
        sys.exit(0 if h.code == 0 else 1)


if __name__ == "__main__":
    main()
