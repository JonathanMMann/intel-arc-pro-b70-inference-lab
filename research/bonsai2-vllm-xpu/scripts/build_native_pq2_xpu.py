#!/usr/bin/env python3
"""Build the out-of-tree PQ2_0 XPU extension without installing it."""

from pathlib import Path

from torch.utils.cpp_extension import load


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "bonsai_vllm" / "native" / "pq2_linear_xpu.cpp"
BUILD = ROOT / "bonsai_vllm" / "native" / "build" / "bonsai_pq2_xpu"


def main() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    load(
        name="bonsai_pq2_xpu",
        sources=[str(SOURCE)],
        build_directory=str(BUILD),
        extra_cflags=["-fsycl", "-O3"],
        extra_ldflags=["-fsycl"],
        is_python_module=False,
        verbose=True,
    )
    library = BUILD / "bonsai_pq2_xpu.so"
    if not library.is_file():
        raise RuntimeError(f"native extension build did not produce {library}")
    print(library)


if __name__ == "__main__":
    main()
