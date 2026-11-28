#!/usr/bin/env python3
"""Verify that this Python process sees a real ROCm/HIP GPU.

Run inside the challenge container on an AMD GPU host. This does not
substitute for measuring peak VRAM with amd-smi during indexing and queries.
"""
from __future__ import annotations

import sys


def main() -> int:
    try:
        import torch
    except Exception as exc:
        print(f"PyTorch import failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"PyTorch: {torch.__version__}")
    print(f"HIP: {torch.version.hip}")
    if not torch.version.hip:
        print("ERROR: this is not a ROCm/HIP PyTorch build", file=sys.stderr)
        return 3
    if not torch.cuda.is_available():
        print("ERROR: torch cannot see an AMD GPU", file=sys.stderr)
        return 4

    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        total_gib = props.total_memory / (1024 ** 3)
        print(f"GPU {index}: {props.name}")
        print(f"Total device memory: {total_gib:.2f} GiB")
        print(f"Current allocated: {torch.cuda.memory_allocated(index) / (1024 ** 3):.3f} GiB")
        print(f"Current reserved: {torch.cuda.memory_reserved(index) / (1024 ** 3):.3f} GiB")
    print("ROCm GPU visibility: PASS")
    print("Note: monitor peak used VRAM with amd-smi while the model is running.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
