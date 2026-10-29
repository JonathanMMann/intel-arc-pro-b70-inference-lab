#!/usr/bin/env python3
"""Handle a partial final MTP group at the exact context boundary.

Target: vLLM 0.27.2rc1.dev77+gac7509e2b
Use --check to verify compatibility without modifying anything.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

EXPECTED_VERSION = "0.27.2rc1.dev77+gac7509e2b"
MARKER = "B70_SAFE_MTP_PARTIAL_FINAL_GROUP"

OLD = '''        if num_prefills == 0 and num_decodes == 0:
            spec_token_size = min(
                num_spec_decodes * (self.num_spec + 1),
                query_start_loc_cpu[-1].item(),
            )
            spec_token_indx = torch.arange(
                spec_token_size,
                dtype=torch.int32,
                device=query_start_loc.device,
            )
            non_spec_token_indx = torch.empty(
                0, dtype=torch.int32, device=query_start_loc.device
            )
            # Filter by spec_sequence_masks to exclude padded sequences
            spec_state_indices_tensor = block_table_tensor[
                spec_sequence_masks_cpu, : self.num_spec + 1
            ]
            non_spec_state_indices_tensor = None
            # Padded sequences are always at the back, so the first
            # num_spec_decodes + 1 entries of query_start_loc already
            # contain the correct cumulative token counts.
            spec_query_start_loc = query_start_loc[: num_spec_decodes + 1]
            non_spec_query_start_loc = None
            non_spec_query_start_loc_cpu = None
        else:
'''

NEW = f'''        if num_prefills == 0 and num_decodes == 0:
            expected_spec_token_size = num_spec_decodes * (self.num_spec + 1)
            actual_spec_token_size = query_start_loc_cpu[-1].item()
            if actual_spec_token_size < expected_spec_token_size:
                # {MARKER}
                # Process an incomplete boundary group through the existing
                # stateful non-speculative prefill path.
                spec_sequence_masks = None
                spec_sequence_masks_cpu = None
                num_prefills = num_spec_decodes
                num_prefill_tokens = actual_spec_token_size
                num_spec_decodes = 0
                num_spec_decode_tokens = 0
                spec_token_indx = None
                non_spec_token_indx = None
                spec_state_indices_tensor = None
                non_spec_state_indices_tensor = block_table_tensor[:, 0]
                spec_query_start_loc = None
                non_spec_query_start_loc = query_start_loc
                non_spec_query_start_loc_cpu = query_start_loc_cpu
                num_accepted_tokens = None
            else:
                spec_token_indx = torch.arange(
                    expected_spec_token_size,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                non_spec_token_indx = torch.empty(
                    0, dtype=torch.int32, device=query_start_loc.device
                )
                # Filter by spec_sequence_masks to exclude padded sequences
                spec_state_indices_tensor = block_table_tensor[
                    spec_sequence_masks_cpu, : self.num_spec + 1
                ]
                non_spec_state_indices_tensor = None
                # Padded sequences are always at the back, so the first
                # num_spec_decodes + 1 entries contain cumulative counts.
                spec_query_start_loc = query_start_loc[: num_spec_decodes + 1]
                non_spec_query_start_loc = None
                non_spec_query_start_loc_cpu = None
        else:
'''

OLD_FINALIZE = '''        assert num_accepted_tokens is not None
        num_accepted_tokens = num_accepted_tokens[spec_sequence_masks_cpu]
'''

NEW_FINALIZE = '''        if spec_sequence_masks_cpu is not None:
            assert num_accepted_tokens is not None
            num_accepted_tokens = num_accepted_tokens[spec_sequence_masks_cpu]
'''


def atomic_write(path: Path, text: str) -> None:
    mode = path.stat().st_mode
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    os.chmod(temporary, mode)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    try:
        installed = version("vllm")
    except PackageNotFoundError as exc:
        raise SystemExit("vLLM is not installed") from exc
    if installed != EXPECTED_VERSION and installed != f"{EXPECTED_VERSION}.xpu":
        raise SystemExit(
            f"Refusing to patch vLLM {installed}; expected {EXPECTED_VERSION} or {EXPECTED_VERSION}.xpu"
        )

    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("Cannot locate the vLLM package")
    root = Path(next(iter(spec.submodule_search_locations)))
    path = root / "v1/attention/backends/gdn_attn.py"
    if not path.is_file():
        raise SystemExit(f"Target file not found: {path}")

    source = path.read_text(encoding="utf-8")
    if MARKER in source:
        print(f"Already patched: {path}")
        return
    if source.count(OLD) != 1 or source.count(OLD_FINALIZE) != 1:
        raise SystemExit("Expected GDN source blocks were not found exactly once")

    patched = source.replace(OLD, NEW, 1).replace(OLD_FINALIZE, NEW_FINALIZE, 1)
    compile(patched, str(path), "exec")

    if args.check:
        print(f"Compatible; would patch: {path}")
        return
    atomic_write(path, patched)
    print(f"Patched: {path}")


if __name__ == "__main__":
    main()
