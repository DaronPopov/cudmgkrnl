#!/usr/bin/env python3
"""Paired host-only measurement of ordinary versus diagnostic Runtime lock cost."""

import argparse
import json
from pathlib import Path
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--production", type=Path, default=Path("build/pass11-release/cudmgkrnl_lock_overhead_production"))
    parser.add_argument("--diagnostic", type=Path, default=Path("build/pass11-release/cudmgkrnl_lock_overhead_diagnostic"))
    parser.add_argument("--output", type=Path, default=Path("docs/kernel-api/diagnostics/results/pass14/lock-overhead.jsonl"))
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--calls", type=int, default=1000000)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as output:
        for repetition in range(args.repetitions):
            order = (("production", args.production), ("diagnostic", args.diagnostic))
            if repetition % 2:
                order = tuple(reversed(order))
            for variant, binary in order:
                result = subprocess.check_output([str(binary), str(args.calls)], text=True)
                record = json.loads(result)
                record["process_repetition"] = repetition + 1
                output.write(json.dumps(record, sort_keys=True) + "\n")
                output.flush()
                print(f"{variant} repetition {repetition + 1}: {record['median_ns_per_call']:.3f} ns/call", flush=True)


if __name__ == "__main__":
    main()
