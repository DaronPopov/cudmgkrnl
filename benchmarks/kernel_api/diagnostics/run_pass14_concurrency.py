#!/usr/bin/env python3
"""Run fixed/adaptive multi-caller diagnostics in separate, order-rotated processes."""

import argparse
import json
import os
from pathlib import Path
import subprocess

CASES = (("waiters", 1), ("waiters", 2), ("waiters", 4),
         ("status", 1), ("submit", 1), ("drain", 1))
POLICIES = ("fixed", "adaptive")


def environment() -> dict:
    result = {"load_average_1_5_15": os.getloadavg()}
    try:
        result["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,clocks.current.sm,clocks.current.memory",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        result["gpu"] = "unavailable"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=Path("build/pass11-release/cudmgkrnl_kernel_api_concurrency_benchmark"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/kernel-api/diagnostics/results/pass14/matrix"))
    parser.add_argument("--process-repetitions", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=12)
    args = parser.parse_args()
    if not args.binary.is_file(): raise SystemExit(f"benchmark not found: {args.binary}")
    if args.process_repetitions < 2: raise SystemExit("at least two process repetitions are required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "manifest.jsonl").open("w") as manifest:
        for case_index, (scenario, waiters) in enumerate(CASES):
            for repetition in range(args.process_repetitions):
                shift = (case_index + repetition) % len(POLICIES)
                order = POLICIES[shift:] + POLICIES[:shift]
                for policy in order:
                    stem = f"p{repetition+1}-{scenario}-w{waiters}-{policy}"
                    output = args.output_dir / f"{stem}.json"
                    command = [str(args.binary), "--policy", policy, "--scenario", scenario,
                               "--waiters", str(waiters), "--iterations", str(args.iterations),
                               "--output", str(output)]
                    manifest.write(json.dumps({"scenario": scenario, "waiters": waiters,
                                               "process_repetition": repetition + 1,
                                               "policy_order": order, "policy": policy,
                                               "environment_before_run": environment(),
                                               "output": str(output)}) + "\n")
                    manifest.flush()
                    print(f"RUN {stem}", flush=True)
                    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    print(f"Completed {len(CASES)*len(POLICIES)*args.process_repetitions} concurrency runs")


if __name__ == "__main__": main()
