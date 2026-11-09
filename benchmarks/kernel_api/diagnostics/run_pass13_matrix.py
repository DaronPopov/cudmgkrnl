#!/usr/bin/env python3
"""Run the PASS 13 fixed/adaptive Release comparison in rotated processes."""

import argparse
import json
import os
from pathlib import Path
import subprocess


POLICIES = ("fixed", "adaptive")
CASES = (
    ("minimal-d1", dict(body="minimal", n=1, depth=1, ctas=1,
                         iterations=100, warmup=10, repetitions=5)),
    ("minimal-d8", dict(body="minimal", n=1, depth=8, ctas=1,
                         iterations=100, warmup=10, repetitions=5)),
    ("arithmetic-d8", dict(body="arithmetic", n=4096, depth=8, ctas=1,
                            iterations=100, warmup=10, repetitions=5)),
    ("memory-d8", dict(body="memory", n=1048576, depth=8, ctas=1,
                        iterations=20, warmup=4, repetitions=5)),
    ("multi-buffer-d8", dict(body="multi8", n=4096, depth=8, ctas=1,
                              iterations=100, warmup=10, repetitions=5)),
    ("sustained-d8", dict(body="minimal", n=1, depth=8, ctas=1,
                           iterations=2000, warmup=20, repetitions=3)),
    ("idle-gap-d1", dict(body="minimal", n=1, depth=1, ctas=1,
                          iterations=100, warmup=10, repetitions=5,
                          idle_gap_us=1000)),
    ("contended-status-d1", dict(body="minimal", n=1, depth=1, ctas=1,
                                  iterations=100, warmup=10, repetitions=5,
                                  contention="on")),
)


def environment_snapshot() -> dict:
    snapshot = {"load_average_1_5_15": os.getloadavg()}
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,clocks.current.sm,clocks.current.memory",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL)
        snapshot["gpu"] = output.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        snapshot["gpu"] = "unavailable"
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path,
                        default=Path("build/pass11-release/cudmgkrnl_kernel_api_attribution_benchmark"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("docs/kernel-api/diagnostics/results/pass13/matrix"))
    parser.add_argument("--process-repetitions", type=int, default=3)
    args = parser.parse_args()
    if not args.binary.is_file():
        raise SystemExit(f"benchmark executable not found: {args.binary}")
    if args.process_repetitions < 2:
        raise SystemExit("at least two independent process repetitions are required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "manifest.jsonl").open("w") as manifest:
        for case_index, (name, configuration) in enumerate(CASES):
            for process_rep in range(args.process_repetitions):
                shift = (case_index + process_rep) % len(POLICIES)
                order = POLICIES[shift:] + POLICIES[:shift]
                for policy in order:
                    output = args.output_dir / f"p{process_rep + 1}-{name}-{policy}.json"
                    command = [str(args.binary), "--mode", "resident", "--wait", policy,
                               "--diagnostics", "off", "--trace", "off",
                               "--output", str(output)]
                    for key, value in configuration.items():
                        command.extend(("--" + key.replace("_", "-"), str(value)))
                    manifest.write(json.dumps({"case": name, "process_rep": process_rep + 1,
                                               "policy_order": order, "policy": policy,
                                               "output": str(output),
                                               "environment_before_run": environment_snapshot()}) + "\n")
                    manifest.flush()
                    print(f"RUN {name} process={process_rep + 1} policy={policy}", flush=True)
                    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    print(f"Completed {len(CASES) * len(POLICIES) * args.process_repetitions} PASS 13 runs")


if __name__ == "__main__":
    main()
