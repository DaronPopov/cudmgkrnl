#!/usr/bin/env python3
"""Run the PASS 12 policy matrix in separate processes with rotated policy order."""

import argparse
import json
from pathlib import Path
import subprocess


POLICIES = ("fixed", "adaptive", "predictive", "disabled")
CASES = (
    ("minimal-d1", dict(body="minimal", n=1, depth=1, ctas=1,
                         iterations=100, warmup=10, repetitions=5)),
    ("minimal-d8", dict(body="minimal", n=1, depth=8, ctas=1,
                         iterations=100, warmup=10, repetitions=5)),
    ("arithmetic-d8", dict(body="arithmetic", n=4096, depth=8, ctas=1,
                            iterations=100, warmup=10, repetitions=5)),
    ("memory-d8", dict(body="memory", n=1048576, depth=8, ctas=1,
                        iterations=20, warmup=4, repetitions=5)),
    ("sustained-d8", dict(body="minimal", n=1, depth=8, ctas=1,
                           iterations=2000, warmup=20, repetitions=3)),
    ("idle-gap-d1", dict(body="minimal", n=1, depth=1, ctas=1,
                          iterations=100, warmup=10, repetitions=5,
                          idle_gap_us=1000)),
    ("contended-d1", dict(body="minimal", n=1, depth=1, ctas=1,
                           iterations=100, warmup=10, repetitions=5,
                           contention="on")),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path,
                        default=Path("build/pass11-release/cudmgkrnl_kernel_api_attribution_benchmark"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("docs/kernel-api/diagnostics/results/pass12/matrix"))
    parser.add_argument("--process-repetitions", type=int, default=3)
    args = parser.parse_args()
    if not args.binary.is_file():
        raise SystemExit(f"benchmark executable not found: {args.binary}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = (args.output_dir / "manifest.jsonl").open("w")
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
                                           "output": str(output)}) + "\n")
                manifest.flush()
                print(f"RUN {name} process={process_rep + 1} policy={policy}", flush=True)
                subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    manifest.close()
    print(f"Completed {len(CASES) * len(POLICIES) * args.process_repetitions} PASS 12 runs")


if __name__ == "__main__":
    main()
