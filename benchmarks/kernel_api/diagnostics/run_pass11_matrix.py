#!/usr/bin/env python3
"""Run the fixed/adaptive/predictive/control PASS 11 resident matrix serially."""

import argparse
from pathlib import Path
import subprocess


POLICIES = ("fixed", "adaptive", "predictive", "disabled")
CASES = (
    ("minimal-d1", dict(body="minimal", n=1, depth=1, ctas=1,
                         iterations=100, warmup=10, repetitions=5)),
    ("minimal-d8", dict(body="minimal", n=1, depth=8, ctas=1,
                         iterations=100, warmup=10, repetitions=5)),
    ("arithmetic", dict(body="arithmetic", n=4096, depth=8, ctas=1,
                         iterations=100, warmup=10, repetitions=5)),
    ("memory", dict(body="memory", n=1048576, depth=8, ctas=1,
                     iterations=20, warmup=4, repetitions=5)),
    ("multi8", dict(body="multi8", n=4096, depth=8, ctas=1,
                     iterations=100, warmup=10, repetitions=5)),
    ("minimal-d8-ctas2", dict(body="minimal", n=1, depth=8, ctas=2,
                               iterations=100, warmup=10, repetitions=5)),
    ("minimal-d8-ctas4", dict(body="minimal", n=1, depth=8, ctas=4,
                               iterations=100, warmup=10, repetitions=5)),
    ("idle-gap-1000us", dict(body="minimal", n=1, depth=1, ctas=1,
                              iterations=30, warmup=2, repetitions=3,
                              idle_gap_us=1000)),
    ("sustained-d8", dict(body="minimal", n=1, depth=8, ctas=1,
                           iterations=2000, warmup=20, repetitions=3)),
    ("contention-d1", dict(body="minimal", n=1, depth=1, ctas=1,
                            iterations=60, warmup=5, repetitions=3,
                            contention="on")),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path,
                        default=Path("build/pass11-release/cudmgkrnl_kernel_api_attribution_benchmark"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("docs/kernel-api/diagnostics/results/pass11"))
    args = parser.parse_args()
    if not args.binary.is_file():
        raise SystemExit(f"benchmark executable not found: {args.binary}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, configuration in CASES:
        for policy in POLICIES:
            output = args.output_dir / f"{name}-{policy}.json"
            command = [str(args.binary), "--mode", "resident", "--wait", policy,
                       "--diagnostics", "off", "--output", str(output)]
            for key, value in configuration.items():
                command.extend(("--" + key.replace("_", "-"), str(value)))
            print(f"RUN {name} {policy}", flush=True)
            subprocess.run(command, check=True)
    print(f"Completed {len(CASES) * len(POLICIES)} PASS 11 runs")


if __name__ == "__main__":
    main()
