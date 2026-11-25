#!/usr/bin/env python3
"""Larger command and queue-depth sweep; output-verified benchmark processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--build', type=Path, default=Path('build/pass11-release'))
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    current = args.build / 'cudmgkrnl_kernel_api_concurrency_benchmark'
    attribution = args.build / 'cudmgkrnl_kernel_api_attribution_benchmark'
    for binary in (args.baseline, current, attribution):
        if not binary.is_file():
            raise SystemExit(f'Missing executable: {binary}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'manifest.jsonl').open('w') as manifest:
        def run(stem, command):
            output = args.output_dir / (stem + '.json')
            command += ['--output', str(output)]
            gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,utilization.gpu,clocks.current.sm,memory.used', '--format=csv,noheader'], text=True).strip()
            manifest.write(json.dumps(dict(case=stem, command=command, load=os.getloadavg(), gpu=gpu)) + '\n')
            manifest.flush()
            print(stem, flush=True)
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            data = json.loads(output.read_text())
            if data.get('correctness', data.get('environment', {}).get('correctness')) != 'passed':
                raise SystemExit(f'Correctness failed: {output}')
        for elements in (4194304, 16777216):
            for scenario, waiters in (('waiters', 4), ('status', 1), ('submit', 1)):
                for rep in range(3):
                    builds = [('before', args.baseline), ('after', current)]
                    if rep % 2:
                        builds.reverse()
                    for phase, binary in builds:
                        run(f'n{elements}-{scenario}-{phase}-p{rep+1}',
                            [str(binary), '--policy', 'adaptive', '--scenario', scenario,
                             '--waiters', str(waiters), '--elements', str(elements), '--iterations', '24'])
        for depth in (8, 64, 256):
            for rep in range(3):
                policies = ('fixed', 'adaptive') if rep % 2 == 0 else ('adaptive', 'fixed')
                for policy in policies:
                    run(f'd{depth}-{policy}-p{rep+1}',
                        [str(attribution), '--mode', 'resident', '--wait', policy,
                         '--body', 'minimal', '--n', '1', '--depth', str(depth), '--ctas', '1',
                         '--iterations', '10000', '--warmup', '100', '--repetitions', '3',
                         '--diagnostics', 'off', '--trace', 'off'])
    print('54 output-verified processes passed', flush=True)


if __name__ == '__main__':
    main()
