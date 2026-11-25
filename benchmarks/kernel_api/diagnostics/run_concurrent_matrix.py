#!/usr/bin/env python3
"""Paired-order production-library sequential/concurrent comparison."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=Path('build/pass15-release/cudmgkrnl_concurrent_benchmark'))
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'manifest.jsonl').open('w') as manifest:
        for body, elements, iterations in [('minimal', 1, 8000), ('arithmetic', 4096, 512), ('memory', 1048576, 32)]:
            for ctas in (3, 9):
                for rep in range(3):
                    modes = ('sequential', 'concurrent') if rep % 2 == 0 else ('concurrent', 'sequential')
                    for mode in modes:
                        name = f'{body}-c{ctas}-p{rep+1}-{mode}'
                        output = args.output_dir / (name + '.json')
                        command = [str(args.binary), '--mode', mode, '--body', body, '--ctas', str(ctas),
                                   '--n', str(elements), '--iterations', str(iterations), '--repetitions', '3', '--output', str(output)]
                        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,utilization.gpu,clocks.current.sm,clocks.current.memory', '--format=csv,noheader'], text=True).strip()
                        manifest.write(json.dumps(dict(case=name, command=command, gpu=gpu, load=os.getloadavg())) + '\n')
                        manifest.flush()
                        print(name, flush=True)
                        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
                        if json.loads(output.read_text())['correctness'] != 'passed':
                            raise SystemExit('verification failed')
    print('36 output-verified processes completed')


if __name__ == '__main__':
    main()
