#!/usr/bin/env python3
"""Format repository-owned C++/CUDA sources with the pinned clang-format."""
import argparse
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent.parent
VERSION = '21.1.8'
ROOTS = ('include', 'src', 'tests', 'examples', 'benchmarks')
EXTENSIONS = {'.h', '.hpp', '.cpp', '.cc', '.cxx', '.cu', '.cuh'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='check without modifying files')
    args = parser.parse_args()
    binary = shutil.which('clang-format')
    if not binary:
        raise SystemExit(f'Install formatter: uv tool install clang-format=={VERSION}')
    version = subprocess.check_output([binary, '--version'], text=True).split()
    if VERSION not in version:
        raise SystemExit(f'Expected clang-format {VERSION}; got {" ".join(version)}')
    files = sorted(p for name in ROOTS for p in (ROOT / name).rglob('*')
                   if p.is_file() and p.suffix in EXTENSIONS)
    command = [binary, '--style=file', '--dry-run', '--Werror'] if args.check else [binary, '--style=file', '-i']
    # Separate arguments preserve paths containing spaces; bounded batches avoid ARG_MAX.
    for start in range(0, len(files), 64):
        subprocess.run(command + [str(p) for p in files[start:start + 64]], check=True, cwd=ROOT)
    print(f'{"Checked" if args.check else "Formatted"} {len(files)} C++/CUDA files')


if __name__ == '__main__':
    main()
