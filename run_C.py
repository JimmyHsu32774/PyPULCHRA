"""Rebuild PDB inputs with C PULCHRA, without clash/chirality correction."""
# Human reviewer: Jimmy Hsu

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from shutil import copyfile, which
from tempfile import TemporaryDirectory
from time import perf_counter

from pypulchra.function import pdb_paths

ROOT = Path(__file__).resolve().parent


# written by codex
def rebuild_pdbs(input_dir=ROOT / 'data/Input', results_dir=None, optimize_ca=False,
                 pulchra='pulchra', both_modes=False):
    results_dir = Path(results_dir or ROOT / 'results/C_output')
    input_dir = Path(input_dir)
    if input_dir.resolve() == results_dir.resolve():
        raise ValueError('Input and output must be different')
    executable = which(pulchra)
    if executable is None:
        raise FileNotFoundError(f"Cannot find PULCHRA '{pulchra}'. Add it to PATH or pass --pulchra PATH.")
    files = pdb_paths(input_dir)
    records = []
    results_dir.mkdir(parents=True, exist_ok=True)
    for optimize in ([False, True] if both_modes else [optimize_ca]):
        dest = results_dir / 'optimized' if both_modes and optimize else results_dir
        dest.mkdir(parents=True, exist_ok=True)
        for pdb in files:
            if (dest / pdb.name).resolve() == pdb.resolve():
                raise ValueError("Output would overwrite an input PDB")
            # A fresh directory prevents an old rebuilt file being mistaken for a new result.
            with TemporaryDirectory(dir=results_dir) as tmp:
                copyfile(pdb, Path(tmp) / 'input.pdb')
                command = [str(Path(executable).resolve()), '-v', '-h', '-o', '-z']
                if not optimize:
                    command.append('-c')
                start = perf_counter()
                result = subprocess.run([*command, 'input.pdb'], cwd=tmp, check=True,
                                        capture_output=True, text=True)
                seconds = perf_counter() - start
                if optimize and 'Initial coordinates will be preserved' in result.stdout:
                    raise ValueError('For --optimize-ca, compile with _PRESERVE = 0 (see README.md).')
                (Path(tmp) / 'input.rebuilt.pdb').replace(dest / pdb.name)
                records.append(dict(file=pdb.name, optimize_ca=optimize, seconds=seconds,
                                    sha256=hashlib.sha256(pdb.read_bytes()).hexdigest()))
                print(f'Wrote {dest / pdb.name}', flush=True)
    (results_dir / 'run.json').write_text(json.dumps(
        dict(correct_sidechains=False, chirality=False, records=records), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', nargs='?', type=Path, default=ROOT / 'data/Input')
    parser.add_argument('results_dir', nargs='?', type=Path, default=ROOT / 'results/C_output')
    parser.add_argument('--pulchra', default='pulchra', help='PULCHRA executable')
    parser.add_argument('--optimize-ca', action='store_true')
    parser.add_argument('--both-modes', action='store_true', help='Also write optimized/ outputs')
    args = parser.parse_args()
    if args.both_modes and args.optimize_ca:
        parser.error('--both-modes already includes --optimize-ca')
    try:
        rebuild_pdbs(args.input_dir, args.results_dir, args.optimize_ca, args.pulchra, args.both_modes)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
