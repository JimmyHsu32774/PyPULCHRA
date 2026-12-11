"""Reconstruct a protein backbone from a CA PDB file."""

# Human reviewer: Jimmy Hsu (Codex-written portions)

import argparse
import hashlib
import json
from time import perf_counter
from pathlib import Path

from pypulchra.function import pdb_paths, read_ca_record, write_backbone_pdb
from pypulchra.library import parse_backbone_library
from pypulchra.reconstruct import run_reconstruction
from pypulchra.stages import ReconstructionEngine, keep_backbone, make_stages, skip_candidates, skip_correction

ROOT = Path(__file__).resolve().parent


# Written by Codex, small edit by Tiffay to add rotomer_libraries and reconstruct options
def run_backbone(input_path, output_path, optimize_ca=False, scope="retrieved_bins", pdb_sg=False):
    ca = read_ca_record(input_path)
    backbone_library = parse_backbone_library()
    stages = make_stages(backbone_library, skip_candidates, keep_backbone, skip_correction)
    options = {'optimize_ca': optimize_ca, 'scope': scope, 'pdb_sg': pdb_sg, 'correct_sidechains': False}
    result = run_reconstruction(ca, options, stages)
    if not result['backbone']['atom_keys']:
        raise ValueError('No segment has the five CA atoms needed to rebuild a backbone')
    write_backbone_pdb(output_path, result['backbone'])
    return result


# Written by Codex.
def run_full_atom(input_path, output_path, optimize_ca=False, correct_sidechains=False):
    ca = read_ca_record(input_path)
    engine = ReconstructionEngine()
    options = {'optimize_ca': optimize_ca, 'correct_sidechains': correct_sidechains}
    result = engine.run(ca, options, 'nearest_bin')
    write_backbone_pdb(output_path, result['corrected'])
    return result


# Written by Codex.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['reconstruct'])
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--optimize-ca', action='store_true', help='Run C6 before rebuilding the backbone')
    parser.add_argument('--sidechains', action='store_true', help='Also rebuild side-chain heavy atoms')
    parser.add_argument('--correct-sidechains', action='store_true', help='Run the team\'s C7 correction')
    parser.add_argument('--both-modes', action='store_true',
                        help='Write kept CA outputs and optimized/ outputs, plus run.json')
    args = parser.parse_args()
    if args.correct_sidechains and not args.sidechains:
        parser.error('--correct-sidechains requires --sidechains')
    if args.both_modes and args.optimize_ca:
        parser.error('--both-modes already includes --optimize-ca')
    files = pdb_paths(args.input)
    if args.input.resolve() == args.output.resolve():
        parser.error('input and output must be different')
    folder = args.input.is_dir() or args.both_modes
    engine = ReconstructionEngine() if args.sidechains else None
    library = None if engine else parse_backbone_library()
    records = []
    for optimize in ([False, True] if args.both_modes else [args.optimize_ca]):
        for source in files:
            dest = args.output / source.name if folder else args.output
            if args.both_modes and optimize:
                dest = args.output / 'optimized' / source.name
            if dest.resolve() == source.resolve():
                parser.error('output would overwrite an input PDB')
            ca = read_ca_record(source)
            start = perf_counter()
            options = dict(optimize_ca=optimize, correct_sidechains=args.correct_sidechains)
            if engine:
                result = engine.run(ca, options, 'nearest_bin')
            else:
                stages = make_stages(library, skip_candidates, keep_backbone, skip_correction)
                result = run_reconstruction(ca, options, stages)
            seconds = perf_counter() - start
            structure = result['corrected']
            if not structure['atom_keys']:
                raise ValueError(f'No segment has five CA atoms: {source}')
            write_backbone_pdb(dest, structure)
            records.append(dict(file=source.name, optimize_ca=optimize, seconds=seconds,
                                sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                residues=len(ca['atom_keys'])))
            print(f"Wrote {len(structure['atom_keys'])} atoms to {dest}", flush=True)
    if folder:
        (args.output / 'run.json').write_text(json.dumps(
            dict(sidechains=args.sidechains, correct_sidechains=args.correct_sidechains,
                 candidate_scope='nearest_bin', records=records), indent=2) + '\n')


if __name__ == '__main__':
    main()
