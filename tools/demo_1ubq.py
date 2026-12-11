"""Run the bundled 1UBQ example with the Python reconstruction and analysis modules.

Author: OpenAI Codex. Human reviewer: pending team review.
"""
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import csv_write, read_structure, score_residues, summarize
from pypulchra.clashes import build_excluded_pairs
from pypulchra.evaluate import _compare_structures
from pypulchra.function import read_ca_record, write_backbone_pdb
from pypulchra.reconstruct import _find_clashes
from pypulchra.stages import ReconstructionEngine


# Author: OpenAI Codex. Human reviewer: pending team review.
def main():
    """Rebuild the bundled trace and save native accuracy and candidate diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/demo_1ubq')
    out = parser.parse_args().output
    inputs = ROOT / 'data/demo'
    ca = read_ca_record(inputs / 'Input/y7_1ubq_ca.pdb')
    native = read_structure(inputs / 'native/y7_1ubq_ca.pdb', 'A')
    options = {'optimize_ca': True, 'correct_sidechains': True}
    result = ReconstructionEngine().run(ca, options, 'nearest_bin')
    out.mkdir(parents=True, exist_ok=True)
    rows = score_residues(native, result, '1UBQ')
    metrics = {'input_ca_atoms':len(ca['atom_keys']), 'options':options,
               'scope':'nearest_bin', 'diagnosis':summarize(rows)}
    for stage in ('selected', 'corrected'):
        structure = result[stage]
        accuracy, _, _ = _compare_structures(native, structure, align=True)
        accuracy['rebuilt_atoms'] = len(structure['atom_keys'])
        accuracy['clash_pairs_1p6_A'] = len(_find_clashes(structure['coords'], structure['atom_keys'],
                                                        build_excluded_pairs(structure), 1.6))
        metrics[stage] = accuracy
        write_backbone_pdb(out / (stage + '.pdb'), structure)
    csv_write(out / 'candidate_residues.csv', rows)
    (out / 'summary.json').write_text(json.dumps(metrics, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    before = metrics['selected']
    print(f"1UBQ: {metrics['input_ca_atoms']} CA atoms -> {before['rebuilt_atoms']} heavy atoms")
    print(f"Native RMSD: backbone {before['backbone_rmsd']:.3f} A, side chain {before['sidechain_rmsd']:.3f} A")
    print('Side-chain diagnosis:', metrics['diagnosis']['rmsd']['counts'])
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
