"""Scientific regression checks. written by codex."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis import score_residues
from pypulchra.clashes import build_excluded_pairs, icm_sweep
from pypulchra.evaluate import paired_metric_summary, summarize_recovery
from pypulchra.function import angular_error_deg, read_ca_record
from pypulchra.stages import ReconstructionEngine

ROOT = Path(__file__).resolve().parents[1]


def test_shared_backbone_fit_does_not_refit_each_candidate():
    keys = [('A', 1, '', a) for a in ('N', 'CA', 'C', 'O', 'CB', 'OG')]
    xyz = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, -1, 0], [0, 0, 1], [1, 0, 1]], float)
    selected = dict(atom_keys=keys, coords=xyz)
    # Rotate and translate the native as a whole. Candidate 2 is the correct native side chain.
    native = dict(atom_keys=keys, coords=xyz.copy())
    native['coords'][-1] = [-1, 0, 1]
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    native['coords'] = native['coords'] @ rotation + [10, 20, 30]
    pool = dict(residue_key=('A', 1, ''), residue_name='SER', scope='nearest_bin', selected_id='first',
                candidates=[dict(id='first', atom_names=['CB', 'OG'], global_coords=xyz[-2:]),
                            dict(id='second', atom_names=['CB', 'OG'], global_coords=[[0, 0, 1], [-1, 0, 1]])])
    result = dict(selected=selected, corrected=selected, candidate_pools=[pool])
    row, = score_residues(native, result, 'synthetic')
    assert row['rmsd_label'] == row['chi1_label'] == 'recoverable_selection_error'
    assert row['oracle_rmsd'] < 1e-12
    assert row['oracle_chi1_error'] < 1e-12
    assert row['selected_rmsd'] > 1
    missing = {**native, 'atom_keys': keys[:-1], 'coords': native['coords'][:-1]}
    row, = score_residues(missing, result, 'missing')
    assert row['rmsd_status'] == 'missing_native_atoms' and row['chi1_status'] == 'missing_atoms'
    assert row['rmsd_label'] is row['chi1_label'] is None


def test_1ubq_library_gap_matches_slide_examples():
    from analysis import read_structure
    result = ReconstructionEngine().run(read_ca_record(ROOT / 'data/demo/Input/y7_1ubq_ca.pdb'),
                                         dict(optimize_ca=True, correct_sidechains=True), 'nearest_bin')
    rows = score_residues(read_structure(ROOT / 'data/demo/Native/y7_1ubq_ca.pdb', 'A'), result, '1UBQ')
    ser = next(r for r in rows if r['number'] == 57)
    arg = next(r for r in rows if r['number'] == 54)
    assert ser['n_candidates'] == 3 and ser['rmsd_label'] == 'selected_correct'
    assert ser['selected_rmsd'] == pytest.approx(.1167, abs=.001)
    assert arg['n_candidates'] == 5 and arg['rmsd_label'] == 'uncovered'
    assert arg['oracle_rmsd'] == pytest.approx(1.9816, abs=.001)
    assert sum(r['chi1_status'] == 'eligible' for r in rows) == 68
    assert sum(r['rmsd_status'] == 'eligible' for r in rows) == 70


def test_helpers_and_chain_break_exclusions():
    assert angular_error_deg(179, -179) == 2
    assert summarize_recovery([])['coverage'] is None
    assert paired_metric_summary([1, 2, 3], [0, 2, 4]) == dict(n=3, mean_delta=0, improved=1, worsened=1, tied=1)
    assert icm_sweep([0, 0], [[2, 0], [2, 0]], {(0, 1): [[0, 1], [1, 0]]}) == [1, 1]
    structure = dict(atom_keys=[('A', 1, '', 'C'), ('A', 2, '', 'N')],
                     residue_names=['ALA', 'ALA'], segments=[[0], [1]])
    assert build_excluded_pairs(structure) == set()


def test_empty_input_is_rejected(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / 'run.py'), 'reconstruct', '--input', str(tmp_path),
                             '--output', str(tmp_path / 'output')], capture_output=True, text=True)
    assert result.returncode != 0 and 'No PDB input files' in result.stderr


@pytest.mark.parametrize('runner', ['run.py', 'run_C.py'])
def test_single_file_folder_output_never_overwrites_input(tmp_path, runner):
    source = tmp_path / 'input.pdb'
    original = (ROOT / 'data/demo/Input/y7_1ubq_ca.pdb').read_bytes()
    source.write_bytes(original)
    command = [sys.executable, str(ROOT / runner)]
    if runner == 'run.py':
        command += ['reconstruct', '--input', str(source), '--output', str(tmp_path), '--both-modes']
    else:
        command += [str(source), str(tmp_path), '--pulchra', sys.executable, '--both-modes']
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0 and 'overwrite' in result.stderr
    assert source.read_bytes() == original
