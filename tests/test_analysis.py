"""Scientific regression checks. written by codex."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis import score_residues
from pypulchra.clashes import build_excluded_pairs, icm_sweep
from pypulchra.evaluate import paired_metric_summary, summarize_recovery
from pypulchra.function import angular_error_deg

ROOT = Path(__file__).resolve().parents[1]


# Human reviewer: Jimmy Hsu (analysis) and Yitian Xiao (shared backbone fit)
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


# Human reviewer: Tiffany Su (T3)
def test_paired_metric_summary_counts_pairs_and_records_excluded_ids():
    before = {'better': 9., 'worse': 3., 'near': 2., 'missing': 4., 'nan': np.nan, 'inf': 8., 'failed': 7.}
    after = {'better': 5., 'worse': 4., 'near': 2.125, 'extra': 3., 'nan': 2., 'inf': np.inf, 'failed': None}
    assert paired_metric_summary(before, after, atol=0.125) == dict(
        n_pairs=3, mean_delta=pytest.approx(-2.875 / 3), n_improved=1,
        n_worsened=1, n_tied=1, n_unmatched=2, n_invalid=3,
        unmatched_keys=['missing', 'extra'], invalid_keys=['nan', 'inf', 'failed'],
    )


# Human reviewer: Tiffany Su (T3)
def test_paired_metric_summary_handles_no_shared_ids_and_a_single_pair():
    assert paired_metric_summary({'before': 1.}, {'after': 2.}) == dict(
        n_pairs=0, mean_delta=None, n_improved=0, n_worsened=0, n_tied=0, n_unmatched=2, n_invalid=0,
        unmatched_keys=['before', 'after'], invalid_keys=[],
    )
    assert paired_metric_summary({'p': 2.}, {'p': 1.}) == dict(
        n_pairs=1, mean_delta=-1., n_improved=1, n_worsened=0, n_tied=0, n_unmatched=0, n_invalid=0,
        unmatched_keys=[], invalid_keys=[],
    )
    with pytest.raises(ValueError, match='atol'):
        paired_metric_summary({}, {}, atol=-1.)


# Human reviewer: Yitian Xiao (J1/C3), Jimmy Hsu (T2), Caroline Rhoads (clash exclusions)
def test_helpers_and_chain_break_exclusions():
    assert angular_error_deg(179, -179) == 2
    assert summarize_recovery([])['coverage'] is None
    assert icm_sweep([0, 0], [[2, 0], [2, 0]], {(0, 1): [[0, 1], [1, 0]]}) == [1, 1]
    structure = dict(atom_keys=[('A', 1, '', 'C'), ('A', 2, '', 'N')],
                     residue_names=['ALA', 'ALA'], segments=[[0], [1]])
    assert build_excluded_pairs(structure) == set()


# Human reviewer: Jimmy Hsu (Python runner)
def test_empty_input_is_rejected(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / 'run.py'), 'reconstruct', '--input', str(tmp_path),
                             '--output', str(tmp_path / 'output')], capture_output=True, text=True)
    assert result.returncode != 0 and 'No PDB input files' in result.stderr


# Human reviewer: Jimmy Hsu (Python and C runners)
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
