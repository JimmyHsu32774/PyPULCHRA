# Human reviewer: Caroline Rhoads (Claude-written clash correction tests)
from copy import deepcopy

import numpy as np
import pytest

from pypulchra.reconstruct import _count_clashes, _find_clashes, correct_structure_stage

ON = {'correct_sidechains': True}


# Author: Caroline Rhoads
def clashing_ala():
    # One ALA between two GLY. The CB sits on its own CA, within 1.6 A of that residue's N and C.
    keys, coords = [], []
    for resseq, x in ((1, -3.8), (2, 0.), (3, 3.8)):
        for name, offset in (('N', -1.45), ('CA', 0.), ('C', 1.52)):
            keys.append(('A', resseq, '', name))
            coords.append([x + offset, 0., 0.])
    keys.insert(6, ('A', 2, '', 'CB'))
    coords.insert(6, [0., 0., 0.])
    names = ['GLY'] * 3 + ['ALA'] * 4 + ['GLY'] * 3
    return {'atom_keys': keys, 'residue_names': names, 'coords': np.array(coords)}


# Author: Caroline Rhoads
def pool(ids, coordinates, **extra):
    record = {'residue_key': ('A', 2, ''), 'candidate_ids': ids, 'coordinates': coordinates,
              'atom_names': ['CB'], 'origin': [0., 0., 0.], 'axes': np.eye(3)}
    record.update(extra)
    return record


# Test written by Claude.
def test_find_clashes_drops_backbone_pairs():
    keys = [('A', 1, '', 'CA'), ('A', 1, '', 'C'), ('A', 1, '', 'CB'), ('A', 2, '', 'N'), ('A', 2, '', 'CB')]
    coords = np.array([[0., 0., 0.], [.5, 0., 0.], [0., .5, 0.], [.5, .5, 0.], [20., 0., 0.]])
    assert sorted(map(tuple, _find_clashes(coords, keys, set(), 2.0))) == [(0, 2), (1, 2), (2, 3)]
    assert sorted(map(tuple, _find_clashes(coords, keys, {(0, 2)}, 2.0))) == [(1, 2), (2, 3)]


# Test written by Claude.
def test_count_clashes_counts_each_atom_in_the_residue():
    keys = [('A', 1, '', 'CA'), ('A', 1, '', 'C'), ('A', 1, '', 'CB'), ('A', 2, '', 'N')]
    clashes = [(0, 2), (1, 2), (2, 3)]
    assert _count_clashes(('A', 1, ''), keys, clashes) == 5
    assert _count_clashes(('A', 2, ''), keys, clashes) == 1
    assert _count_clashes(('B', 1, ''), keys, clashes) == 0
    assert _count_clashes(('A', 1, ''), keys, []) == 0


# Test written by Claude.
def test_c7_example_disabled_returns_copy():
    structure = {'atom_keys': [('A', 1, '', 'CA')], 'residue_names': ['ALA'], 'coords': np.array([[0., 0., 0.]])}
    result = correct_structure_stage(structure, [], {'correct_sidechains': False})
    assert result['stage_status'] == 'disabled'
    assert result['atom_keys'] == structure['atom_keys']
    np.testing.assert_array_equal(result['coords'], structure['coords'])
    assert result['coords'] is not structure['coords'] and 'stage_status' not in structure


# Test written by Claude.
@pytest.mark.parametrize('options', [None, [], {}, {'correct_sidechains': 1}, {'correct_sidechains': 'yes'}])
def test_c7_rejects_bad_options(options):
    with pytest.raises(ValueError):
        correct_structure_stage(clashing_ala(), [], options)


# Test written by Claude.
def test_c7_empty_structure():
    result = correct_structure_stage({'atom_keys': [], 'residue_names': [], 'coords': np.empty((0, 3))}, [], ON)
    assert result['stage_status'] == 'corrected'
    assert result['diagnostics'] == [] and result['remaining_clashes'] == 0


# Test written by Claude.
def test_c7_moves_only_the_clashing_side_chain():
    structure, pools = clashing_ala(), [pool(['on_ca', 'far'], [[[0., 0., 0.]], [[0., 0., 50.]]])]
    original, original_pools = deepcopy(structure), deepcopy(pools)
    result = correct_structure_stage(structure, pools, ON)
    assert result['stage_status'] == 'corrected' and result['remaining_clashes'] == 0
    assert result['diagnostics'] == [{'residue_key': ('A', 2, ''), 'pass': 1, 'selected_candidate_id': 'far',
                                      'clash_count_before': 4, 'clash_count_after': 0}]
    expected = original['coords'].copy()
    expected[6] = [0., 0., 50.]
    np.testing.assert_allclose(result['coords'], expected)
    assert result['atom_keys'] == original['atom_keys'] and result['residue_names'] == original['residue_names']
    np.testing.assert_array_equal(structure['coords'], original['coords'])
    assert 'stage_status' not in structure
    np.testing.assert_array_equal(pools[0]['axes'], original_pools[0]['axes'])
    assert pools[0]['coordinates'] == original_pools[0]['coordinates']


# Test written by Claude.
def test_c7_uses_the_pool_frame():
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    result = correct_structure_stage(clashing_ala(), [pool(['x'], [[[50., 0., 0.]]], origin=[1., 2., 3.], axes=rotation)], ON)
    np.testing.assert_allclose(result['coords'][6], [1., 52., 3.])


# Test written by Claude.
def test_c7_first_candidate_wins_ties():
    pools = [pool(['far_z', 'far_y'], [[[0., 0., 50.]], [[0., 50., 0.]]])]
    assert correct_structure_stage(clashing_ala(), pools, ON)['diagnostics'][0]['selected_candidate_id'] == 'far_z'


# Test written by Claude.
@pytest.mark.parametrize('pools', [[], [{k: v for k, v in pool(['far'], [[[0., 0., 50.]]]).items() if k != 'axes'}]])
def test_c7_skips_residues_without_pool_or_frame(pools):
    result = correct_structure_stage(clashing_ala(), pools, ON)
    assert result['diagnostics'] == [] and result['remaining_clashes'] == 2
    np.testing.assert_array_equal(result['coords'], clashing_ala()['coords'])


# Test written by Claude.
def test_c7_keeps_clashes_when_no_candidate_helps():
    result = correct_structure_stage(clashing_ala(), [pool(['on_ca'], [[[0., 0., 0.]]])], ON)
    assert result['remaining_clashes'] == 2
    assert [entry['pass'] for entry in result['diagnostics']] == [1, 2, 3]
    assert result['diagnostics'][-1]['clash_count_after'] == 4


# Test written by Claude.
def test_c7_no_clashes_changes_nothing():
    structure = clashing_ala()
    structure['coords'][6] = [0., 0., 50.]
    result = correct_structure_stage(structure, [pool(['on_ca'], [[[0., 0., 0.]]])], ON)
    assert result['stage_status'] == 'corrected'
    assert result['diagnostics'] == [] and result['remaining_clashes'] == 0
    np.testing.assert_array_equal(result['coords'], structure['coords'])


# Test written by Claude.
@pytest.mark.parametrize('bad_pool', [pool(['x'], [[[0., 0., 50.]]], atom_names=['CG']),
                                      pool(['x'], [[[0., 0., 50.], [0., 0., 51.]]])])
def test_c7_rejects_mismatched_candidates(bad_pool):
    with pytest.raises(ValueError):
        correct_structure_stage(clashing_ala(), [bad_pool], ON)
