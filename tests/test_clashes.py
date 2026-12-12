# Human reviewer: Caroline Rhoads (Claude-written clash tests)
import numpy as np
import pytest

from pypulchra.clashes import build_excluded_pairs, find_close_pairs, pair_overlap_energy

COORDS = [[0., 0., 0.], [1., 0., 0.], [10., 0., 0.]]


# Author: Caroline Rhoads
def as_pairs(array):
    return sorted((min(map(int, pair)), max(map(int, pair))) for pair in array)


# Test written by Claude.
def test_c1_example_and_strict_cutoff():
    result = find_close_pairs(COORDS, 2.0, set())
    assert result.shape == (1, 2) and as_pairs(result) == [(0, 1)]
    assert find_close_pairs([[0., 0., 0.], [2., 0., 0.]], 2.0, set()).shape == (0, 2)
    assert as_pairs(find_close_pairs(COORDS, 9.5, set())) == [(0, 1), (1, 2)]
    assert as_pairs(find_close_pairs(COORDS, '2.0', set())) == [(0, 1)]


# Test written by Claude.
@pytest.mark.parametrize('excluded', [{(0, 1)}, {(1, 0)}])
def test_c1_excluded_pairs_in_either_order(excluded):
    assert find_close_pairs(COORDS, 2.0, excluded).shape == (0, 2)
    assert as_pairs(find_close_pairs(COORDS, 2.0, {(0, 2)})) == [(0, 1)]


# Test written by Claude.
@pytest.mark.parametrize('coords', [np.empty((0, 3)), [[0., 0., 0.]]])
def test_c1_fewer_than_two_atoms(coords):
    assert find_close_pairs(coords, 2.0, set()).shape == (0, 2)


# Test written by Claude.
def test_c1_matches_brute_force_and_keeps_inputs():
    coords = np.random.default_rng(0).uniform(0., 10., size=(60, 3))
    original = coords.copy()
    excluded = {(0, 1), (5, 3), (10, 11)}
    expected = [(i, j) for i in range(60) for j in range(i + 1, 60)
                if (i, j) not in excluded and (j, i) not in excluded
                and np.linalg.norm(coords[i] - coords[j]) < 2.5]
    assert as_pairs(find_close_pairs(coords, 2.5, excluded)) == expected
    np.testing.assert_array_equal(coords, original)
    assert excluded == {(0, 1), (5, 3), (10, 11)}


# Test written by Claude.
@pytest.mark.parametrize('coords, cutoff', [
    (COORDS, 0), (COORDS, -1.), (COORDS, np.nan), (COORDS, np.inf), (COORDS, 'abc'), (COORDS, None),
    ([[0., 0.], [1., 0.]], 2.), ([0., 0., 0.], 2.), ([[np.nan, 0., 0.]], 2.), ([[np.inf, 0., 0.]], 2.)])
def test_c1_invalid_inputs(coords, cutoff):
    with pytest.raises(ValueError):
        find_close_pairs(coords, cutoff, set())


# Test written by Claude.
def test_excluded_pairs_bonds_proline_and_chains():
    keys = [('A', 1, '', name) for name in ('N', 'CA', 'C', 'O', 'CB')]
    keys += [('A', 2, '', name) for name in ('N', 'CA', 'C', 'O', 'CB', 'CG', 'CD')]
    keys += [('B', 1, '', 'N'), ('B', 1, '', 'CA')]
    structure = {'atom_keys': keys, 'residue_names': ['ALA'] * 5 + ['PRO'] * 7 + ['ALA'] * 2,
                 'coords': np.zeros((14, 3))}
    assert build_excluded_pairs(structure) == {(1, 4), (6, 9), (5, 11), (9, 10), (9, 11), (10, 11), (2, 5), (1, 6)}
    assert structure['atom_keys'] == keys


# Test written by Claude.
def test_excluded_pairs_empty_and_decreasing_residues():
    assert build_excluded_pairs({'atom_keys': [], 'residue_names': [], 'coords': np.empty((0, 3))}) == set()
    backwards = {'atom_keys': [('A', 2, '', 'CA'), ('A', 1, '', 'CA')], 'residue_names': ['ALA'] * 2,
                 'coords': np.zeros((2, 3))}
    with pytest.raises(ValueError):
        build_excluded_pairs(backwards)


# Test written by Claude.
def test_c2_example_and_cutoff_boundary():
    assert pair_overlap_energy([[0., 0., 0.]], [[1., 0., 0.]], 2.0) == 1.0
    assert type(pair_overlap_energy([[0., 0., 0.]], [[1., 0., 0.]], 2.0)) is float
    assert pair_overlap_energy([[0., 0., 0.]], [[2., 0., 0.]], 2.0) == 0.0
    assert pair_overlap_energy([[1., 1., 1.]], [[1., 1., 1.]], 3.0) == 9.0


# Test written by Claude.
def test_c2_sums_only_cross_pairs_and_is_symmetric():
    a, b = [[0., 0., 0.], [0.5, 0., 0.]], [[1., 0., 0.], [10., 0., 0.]]
    assert pair_overlap_energy(a, b, 2.0) == pytest.approx(3.25)
    assert pair_overlap_energy(b, a, 2.0) == pytest.approx(3.25)
    assert pair_overlap_energy(np.array(a), np.array(b), 2.0) == pytest.approx(3.25)
    assert pair_overlap_energy([[0., 0., 0.], [0., 0., 0.]], [[50., 0., 0.]], 2.0) == 0.0
    assert pair_overlap_energy([], b, 2.0) == 0.0
    assert a == [[0., 0., 0.], [0.5, 0., 0.]] and b == [[1., 0., 0.], [10., 0., 0.]]


# Test written by Claude.
@pytest.mark.parametrize('cutoff', [0, -1., np.nan, np.inf, 'abc', None])
def test_c2_invalid_cutoff(cutoff):
    with pytest.raises(ValueError):
        pair_overlap_energy([[0., 0., 0.]], [[1., 0., 0.]], cutoff)


# Test written by Claude.
@pytest.mark.parametrize('atom', [[0., 0.], [0., 0., 0., 0.], 5.0, [np.nan, 0., 0.], [np.inf, 0., 0.], ['x', 0., 0.]])
def test_c2_invalid_atoms(atom):
    with pytest.raises(ValueError):
        pair_overlap_energy([atom], [[1., 0., 0.]], 2.0)
    with pytest.raises(ValueError):
        pair_overlap_energy([[1., 0., 0.]], [atom], 2.0)
