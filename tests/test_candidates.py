"""
Written using Claude
Tests for J4 assemble_candidate_record, J5 retrieve_rotamers and J6 place_candidate.

Small hand-made libraries pin the exact behaviour; the real PULCHRA rotamer library
(reference/c-headers.zip + reference/heavy_atoms.h) checks retrieval on real data.
"""
import json

import numpy as np
import pytest

from pypulchra.function import make_local_frame
from pypulchra.library import RESIDUE_TYPE_NAMES, parse_rotomer_libraries
from pypulchra.reconstruct import (
    assemble_candidate_record, place_candidate, retrieve_rotamers,
)

# Side-chain heavy atoms per residue type (pulchra.c nheavy), in RESIDUE_TYPE_NAMES order.
HEAVY_ATOM_COUNTS = dict(zip(RESIDUE_TYPE_NAMES,
                             [0, 1, 2, 2, 3, 3, 4, 3, 4, 4, 4, 4, 5, 5, 5, 7, 6, 7, 8, 10]))
SIDE_CHAIN_RESIDUES = [name for name in RESIDUE_TYPE_NAMES if name != 'GLY']
OFF_GRID_DESCRIPTORS = [[4, 5, 30], [0, 0, 0], [9, 9, 73]]


# ---------------------------------------------------------------- helpers
def make_candidate(candidate_id, local_coords, atom_names=None):
    candidate = {'id': candidate_id, 'local_coords': local_coords}
    if atom_names is not None:
        candidate['atom_names'] = atom_names
    return candidate


def make_small_library(rows, coords, includes_ca_anchor=True):
    return {
        'rot_stat_idx': rows,
        'rot_stat_coords': coords,
        'heavy_atoms': {'ALA': ['CB'], 'SER': ['CB', 'OG']},
        'includes_ca_anchor': includes_ca_anchor,
    }


def make_ordering_library():
    """Four ALA bins (one SER bin as a distractor). Each ALA conformer is [anchor, CB]."""
    rows = [
        ['ALA', 0, 2, 55, 2, 0],    # bin A: exact hit, two conformers at rows 0-3
        ['ALA', 1, 2, 55, 1, 4],    # bin B: score 1.0
        ['SER', 0, 2, 55, 1, 6],    # exact hit but wrong residue type; must be ignored
        ['ALA', 0, 2, 60, 1, 10],   # bin C: score 0.2 * 5 = 1.0, ties with B, comes later
        ['ALA', 5, 5, 5, 1, 12],    # bin D: far away
    ]
    coords = []
    for value in range(7):
        coords += [[0, 0, 0], [float(value + 1), 0, 0]]   # 14 rows; CB x = 1, 2, ...; SER rows are never read
    return make_small_library(rows, coords)


def make_long_library(n_bins):
    """n_bins ALA bins whose score grows by 0.2 per bin (third index 55 + i)."""
    rows = [['ALA', 0, 2, 55 + i, 1, 2 * i] for i in range(n_bins)]
    coords = []
    for i in range(n_bins):
        coords += [[0, 0, 0], [float(i), 0, 0]]
    return make_small_library(rows, coords)


def rotation_about_z(degrees):
    angle = np.radians(degrees)
    return np.array([[np.cos(angle), -np.sin(angle), 0.0],
                     [np.sin(angle), np.cos(angle), 0.0],
                     [0.0, 0.0, 1.0]])


def pairwise_distances(points):
    points = np.asarray(points, dtype=float)
    return np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)


def library_stride(library, residue_name):
    return len(library['heavy_atoms'][residue_name]) + 1   # + CA anchor row


def expected_local_coords(library, row, config_number):
    """Read one conformer straight out of rot_stat_coords, skipping its CA anchor row."""
    residue_name, n_heavy = row[0], len(library['heavy_atoms'][row[0]])
    start = row[5] + (n_heavy + 1) * config_number + 1
    return np.array(library['rot_stat_coords'][start:start + n_heavy])


def brute_force_bin_order(library, residue_name, descriptor, n_bins):
    """Library row numbers of the n_bins best bins; ties keep the earlier row."""
    row_numbers, scores = [], []
    for row_number, row in enumerate(library['rot_stat_idx']):
        if row[0] != residue_name:
            continue
        row_numbers.append(row_number)
        scores.append(abs(row[1] - descriptor[0]) + abs(row[2] - descriptor[1])
                      + 0.2 * abs(row[3] - descriptor[2]))
    order = np.argsort(np.array(scores), kind='stable')[:n_bins]
    return [row_numbers[i] for i in order], [scores[i] for i in order]


def bin_row_numbers(candidates):
    """Library row number of each distinct bin, in the order candidates list them."""
    row_numbers = []
    for candidate in candidates:
        row_number = int(candidate['id'].split(':')[1])
        if row_number not in row_numbers:
            row_numbers.append(row_number)
    return row_numbers


@pytest.fixture(scope='module')
def real_library():
    return parse_rotomer_libraries()


# ================================================================ J4
def test_j4_record_fields_and_selected_index():
    candidates = [make_candidate('ALA:7:0', [[1.0, 0.0, 0.0]], ['CB']),
                  make_candidate('ALA:7:1', [[0.0, 1.0, 0.0]], ['CB'])]
    record = assemble_candidate_record(('A', 12, ''), candidates, 'ALA:7:1', 'nearest_bin')
    assert record['residue_key'] == ['A', 12, '']
    assert record['scope'] == 'nearest_bin'
    assert record['candidate_ids'] == ['ALA:7:0', 'ALA:7:1']
    assert record['selected_index'] == 1
    assert record['coordinates'] == [[[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]]
    assert record['atom_names'] == ['CB']


def test_j4_record_is_json_ready_with_numpy_input():
    candidates = [make_candidate('a', np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))]
    record = assemble_candidate_record(('A', 1, ''), candidates, 'a', 'retrieved_bins')
    assert json.loads(json.dumps(record)) == record
    assert isinstance(record['coordinates'][0], list)


def test_j4_no_selected_id_gives_none_index():
    candidates = [make_candidate('a', [[0.0, 0.0, 1.0]])]
    record = assemble_candidate_record(('A', 1, ''), candidates, None, 'nearest_bin')
    assert record['selected_index'] is None
    assert record['candidate_ids'] == ['a']


def test_j4_empty_pool_for_residue_without_side_chain():
    record = assemble_candidate_record(('A', 3, ''), [], None, 'nearest_bin')
    assert record['candidate_ids'] == []
    assert record['coordinates'] == []
    assert record['selected_index'] is None
    assert 'atom_names' not in record


def test_j4_atom_names_omitted_when_candidates_have_none():
    record = assemble_candidate_record(('A', 1, ''), [make_candidate('a', [[0.0, 0.0, 0.0]])],
                                       'a', 'nearest_bin')
    assert 'atom_names' not in record


def test_j4_does_not_modify_candidates():
    coords = np.array([[1.0, 2.0, 3.0]])
    candidate = make_candidate('a', coords, ['CB'])
    assemble_candidate_record(('A', 1, ''), [candidate], 'a', 'nearest_bin')
    np.testing.assert_array_equal(coords, [[1.0, 2.0, 3.0]])
    assert candidate['id'] == 'a' and candidate['atom_names'] == ['CB']


@pytest.mark.parametrize('scope', ['', 'nearest', 'NEAREST_BIN', None])
def test_j4_rejects_unknown_scope(scope):
    with pytest.raises(ValueError, match='scope'):
        assemble_candidate_record(('A', 1, ''), [], None, scope)


def test_j4_rejects_duplicate_ids():
    candidates = [make_candidate('a', [[0.0, 0.0, 0.0]]), make_candidate('a', [[1.0, 0.0, 0.0]])]
    with pytest.raises(ValueError, match='Duplicate'):
        assemble_candidate_record(('A', 1, ''), candidates, 'a', 'nearest_bin')


def test_j4_rejects_selected_id_outside_pool():
    candidates = [make_candidate('a', [[0.0, 0.0, 0.0]])]
    with pytest.raises(ValueError, match='missing selected ID'):
        assemble_candidate_record(('A', 1, ''), candidates, 'zzz', 'nearest_bin')


def test_j4_rejects_selected_id_for_empty_pool():
    with pytest.raises(ValueError):
        assemble_candidate_record(('A', 1, ''), [], 'a', 'nearest_bin')


@pytest.mark.parametrize('bad_candidate', [
    {'id': 'a'},                                               # no local_coords
    {'local_coords': [[0.0, 0.0, 0.0]]},                       # no id
    {'id': 'a', 'coords': [[0.0, 0.0, 0.0]]},                  # old key name
    {'id': 'a', 'local_coords': [[0.0, 0.0]]},                 # wrong width
    {'id': 'a', 'local_coords': [0.0, 0.0, 0.0]},              # not 2-D
    {'id': 'a', 'local_coords': np.empty((0, 3))},             # no atoms
    {'id': 'a', 'local_coords': [[0.0, np.nan, 0.0]]},         # NaN
    {'id': 'a', 'local_coords': [[0.0, np.inf, 0.0]]},         # infinity
    {'id': 'a', 'local_coords': [['x', 'y', 'z']]},            # not numeric
])
def test_j4_rejects_bad_candidate_entries(bad_candidate):
    with pytest.raises(ValueError):
        assemble_candidate_record(('A', 1, ''), [bad_candidate], None, 'nearest_bin')


# ================================================================ J5, hand-made library
def test_j5_nearest_bin_returns_only_best_bin_in_table_order():
    candidates = retrieve_rotamers('ALA', [0, 2, 55], make_ordering_library(), 'nearest_bin')
    assert [c['id'] for c in candidates] == ['ALA:0:0', 'ALA:0:1']
    assert [c['library_order'] for c in candidates] == [0, 0]
    assert all(c['bin_id'] == [0, 2, 55] for c in candidates)
    assert all(c['matching_score'] == 0.0 for c in candidates)


def test_j5_skips_ca_anchor_row_and_returns_local_coords():
    candidates = retrieve_rotamers('ALA', [0, 2, 55], make_ordering_library(), 'nearest_bin')
    np.testing.assert_array_equal(candidates[0]['local_coords'], [[1.0, 0.0, 0.0]])  # not [0,0,0]
    np.testing.assert_array_equal(candidates[1]['local_coords'], [[2.0, 0.0, 0.0]])
    assert candidates[0]['atom_names'] == ['CB']


def test_j5_retrieved_bins_ranks_bins_and_keeps_earlier_row_on_tie():
    candidates = retrieve_rotamers('ALA', [0, 2, 55], make_ordering_library(), 'retrieved_bins')
    assert [c['id'] for c in candidates] == ['ALA:0:0', 'ALA:0:1', 'ALA:1:0', 'ALA:3:0', 'ALA:4:0']
    assert [c['library_order'] for c in candidates] == [0, 0, 1, 2, 3]
    assert [c['matching_score'] for c in candidates] == pytest.approx([0.0, 0.0, 1.0, 1.0, 5 + 3 + 0.2 * 50])


def test_j5_tie_at_the_cutoff_keeps_the_earlier_bin():
    library = make_ordering_library()
    library['rot_stat_idx'] = [row for row in library['rot_stat_idx']
                               if row[3:5] != [55, 2]]      # drop the exact-hit bin A
    candidates = retrieve_rotamers('ALA', [0, 2, 55], library, 'nearest_bin')
    assert [c['id'] for c in candidates] == ['ALA:0:0']     # bin B (row 0 now), not bin C
    assert candidates[0]['bin_id'] == [1, 2, 55]


def test_j5_ignores_other_residue_types():
    candidates = retrieve_rotamers('ALA', [0, 2, 55], make_ordering_library(), 'retrieved_bins')
    assert all(c['id'].startswith('ALA:') for c in candidates)
    assert 'ALA:2:0' not in [c['id'] for c in candidates]


@pytest.mark.parametrize('scope, expected_bins', [('nearest_bin', 1), ('retrieved_bins', 10)])
def test_j5_scope_limits_number_of_bins(scope, expected_bins):
    candidates = retrieve_rotamers('ALA', [0, 2, 55], make_long_library(12), scope)
    assert sorted({c['library_order'] for c in candidates}) == list(range(expected_bins))
    assert len(candidates) == expected_bins
    assert [c['id'] for c in candidates] == ['ALA:%d:0' % i for i in range(expected_bins)]


def test_j5_fewer_bins_than_scope_returns_all_of_them():
    candidates = retrieve_rotamers('ALA', [0, 2, 55], make_long_library(3), 'retrieved_bins')
    assert len(candidates) == 3


def test_j5_weights_are_one_one_and_point_two():
    library = make_small_library(
        [['ALA', 1, 0, 0, 1, 0],    # score 1 (b1)
         ['ALA', 0, 1, 0, 1, 2],    # score 1 (b2)
         ['ALA', 0, 0, 4, 1, 4]],   # score 0.8 (b3 weighted by 0.2)
        [[0, 0, 0], [1, 0, 0]] * 3)
    candidates = retrieve_rotamers('ALA', [0, 0, 0], library, 'retrieved_bins')
    assert [c['id'] for c in candidates] == ['ALA:2:0', 'ALA:0:0', 'ALA:1:0']
    assert [c['matching_score'] for c in candidates] == pytest.approx([0.8, 1.0, 1.0])


def test_j5_library_without_ca_anchor():
    library = make_small_library([['SER', 0, 0, 0, 2, 0]],
                                 [[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]],
                                 includes_ca_anchor=False)
    candidates = retrieve_rotamers('SER', [0, 0, 0], library, 'nearest_bin')
    np.testing.assert_array_equal(candidates[0]['local_coords'], [[1, 0, 0], [2, 0, 0]])
    np.testing.assert_array_equal(candidates[1]['local_coords'], [[3, 0, 0], [4, 0, 0]])
    assert candidates[1]['atom_names'] == ['CB', 'OG']


def test_j5_local_coords_are_copies_of_the_library():
    library = make_ordering_library()
    candidates = retrieve_rotamers('ALA', [0, 2, 55], library, 'nearest_bin')
    candidates[0]['local_coords'][0, 0] = 99.0
    assert library['rot_stat_coords'][1] == [1.0, 0.0, 0.0]


def test_j5_accepts_float_descriptor():
    candidates = retrieve_rotamers('ALA', np.array([0.0, 2.0, 55.0]), make_ordering_library(),
                                   'nearest_bin')
    assert candidates[0]['bin_id'] == [0, 2, 55]


@pytest.mark.parametrize('residue_name', ['GLY', 'XXX', 'HOH', 'ala', ''])
def test_j5_glycine_and_unsupported_residues_have_no_candidates(residue_name):
    assert retrieve_rotamers(residue_name, [0, 2, 55], make_ordering_library(), 'nearest_bin') == []


@pytest.mark.parametrize('descriptor', [[0, 2], [0, 2, 55, 1], [[0, 2, 55]], [0, np.nan, 55],
                                        [0, np.inf, 55], ['a', 'b', 'c'], None])
def test_j5_rejects_bad_descriptor(descriptor):
    with pytest.raises(ValueError, match='descriptor'):
        retrieve_rotamers('ALA', descriptor, make_ordering_library(), 'nearest_bin')


@pytest.mark.parametrize('missing_key', ['rot_stat_idx', 'rot_stat_coords', 'heavy_atoms'])
def test_j5_rejects_library_missing_key(missing_key):
    library = make_ordering_library()
    del library[missing_key]
    with pytest.raises(ValueError, match=missing_key):
        retrieve_rotamers('ALA', [0, 2, 55], library, 'nearest_bin')


@pytest.mark.parametrize('scope', ['', 'all', 'NEAREST_BIN', None])
def test_j5_rejects_unknown_scope(scope):
    with pytest.raises(ValueError, match='scope'):
        retrieve_rotamers('ALA', [0, 2, 55], make_ordering_library(), scope)


def test_j5_rejects_library_without_heavy_atoms_for_residue():
    library = make_ordering_library()
    library['heavy_atoms'] = {'SER': ['CB', 'OG']}
    with pytest.raises(ValueError, match='ALA'):
        retrieve_rotamers('ALA', [0, 2, 55], library, 'nearest_bin')


# ================================================================ J5, real library
def test_real_library_shape(real_library):
    assert len(real_library['rot_stat_idx']) == 19896
    assert len(real_library['rot_stat_coords']) == 217372
    assert real_library['includes_ca_anchor'] is True
    for name, count in HEAVY_ATOM_COUNTS.items():
        assert len(real_library['heavy_atoms'][name]) == count


@pytest.mark.parametrize('residue_name', SIDE_CHAIN_RESIDUES)
def test_real_exact_hit_returns_that_bin_with_its_conformers(real_library, residue_name):
    row_number, row = next((i, r) for i, r in enumerate(real_library['rot_stat_idx'])
                           if r[0] == residue_name)
    candidates = retrieve_rotamers(residue_name, row[1:4], real_library, 'nearest_bin')

    assert len(candidates) == row[4]
    assert [c['id'] for c in candidates] == ['%s:%d:%d' % (residue_name, row_number, k)
                                             for k in range(row[4])]
    for config_number, candidate in enumerate(candidates):
        assert candidate['bin_id'] == row[1:4]
        assert candidate['matching_score'] == 0.0
        assert candidate['library_order'] == 0
        assert candidate['atom_names'] == real_library['heavy_atoms'][residue_name]
        np.testing.assert_array_equal(candidate['local_coords'],
                                      expected_local_coords(real_library, row, config_number))


@pytest.mark.parametrize('residue_name', SIDE_CHAIN_RESIDUES)
def test_real_last_bin_of_each_residue_reads_last_conformer_correctly(real_library, residue_name):
    """Catches off-by-one errors in the anchor skip at the end of a residue's block."""
    row_number, row = [(i, r) for i, r in enumerate(real_library['rot_stat_idx'])
                       if r[0] == residue_name][-1]
    candidates = retrieve_rotamers(residue_name, row[1:4], real_library, 'nearest_bin')
    assert candidates[-1]['id'] == '%s:%d:%d' % (residue_name, row_number, row[4] - 1)
    np.testing.assert_array_equal(candidates[-1]['local_coords'],
                                  expected_local_coords(real_library, row, row[4] - 1))


@pytest.mark.parametrize('residue_name', SIDE_CHAIN_RESIDUES)
def test_real_local_coords_have_one_row_per_atom_and_no_anchor_row(real_library, residue_name):
    candidates = retrieve_rotamers(residue_name, [4, 5, 30], real_library, 'retrieved_bins')
    n_atoms = HEAVY_ATOM_COUNTS[residue_name]
    assert candidates
    for candidate in candidates:
        local = candidate['local_coords']
        assert local.shape == (n_atoms, 3)
        assert len(candidate['atom_names']) == n_atoms
        assert candidate['atom_names'][0] == 'CB'
        assert not np.any(np.all(local == 0.0, axis=1)), 'CA anchor row leaked'
        assert np.all(np.isfinite(local))


@pytest.mark.parametrize('residue_name', SIDE_CHAIN_RESIDUES)
def test_real_cb_sits_one_bond_length_from_the_ca(real_library, residue_name):
    candidates = retrieve_rotamers(residue_name, [4, 5, 30], real_library, 'retrieved_bins')
    for candidate in candidates:
        assert 1.4 < np.linalg.norm(candidate['local_coords'][0]) < 1.65


@pytest.mark.parametrize('scope, max_bins', [('nearest_bin', 1), ('retrieved_bins', 10)])
@pytest.mark.parametrize('residue_name', SIDE_CHAIN_RESIDUES)
def test_real_pool_size_and_ordering_fields(real_library, residue_name, scope, max_bins):
    candidates = retrieve_rotamers(residue_name, [4, 5, 30], real_library, scope)
    orders = [c['library_order'] for c in candidates]
    scores = [c['matching_score'] for c in candidates]
    assert orders == sorted(orders)
    assert sorted(set(orders)) == list(range(len(set(orders))))
    assert len(set(orders)) <= max_bins
    assert scores == sorted(scores)
    ids = [c['id'] for c in candidates]
    assert len(ids) == len(set(ids))
    assert all(i.startswith(residue_name + ':') for i in ids)


@pytest.mark.parametrize('descriptor', OFF_GRID_DESCRIPTORS)
@pytest.mark.parametrize('residue_name', SIDE_CHAIN_RESIDUES)
def test_real_ranking_matches_brute_force_search(real_library, residue_name, descriptor):
    expected_rows, expected_scores = brute_force_bin_order(
        real_library, residue_name, descriptor, 10)

    ten = retrieve_rotamers(residue_name, descriptor, real_library, 'retrieved_bins')
    assert bin_row_numbers(ten) == expected_rows
    first_scores = []
    for order in range(len(expected_rows)):
        first_scores.append(next(c['matching_score'] for c in ten if c['library_order'] == order))
    assert first_scores == pytest.approx(expected_scores)
    for candidate in ten:
        row = real_library['rot_stat_idx'][int(candidate['id'].split(':')[1])]
        assert candidate['bin_id'] == row[1:4]

    one = retrieve_rotamers(residue_name, descriptor, real_library, 'nearest_bin')
    assert bin_row_numbers(one) == expected_rows[:1]


@pytest.mark.parametrize('residue_name', SIDE_CHAIN_RESIDUES)
def test_real_nearest_bin_is_the_first_bin_of_retrieved_bins(real_library, residue_name):
    one = retrieve_rotamers(residue_name, [3, 6, 41], real_library, 'nearest_bin')
    ten = retrieve_rotamers(residue_name, [3, 6, 41], real_library, 'retrieved_bins')
    first_bin = [c for c in ten if c['library_order'] == 0]
    assert [c['id'] for c in one] == [c['id'] for c in first_bin]
    for single, from_ten in zip(one, first_bin):
        np.testing.assert_array_equal(single['local_coords'], from_ten['local_coords'])


def test_real_glycine_has_no_candidates(real_library):
    assert retrieve_rotamers('GLY', [4, 5, 30], real_library, 'retrieved_bins') == []


def test_real_retrieval_does_not_modify_the_library(real_library):
    before = (len(real_library['rot_stat_idx']), real_library['rot_stat_coords'][1][:],
              real_library['rot_stat_idx'][0][:])
    candidates = retrieve_rotamers('ALA', [0, 0, 53], real_library, 'retrieved_bins')
    candidates[0]['local_coords'][:] = 123.0
    after = (len(real_library['rot_stat_idx']), real_library['rot_stat_coords'][1][:],
             real_library['rot_stat_idx'][0][:])
    assert before == after


# ================================================================ J6
def test_j6_identity_frame_only_translates():
    local = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    placed = place_candidate(local, [10.0, 20.0, 30.0], np.eye(3))
    np.testing.assert_allclose(placed, [[11.0, 20.0, 30.0], [10.0, 22.0, 30.0]])


def test_j6_rotated_frame_matches_matrix_formula():
    local = np.array([[1.5, 0.0, 0.0], [0.0, 1.0, 0.5], [0.3, -0.2, 0.9]])
    axes = rotation_about_z(90.0)
    origin = np.array([1.0, -2.0, 3.0])
    placed = place_candidate(local, origin, axes)
    np.testing.assert_allclose(placed, local @ axes.T + origin, atol=1e-12)
    np.testing.assert_allclose(placed[0], [1.0, -0.5, 3.0], atol=1e-12)   # local x -> global y


def test_j6_axes_columns_are_the_local_basis_vectors():
    axes = rotation_about_z(90.0)
    placed = place_candidate([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0, 0, 0], axes)
    np.testing.assert_allclose(placed, axes.T, atol=1e-12)   # row k is the image of local unit k
    np.testing.assert_allclose(placed[0], axes[:, 0], atol=1e-12)


def test_j6_origin_atom_stays_at_origin():
    placed = place_candidate([[0.0, 0.0, 0.0]], [3.0, 4.0, 5.0], rotation_about_z(33.0))
    np.testing.assert_allclose(placed, [[3.0, 4.0, 5.0]], atol=1e-12)


def test_j6_accepts_plain_lists():
    placed = place_candidate([[1, 0, 0]], [0, 0, 1], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert placed.shape == (1, 3)
    np.testing.assert_allclose(placed, [[1.0, 0.0, 1.0]])


def test_j6_empty_side_chain_returns_empty_array():
    placed = place_candidate(np.empty((0, 3)), [0.0, 0.0, 0.0], np.eye(3))
    assert placed.shape == (0, 3)


def test_j6_does_not_modify_inputs():
    local = np.array([[1.0, 2.0, 3.0]])
    origin = np.array([1.0, 1.0, 1.0])
    axes = rotation_about_z(10.0)
    saved = (local.copy(), origin.copy(), axes.copy())
    place_candidate(local, origin, axes)
    for after, before in zip((local, origin, axes), saved):
        np.testing.assert_array_equal(after, before)


def test_j6_preserves_internal_distances_and_distance_to_origin():
    local = np.array([[1.5, 0.1, 0.0], [2.2, 1.1, 0.4], [3.0, 1.0, -0.8], [3.9, 2.0, 0.3]])
    axes = rotation_about_z(57.0)
    origin = np.array([-5.0, 8.0, 2.0])
    placed = place_candidate(local, origin, axes)
    np.testing.assert_allclose(pairwise_distances(placed), pairwise_distances(local), atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(placed - origin, axis=1),
                               np.linalg.norm(local, axis=1), atol=1e-10)


def test_j6_works_with_frame_from_make_local_frame():
    origin, axes = make_local_frame([0.0, 0.0, 0.0], [3.0, 1.0, 0.0], [1.0, 3.0, 2.0])
    local = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    placed = place_candidate(local, origin, axes)
    np.testing.assert_allclose(placed, local @ axes.T + origin, atol=1e-12)
    np.testing.assert_allclose(placed[0], axes[:, 0], atol=1e-12)   # local x is toward "forward"


@pytest.mark.parametrize('bad_local', [[[0.0, 0.0]], [0.0, 0.0, 0.0], np.zeros((2, 2, 3))])
def test_j6_rejects_bad_local_coords_shape(bad_local):
    with pytest.raises(ValueError, match='local_coords'):
        place_candidate(bad_local, [0, 0, 0], np.eye(3))


@pytest.mark.parametrize('bad_origin', [[0, 0], [0, 0, 0, 0], [[0, 0, 0]]])
def test_j6_rejects_bad_origin_shape(bad_origin):
    with pytest.raises(ValueError, match='origin'):
        place_candidate([[1.0, 0.0, 0.0]], bad_origin, np.eye(3))


@pytest.mark.parametrize('bad_axes', [np.eye(2), np.eye(4), np.ones(9)])
def test_j6_rejects_bad_axes_shape(bad_axes):
    with pytest.raises(ValueError, match='axes'):
        place_candidate([[1.0, 0.0, 0.0]], [0, 0, 0], bad_axes)


def test_j6_rejects_axes_that_are_not_unit_length():
    with pytest.raises(ValueError, match='magnitude'):
        place_candidate([[1.0, 0.0, 0.0]], [0, 0, 0], 2.0 * np.eye(3))


def test_j6_rejects_axes_that_are_not_orthogonal():
    axes = np.array([[1.0, 0.0, 0.0], [1 / np.sqrt(2), 1 / np.sqrt(2), 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match='orthogonal'):
        place_candidate([[1.0, 0.0, 0.0]], [0, 0, 0], axes)


def test_j6_rejects_mirror_image_axes():
    with pytest.raises(ValueError, match='determinant'):
        place_candidate([[1.0, 0.0, 0.0]], [0, 0, 0], np.diag([1.0, 1.0, -1.0]))


# ================================================================ J5 -> J6 -> J4 on the real library
@pytest.mark.parametrize('residue_name', SIDE_CHAIN_RESIDUES)
def test_real_candidates_place_rigidly_in_a_residue_frame(real_library, residue_name):
    origin, axes = make_local_frame([0.0, 0.0, 0.0], [3.5, 1.0, 0.3], [1.0, 3.6, 0.9])
    origin = origin + np.array([12.0, -4.0, 7.5])
    candidates = retrieve_rotamers(residue_name, [4, 5, 30], real_library, 'retrieved_bins')
    for candidate in candidates:
        local = candidate['local_coords']
        placed = place_candidate(local, origin, axes)
        assert placed.shape == local.shape
        np.testing.assert_allclose(placed, local @ axes.T + origin, atol=1e-10)
        np.testing.assert_allclose(pairwise_distances(placed), pairwise_distances(local), atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(placed[0] - origin),
                                   np.linalg.norm(local[0]), atol=1e-10)


def test_real_retrieve_then_assemble_round_trip(real_library):
    candidates = retrieve_rotamers('LEU', [4, 5, 30], real_library, 'retrieved_bins')
    chosen = candidates[1]['id']
    record = assemble_candidate_record(('A', 42, ''), candidates, chosen, 'retrieved_bins')

    assert record['candidate_ids'] == [c['id'] for c in candidates]
    assert record['selected_index'] == 1
    assert record['scope'] == 'retrieved_bins'
    assert record['atom_names'] == ['CB', 'CG', 'CD1', 'CD2']
    assert len(record['coordinates']) == len(candidates)
    for coordinates, candidate in zip(record['coordinates'], candidates):
        np.testing.assert_array_equal(coordinates, candidate['local_coords'])
    assert json.loads(json.dumps(record)) == record


def test_real_nearest_bin_pool_with_no_selection_for_every_residue_type(real_library):
    for residue_name in RESIDUE_TYPE_NAMES:
        candidates = retrieve_rotamers(residue_name, [4, 5, 30], real_library, 'nearest_bin')
        record = assemble_candidate_record(('A', 1, ''), candidates, None, 'nearest_bin')
        assert record['selected_index'] is None
        assert len(record['candidate_ids']) == len(candidates)
        assert (len(candidates) == 0) == (residue_name == 'GLY')
