from itertools import combinations
import math
import numpy as np
from scipy.spatial import KDTree

BACKBONE_NAMES = {'N', 'CA', 'C', 'O', 'OXT'}

# Task: C1
# Author: Caroline Rhoads
def find_close_pairs(coords: list[list[float]], cutoff: float, excluded_pairs: set[tuple[int, int]]) -> np.ndarray:
    """C1: Implement the contract above; document your reasoning.
    Implemented by: Caroline Rhoads
    
    Inputs:
        coords: list[list[float]] = a list of 3D coordinates for atoms, where each inner list contains three floats representing the x, y, and z coordinates of an atom.
        cutoff: float = the distance threshold below which atoms are considered to be in close proximity.
        excluded_pairs: set[tuple[int, int]] = a set of atom index pairs that should be excluded from consideration.
    Outputs:
        clash_arr: ndarray = an array of shape (m, 2) containing the indices of two atoms that are closer than the cutoff distance and are not in the excluded_pairs set.
    Reasoning:
        1. Input validation: The function first checks if the cutoff is a finite positive number and if the coords input is a 2D array with shape (n, 3) and contains finite values. If any of these checks fail, a ValueError is raised.
        2. Distance calculation: The function uses a KDtree which is faster than checking every atom pair - it splits up the space into chunks (represented by a tree) and only checks atoms within chunks and it's neighboring chunks. Atoms that are far apart are not checked for clashes.
        3. If the pair is not excluded, it calculates the squared distance between the two atoms using the Euclidean distance formula. If the squared distance is less than the square of the cutoff, the pair is added to the clash_list.
        4. Finally, the function returns the clash_list containing all pairs of atoms that are closer than the cutoff distance and not excluded.
    """
    
    # Input validation:
       
    try:
        cutoff = float(cutoff)
    except (ValueError, TypeError) as error:
        raise ValueError("cutoff passed into find_close_pairs couldn't be converted into float type") from error
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff passed into find_close_pairs is not a finite positive number")
    
    arr = np.asarray(coords, dtype = float)    #np.asarray() doesn't copy the data over if it's already in an array which we won't need
    
    if arr.ndim != 2:
        raise ValueError("the dimension of the atom list passed into find_close_pairs is not 2")
    if arr.shape[1] != 3:
        raise ValueError("the shape of the atom list passed into find_close_pairs is not n x 3")
    if not np.isfinite(arr).all():
        raise ValueError("the entries in the atom list passed into find_close_pairs must be finite")

    # build sciPy KDTree for efficient search using query_pairs()
    tree = KDTree(arr)
    clash_arr = tree.query_pairs(r = cutoff, output_type='ndarray') # all other parameters are default, this stores the output as an ndarray of shape (m, 2) where m is the number of pairs found
    if len(clash_arr) == 0:
        return np.empty((0, 2), dtype=int) # if no pairs are found, return an empty array of shape (0, 2)

    # query_pairs() uses <= cutoff, but we want < cutoff, so we filter out the pairs that are exactly at the cutoff distance:
    angstroms = np.linalg.norm(arr[clash_arr[:, 0]] - arr[clash_arr[:, 1]], axis=1) # finds euclidean distance between each pair of atoms in clash_arr
    clash_arr = clash_arr[angstroms < cutoff]   # returns a list of bools aligned with clash_arr.
    
    # Remove excluded pairs
    clash_arr = np.array([
        pair for pair in clash_arr
        if (pair[0], pair[1]) not in excluded_pairs
        and (pair[1], pair[0]) not in excluded_pairs
    ], dtype=int).reshape(-1, 2)

    return clash_arr


# Author: Caroline Rhoads
def build_excluded_pairs(structure: dict) -> set:
    """Build the set of atom pairs to exclude from clash detection.
    
    Input: 
        structure (dict): A dictionary representing the molecular structure. It should contain:
            - 'atom_keys': A list of tuples, each representing an atom with (chain, resseq, icode, name).
            - 'residue_names': A list of residue names corresponding to the atoms.

    Output:
        set: A set of atom index pairs (tuples) to be excluded from clash detection.
    """

    excluded_pairs = set()

    # group the atoms by residue and neighboring residue:
    # this creates a dictionary of residues and their corresponding atom index list
    residue_ind = {}
    for atom_id, (chain, resseq, icode, name) in enumerate(structure['atom_keys']):
        residue_ind.setdefault((chain, resseq, icode), []).append((atom_id, name))

    resnames = structure['residue_names']
    segment_of = {tuple(structure['atom_keys'][i][:3]): n
                  for n, segment in enumerate(structure.get('segments', [])) for i in segment}

    # add combinations of the atom pairs in each residue to the excluded list:
    for atoms in residue_ind.values():
        #checking all pairs of atoms in each residue
        for (atom_id_1, name_1), (atom_id_2, name_2) in combinations(atoms, 2):
            pair_names = {name_1, name_2}
            # add if both are sidechain atoms:
            if name_1 not in BACKBONE_NAMES and name_2 not in BACKBONE_NAMES:
                excluded_pairs.add((atom_id_1, atom_id_2))
            # add the bonded CA-CB pair (first carbon in the sidechain):
            elif pair_names == {'CA', 'CB'}:
                excluded_pairs.add((atom_id_1, atom_id_2))
            # add the bonded backbone N with the CD sidechain for proline residues
            elif resnames[atom_id_1] == 'PRO' and pair_names == {'N', 'CD'}:
                excluded_pairs.add((atom_id_1, atom_id_2))        

    # add combinations of the backbone atoms in neighboring residues to the excluded list:
    for res1, res2 in zip(list(residue_ind), list(residue_ind)[1:]):
        if res1[0] != res2[0]:
            continue
        if res2[1] < res1[1]:
            raise ValueError("residues are not in increasing order within a chain")
        if res2[1] - res1[1] not in (0, 1) or (
                segment_of and segment_of[res1] != segment_of[res2]):
            continue
        backbone1 = {name: atom_id for atom_id, name in residue_ind[res1] if name in BACKBONE_NAMES}
        backbone2 = {name: atom_id for atom_id, name in residue_ind[res2] if name in BACKBONE_NAMES}
        if 'C' in backbone1 and 'N' in backbone2:
            excluded_pairs.add((backbone1['C'], backbone2['N']))
        if 'CA' in backbone1 and 'CA' in backbone2:
            excluded_pairs.add((backbone1['CA'], backbone2['CA']))

    return excluded_pairs


# Task: C2
# Author: Caroline Rhoads
def pair_overlap_energy(coords_a, coords_b, cutoff):
    """
    Calculate the pair overlap "energy" between two sets of atomic coordinates.

    Inputs:
        coords_a (list of list of float): Coordinates of the first set of atoms.
        coords_b (list of list of float): Coordinates of the second set of atoms.
            note: NumPy array is also acceptable input for the coords_a and coords_b parameters.
        cutoff (float): Distance cutoff for considering overlaps.

    Returns:
        float: The total overlap "energy".
    """

    # check inputs, similar/same as in find_close_pairs():
    try:
        cutoff = float(cutoff)
    except (ValueError, TypeError) as error:
        raise ValueError("cutoff passed into pair_overlap_energy() couldn't be converted into float type") from error
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff passed into pair_overlap_energy() is not a finite positive number")

    for atom in list(coords_a) + list(coords_b):
        # Each atom must have exactly 3 values. len() fails on a plain number, so catch that:
        try:
            n_val = len(atom)
        except TypeError as error:
            raise ValueError("each atom in coords_a and coords_b must be a list of 3 numbers (error from pair_overlap_energy())") from error
        if n_val != 3:
            raise ValueError("each atom in coords_a and coords_b must have exactly 3 coordinate values (error from pair_overlap_energy())")

        # Check each of the 3 values one at a time:
        for value in atom:
            # step 1: it must convert to a float (this is the only line that can fail here)
            try:
                value = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError("each coordinate in coords_a and coords_b must be a number (error from pair_overlap_energy())") from error
            # step 2: now that it IS a float, check that it isn't nan or inf
            if not math.isfinite(value):
                raise ValueError("each coordinate in coords_a and coords_b must be finite (error from pair_overlap_energy())")
        
    # Begin function:
    overlap_energy = 0.0

    # Check all pairs of atoms between coords_a and coords_b:
    for atom_a in range(len(coords_a)):
        for atom_b in range(len(coords_b)):
            distance = ((coords_a[atom_a][0] - coords_b[atom_b][0])**2 + 
                        (coords_a[atom_a][1] - coords_b[atom_b][1])**2 + 
                        (coords_a[atom_a][2] - coords_b[atom_b][2])**2)**0.5

            if distance < cutoff:
                overlap_energy += (cutoff - distance) ** 2

    return float(overlap_energy)


# Task: C3
# Written by Codex
# Human reviewer: Yitian Xiao
def icm_sweep(states, unary_costs, pairwise_costs):
    """One sequential ICM sweep over discrete sites. written by codex.

    states[i] is a candidate index; unary_costs[i] is its cost vector.
    pairwise_costs[(i, j)][a, b] is the cost of assigning a and b to i and j.
    """
    chosen = list(states)
    if len(chosen) != len(unary_costs):
        raise ValueError('one state and unary vector per site required')
    costs = [np.asarray(cost, float) for cost in unary_costs]
    for i, cost in enumerate(costs):
        if cost.ndim != 1 or not len(cost) or not np.isfinite(cost).all():
            raise ValueError('unary costs must be nonempty finite vectors')
        if not isinstance(chosen[i], (int, np.integer)) or not 0 <= chosen[i] < len(cost):
            raise ValueError('state outside candidate range')
    for (i, j), matrix in pairwise_costs.items():
        matrix = np.asarray(matrix, float)
        if i == j or not (0 <= i < len(costs) and 0 <= j < len(costs)):
            raise ValueError('invalid pairwise edge')
        if matrix.shape != (len(costs[i]), len(costs[j])) or not np.isfinite(matrix).all():
            raise ValueError('pairwise matrix shape or values invalid')
    for i, unary in enumerate(costs):
        total = unary.copy()
        for (a, b), matrix in pairwise_costs.items():
            matrix = np.asarray(matrix, float)
            if i == a:
                total += matrix[:, chosen[b]]
            elif i == b:
                total += matrix[chosen[a], :]
        # Keep the current state on ties, so a sweep never increases energy.
        best = int(np.argmin(total))
        if total[best] < total[chosen[i]]:
            chosen[i] = best
    return chosen
