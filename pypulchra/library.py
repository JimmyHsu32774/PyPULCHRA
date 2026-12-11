"""Read the PULCHRA backbone fragment tables."""
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

REFERENCE_ARCHIVE = Path(__file__).resolve().parents[1] / 'reference' / 'c-headers.zip'
HEAVY_ATOMS_FILE = REFERENCE_ARCHIVE.parent / 'heavy_atoms.h'

# Author: Yitian
def parse_backbone_library(path=REFERENCE_ARCHIVE):
    """Read standard and proline fragments from the reference ZIP or a loose header."""
    path = Path(path)
    if path.suffix.lower() == '.zip':
        with ZipFile(path) as archive:
            text = archive.read('reference/nco_data.h').decode('utf-8', errors='replace')
    else:
        text = path.read_text(encoding='utf-8', errors='replace')

    # Author: Yitian
    def parse_table(name):
        block = re.search(name + r'\[\]\s*=\s*\{(.*?)\n\s*\}\}\};', text, re.S)
        if block is None:
            raise ValueError('table %s not found in %s' % (name, path))
        entries = []
        pattern = r'\{\{\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\}\s*,\s*\{(.*?)\}\s*\}'
        for match in re.finditer(pattern, block.group(1), re.S):
            bins = [int(value) for value in match.groups()[:3]]
            numbers = [float(value) for value in re.findall(r'-?\d+\.\d+', match.group(4))]
            if len(numbers) != 24:
                raise ValueError('fragment with %d coordinates in %s' % (len(numbers), name))
            # the C table is float; cast so that both sides see identical values
            coords = np.array(numbers, dtype=np.float32).astype(float).reshape(8, 3)
            entries.append({'bins': bins, 'coords': coords})
        return entries

    return {
        'version': 'PULCHRA 3.07 nco_data.h',
        'source_path': str(path.absolute()),
        'standard': parse_table('nco_stat'),
        'proline': parse_table('nco_stat_pro'),
    }

# Author: Tiffany
# Residue types in rot_stat_idx, in pulchra.c order (AA_NAMES[0..19]); the C tables store the index.
RESIDUE_TYPE_NAMES = ['GLY', 'ALA', 'SER', 'CYS', 'VAL', 'THR', 'ILE', 'PRO', 'MET', 'ASP',
                      'ASN', 'LEU', 'LYS', 'GLU', 'GLN', 'ARG', 'HIS', 'PHE', 'TYR', 'TRP']

def parse_rotomer_libraries(idx_path=REFERENCE_ARCHIVE, coords_path=REFERENCE_ARCHIVE, 
                            heavy_atoms_path=HEAVY_ATOMS_FILE):
    """Read the side-chain bins, coordinates and atom names."""
    idx_path = Path(idx_path)
    if idx_path.suffix.lower() == '.zip':
        with ZipFile(idx_path) as archive:
            idx_text = archive.read('reference/rot_data_idx.h').decode('utf-8', errors='replace')
    else:
        idx_text = idx_path.read_text(encoding='utf-8', errors='replace')

    # written by Claude
    # Human reviewer: Yitian Xiao
    def parse_rotomer_stat_idx_libarary():
        """
        Read by default rot_data_idx.h into a list in the form of [residue, bin13_1, bin13_2, 
        bin14, n_configs, pos]

        By default converts residue int representation tino 3-letter name (use_residue_names = True).
        pos correlates to a location in rot_data_coords.h where the 1st conformer starts. The 
        original file marks the end of the list using {-1, 0, 0, 0, 0, 0}, which is removed
        """
        row_pattern = r'\{\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\}'

        rows = []
        for match in re.finditer(row_pattern, idx_text):
            # check that row has expected number of indicies


            row = [int(value) for value in match.groups()]
            if row[0] < 0:
                break
            row[0] = RESIDUE_TYPE_NAMES[row[0]]
            rows.append(row)
        return rows

    
    coords_path = Path(coords_path)
    if coords_path.suffix.lower() == '.zip':
        with ZipFile(coords_path) as archive:
            coords_text = archive.read('reference/rot_data_coords.h').decode('utf-8', errors='replace')
    else:
        coords_text = coords_path.read_text(encoding='utf-8', errors='replace')

    # AI-assisted
    def parse_rotomer_stat_coords_library():
        """
        Read by default rot_data_coords.h into a list in the form of [x, y, z]

        Every conformer is stored as a CA anchor row [0, 0, 0] followed by its heavy atoms, so a
        conformer of a residue with nheavy atoms takes nheavy + 1 rows. Values are passed through
        float32 first, because the C table is float.
        """
        number = r'(-?\d+(?:\.\d+)?)'
        row_pattern = r'\{\s*' + number + r'\s*,\s*' + number + r'\s*,\s*' + number + r'\s*\}'

        float32_rows = np.array(re.findall(row_pattern, coords_text), dtype=np.float32)
        # check that all entries have expected form

        return float32_rows.astype(float).tolist()

    
    heavy_atoms_path = Path(heavy_atoms_path)
    if heavy_atoms_path.suffix.lower() == '.zip':
        with ZipFile(heavy_atoms_path) as archive:
            heavy_atoms_text = archive.read('reference/heavy_atoms.h').decode('utf-8', errors='replace')
    else:
        heavy_atoms_text = heavy_atoms_path.read_text(encoding='utf-8', errors='replace')

    # written by Claude
    # Human reviewer: Yitian Xiao
    def parse_heavy_atoms_library():
        """Read heavy_atoms[200] from heavy_atoms.h into dict in form of {residue name: [side-chain atom names]}.

        The C table has 10 slots per residue type (slot 10 * type + j - 1 holds side-chain atom j),
        with NULL in the unused slots. Names are stripped of their padding ("CB " becomes "CB"),
        listed in table order, which is the order of the rows in each rot_stat_coords conformer after
        its CA anchor row. GLY gets an empty list.
        """
        slots = []
        for match in re.finditer(r'NULL|"([^"]*)"', heavy_atoms_text):
            slots.append(None if match.group(1) is None else match.group(1).strip())

        heavy_atoms = {}
        for residue_type, residue_name in enumerate(RESIDUE_TYPE_NAMES):
            type_slots = slots[10 * residue_type:10 * residue_type + 10]
            heavy_atoms[residue_name] = [name for name in type_slots if name is not None]
        return heavy_atoms

    return {
        'version': 'PULCHRA 3.07',
        'idx_source_path': str(idx_path.absolute()),
        'coords_source_path': str(coords_path.absolute()),
        'heavy_atoms_source_path': str(heavy_atoms_path.absolute()),
        'includes_ca_anchor': True,
        'rot_stat_idx': parse_rotomer_stat_idx_libarary(),
        'rot_stat_coords': parse_rotomer_stat_coords_library(),
        'heavy_atoms': parse_heavy_atoms_library(),
    }
