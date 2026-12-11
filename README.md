# Auditing PULCHRA

PyPULCHRA reconstructs protein backbone and side-chain heavy atoms from Cα coordinates using PULCHRA's statistical fragment and rotamer libraries. The Python stages expose intermediate candidate pools so we can distinguish a selection error from a missing acceptable candidate.

## Setup

Run commands from this project directory. Create the environment once:

```bash
conda create -n pypulchra python=3.12 numpy scipy matplotlib pytest
conda activate pypulchra
```

Build the original C program once, using the version compared in the [five-minute slides](https://02601-slides.pages.dev/talks/pypulchra-5min/):

```bash
git clone https://github.com/euplotes/pulchra.git reference/pulchra
cd reference/pulchra
git checkout 23a3e4afc01ab48fe81e5d4a8d5902352d8f0977
python -c "from pathlib import Path; p=Path('pulchra.c'); p.write_text(p.read_text().replace('int _PRESERVE = 1;', 'int _PRESERVE = 0;'))"
cc -O3 -o pulchra pulchra.c pulchra_data.c -lm
cd ../..
```

`_PRESERVE = 0` lets the executable optimize Cα when requested; `-c` still disables optimization for the other mode. The C runner detects an optimization run that instead preserves input coordinates and stops with an error. On macOS, if the linker rejects the newest SDK, select an installed compatible SDK with `cc -isysroot /path/to/MacOSX.sdk ...`.

## Three commands

Place the processed Cα PDBs in `data/Input/`. Python and C rebuild these same inputs independently. For the slides’ native-accuracy and candidate-coverage metrics, pass the directory containing the corresponding original experimental full-atom PDBs to `analysis.py --native`. No native structure is bundled. Each reference file must have **the same filename, residue numbering, insertion codes and chain ID** as its Cα input. Use one protein chain per input file, as in the slides. The analysis maps C's blank single-chain ID back to the input chain.

1. Reconstruct every input with Python:

```bash
python run.py reconstruct --input data/Input --output results/python_output --sidechains --both-modes
```

2. Reconstruct the same inputs independently with C:

```bash
python run_C.py data/Input results/C_output --pulchra reference/pulchra/pulchra --both-modes
```

3. Analyze both outputs against the experimental structures:

```bash
python analysis.py --input data/Input --native /path/to/original_full_atom_PDBs --results results
```

The first two commands preserve input filenames. `--both-modes` writes the kept-Cα reconstruction directly in each output folder and the optimized reconstruction in its `optimized/` subfolder. Each runner writes `run.json` with input hashes, settings and measured runtime. The analysis checks these records so missing results, changed inputs or incompatible settings fail explicitly.

```text
results/
├── python_output/
│   ├── <input>.pdb
│   ├── optimized/<input>.pdb
│   └── run.json
├── C_output/
│   ├── <input>.pdb
│   ├── optimized/<input>.pdb
│   └── run.json
└── analysis/
    ├── REPORT.md
    ├── analysis.png
    ├── summary.json
    ├── proteins.csv
    ├── python_vs_c.csv
    └── candidate_residues.csv
```

The full dataset is **not bundled**; `data/data_link.txt` contains its download link. To reproduce the slides' numerical totals, use the same 300 Test proteins sampled with seed 1234 and their native structures. This repository does not contain the original 300-file selection list. Other inputs produce their own measured results; no published percentages are hard-coded.

### Included Cα-only demo

The bundled demo contains only Cα coordinates, so it supports reconstruction:

```bash
python run.py reconstruct --input data/demo/Input --output results/python_output --sidechains --both-modes
python run_C.py data/demo/Input results/C_output --pulchra reference/pulchra/pulchra --both-modes
```

The full slides analysis requires the matching original full-atom structures. Cα-only inputs and rebuilt Python/C outputs cannot establish experimental χ1 accuracy, side-chain RMSD or candidate coverage.

Use separate `--output`, C results and analysis `--results` paths when keeping several datasets. Reusing an output folder replaces same-named results; the analysis uses only files in the specified input folder.

## Analysis definitions

`analysis.py` is marked `written by codex` and implements the slides' analysis:

- **Python/C agreement:** compare matching heavy atoms directly, without alignment, for both kept and optimized Cα. Report mean/median per-protein RMSD, atom-set differences, identical Cα and large atom differences. C uses `-h -o -z` to disable hydrogen output, excluded-volume correction and chirality correction; Python correction is off for this comparison.
- **Native accuracy:** optimize Cα, then compare Python before and after the team's C7 side-chain correction. Fit N/CA/C/O to the experimental backbone once and apply that transform to the side chains. Report backbone/side-chain RMSD, χ1 accuracy and clashes. The team's correction is distinct from C PULCHRA's correction.
- **Candidate diagnosis:** score every placed conformer of the **nearest bin**, before correction, using the same backbone transform. Classify each eligible residue as `selected_correct`, `recoverable_selection_error` (present, not selected) or `uncovered`. Thresholds are side-chain RMSD ≤ 1 Å and circular χ1 error ≤ 40°. χ1 uses N–CA–CB–CG (OG/SG/OG1/CG1 where appropriate); GLY/ALA have no χ1, and GLY has no heavy side chain. Missing atoms or degenerate geometry are excluded with explicit status counts.
- **Selection versus coverage:** compare selected χ1 with the best candidate, the first candidate in the native χ1 well (falling back to the original selection), and the best fixed −60°/+60°/180° guess per residue type. Summarize diagnoses by residue type, pool size and number of χ angles; PRO is excluded from the χ-angle-count chart. Repeat the RMSD diagnosis at 0.5, 1.0, 1.5 and 2.0 Å.
- **Runtime:** summarize the same input set in both modes. Python timing excludes interpreter startup, library loading and PDB I/O; C timing includes process startup. Machine speed, cache state and sample size affect results.

RMSDs are means over proteins; χ1 accuracy and diagnosis fractions pool eligible residues. Matching uses exact heavy-atom names without symmetry swaps. Clashes use distance < 1.6 Å, exclude backbone–backbone pairs and the bonded/intra-side-chain exclusions defined in `pypulchra/clashes.py`. “Uncovered” refers to the retrieved, placed pool; backbone placement can contribute.

Candidate coordinates cannot be recovered from finished PDBs. The third command therefore reruns Python once per input to expose optimized pre-correction candidates and perform C7 correction, then verifies the reconstructed selection against the saved optimized output. It does not rerun C. For large inputs this adds computation time.

## Other uses and tests

Single-file backbone reconstruction remains available:

```bash
python run.py reconstruct --input data/demo/Input/y7_1ubq_ca.pdb --output results/1ubq_backbone.pdb
```

Add `--sidechains` for all heavy atoms, `--optimize-ca` for Cα optimization, and `--correct-sidechains` (with `--sidechains`) for the team's correction. Without `--both-modes`, each runner performs only the requested mode.

```python
from pypulchra.function import read_ca_record
from pypulchra.reconstruct import capture_candidate_trace
from pypulchra.stages import ReconstructionEngine

records = capture_candidate_trace(ReconstructionEngine(),
    read_ca_record('data/demo/Input/y7_1ubq_ca.pdb'),
    {'correct_sidechains': False}, 'nearest_bin')
print(records[0]['residue_key'], records[0]['selected_id'])
```

Run the tests from this directory:

```bash
python -m pytest -q tests
```

C integration tests run when `pulchra` is on `PATH`. Passing these tests and the included demo does not establish correctness on every possible PDB or exact equivalence of Python/C optimization for the full dataset.
