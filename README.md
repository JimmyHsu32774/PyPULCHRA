# PyPULCHRA: Auditing Side-Chain Reconstruction from Cα Traces

When PULCHRA reconstructs a side chain from a Cα trace, does it miss because it picks the wrong candidate or because the pool has no close match? We reimplemented PULCHRA in Python, checked its output against the original C program, and scored the candidates it considered against experimental structures.

[Quick start](#quick-start) · [Results](#what-we-found) · [Scientific documentation (PDF)](docs/PyPULCHRA_Documentation.pdf) · **[Presentation (highly recommended)](https://02601-slides.pages.dev/talks/pypulchra-5min/)**

## What we found

Across 300 proteins, the Python and C outputs differed by **0.003 Å** on average when both kept the input Cα positions. In a separate comparison with experimental structures, using Cα optimization and before clash correction, the average RMSD was **0.46 Å for the backbone** and **2.37 Å for side chains**.

![Python and C output agreement, runtime, reconstruction accuracy, and the effect of clash correction](docs/figures/slides_agreement_accuracy.png)

We used the experimental structures to score every placed candidate. This gives an *oracle* that asks how well we could do if we always picked the closest candidate from the same pool.

![Three cases for a side-chain candidate pool: selected correctly, a close candidate was missed, and no candidate was close enough](docs/figures/slides_candidate_cases.png)

The initial selection got the first side-chain angle (χ₁) within 40° for **59.7%** of eligible residues. The oracle reached **91.9%**. For the whole side chain, **34%** of eligible residues had no candidate within 1 Å of the experimental coordinates. Better selection could recover many χ₁ angles, while recovering the full side chain often requires a better candidate pool.

## Quick start

Clone this repository and run the commands below from its root. Use a fresh Python 3.12 environment. The [requirements file](requirements.txt) lists NumPy, SciPy, Matplotlib and pytest.

```bash
git clone https://github.com/JimmyHsu32774/PyPULCHRA.git
cd PyPULCHRA
python -m pip install -r requirements.txt
python tools/demo_1ubq.py
python analysis_saved.py
```

The two Python examples run independently. Their inputs are included here, so neither command requires a C compiler or a separate data download.

### Rebuild 1UBQ and score it against experiment

`python tools/demo_1ubq.py` reads the bundled 76-position Cα trace and experimental ubiquitin structure. It rebuilds 602 heavy atoms and writes `selected.pdb`, `corrected.pdb`, `summary.json` and `candidate_residues.csv` to `results/demo_1ubq/`.

Expect backbone RMSD of about **0.374 Å** and side-chain RMSD of **1.991 Å** before correction and **1.722 Å** after correction. At the 1 Å side-chain threshold, 27 residues were selected correctly, 12 had an acceptable candidate that was missed, and 31 had no acceptable candidate in the placed pool.

### Regenerate the main presentation plots

`python analysis_saved.py` recomputes the benchmark statistics from the bundled 300-protein CSVs, checks the headline values against the presentation, and writes fresh reports and plots under `results/slide_reproduction/`. The generated plots are in its `figures/` subdirectory.

| Output | What it shows |
| --- | --- |
| `01_agreement_accuracy.png` | Python/C agreement and backbone versus side-chain accuracy against experiment |
| `02_oracle_diagnosis.png` | How often a closer side chain was available in the candidate pool |
| `03_correction_timing.png` | Clash counts before and after correction and recorded Python/C runtimes |
| `04_selection_and_coverage.png` | χ₁ accuracy by selection rule and coverage by side-chain torsion count |

The benchmark uses the original saved measurements, including timing for 30 proteins. The molecular panels reused in the PDF are included under [`docs/figures/`](docs/figures/), along with their provenance. The historical benchmark used a **2.0 Å** C7 cutoff. The current code and the 1UBQ demo use **1.6 Å**.

## Compare a fresh 1UBQ run with C PULCHRA

Build the reference executable once. From the project root, fetch the pinned C source:

```bash
git clone https://github.com/euplotes/pulchra.git reference/pulchra
git -C reference/pulchra checkout 23a3e4afc01ab48fe81e5d4a8d5902352d8f0977
```

In `reference/pulchra/pulchra.c`, change the initial declaration `int _PRESERVE = 1;` to `int _PRESERVE = 0;` so the executable can optimize Cα coordinates. On macOS or Linux, compile with:

```bash
cc -std=gnu89 -O3 -o reference/pulchra/pulchra reference/pulchra/pulchra.c reference/pulchra/pulchra_data.c -lm
```

On Windows, use a compatible compiler and pass the `.exe` path to `--pulchra`. With MSVC, compile both `.c` files with `/D_USE_MATH_DEFINES` and add an empty `sys/time.h` on the include path if the compiler cannot find that header.

```bash
python run.py reconstruct --input data/demo/Input --output results/python_output --sidechains --both-modes
python run_C.py data/demo/Input results/C_output --pulchra reference/pulchra/pulchra --both-modes
python -X utf8 analysis.py --input data/demo/Input --native data/demo/native --results results
```

The runners write kept-Cα outputs at the top level of their output folders and optimized results in `optimized/`. Both record input hashes and settings in `run.json`. The analysis checks those records and writes `REPORT.md`, `analysis.png`, and CSV and JSON results under `results/analysis/`. Use the same three commands for your own single-chain inputs by changing the input and native directories. Each native structure must have the same filename as its corresponding trace.

## Other uses and tests

To reconstruct only a backbone:

```bash
python run.py reconstruct --input data/demo/Input/y7_1ubq_ca.pdb --output results/1ubq_backbone.pdb
```

Add `--sidechains` for all heavy atoms, `--optimize-ca` to optimize the trace, and `--correct-sidechains` with `--sidechains` to enable C7. To inspect the nearest-bin candidates:

```python
from pypulchra.function import read_ca_record
from pypulchra.reconstruct import capture_candidate_trace
from pypulchra.stages import ReconstructionEngine

records = capture_candidate_trace(
    ReconstructionEngine(),
    read_ca_record('data/demo/Input/y7_1ubq_ca.pdb'),
    {'correct_sidechains': False},
    'nearest_bin',
)
print(records[0]['residue_key'], records[0]['selected_id'])
```

Run the tests with `python -m pytest -q tests`.

## Data and credits

- Method and tables: [Rotkiewicz and Skolnick, PULCHRA (2008)](https://doi.org/10.1002/jcc.20906) and the [pinned C implementation](https://github.com/euplotes/pulchra/tree/23a3e4afc01ab48fe81e5d4a8d5902352d8f0977).
- Demo structure: [RCSB PDB entry 1UBQ](https://www.rcsb.org/structure/1UBQ).
- Full historical reconstruction: the [external PDB dataset](data/data_link.txt), [300 input IDs](results/saved_300/sample.txt), and [recorded code revisions and settings](results/saved_300/run.json).
- Authorship is recorded in the source. AI helped write integration code, tests, the demo and the scripts that aggregate and plot the saved results.
