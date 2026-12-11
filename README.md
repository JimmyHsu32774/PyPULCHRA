# Auditing PULCHRA

### Research Question and Problem Context

PULCHRA is an algorithm that uses backbone and side chain rotamer statistical libraries to reconstruct the full-atom protein from a reduced protein representation. The libraries were created based on 1351 high quality crystallographic protein structures with resolution better than 2.0 A, clustered at a level of 35% sequence identity. (Add info about inaccurarcy of PULCHRA separate from our results)

For our project we reimplemented PULCHRA in Python to be able to output intermediate results and better understand the algorithm. The intermediate results are used to determine which rotamers are incorrect and why PULCHRA chooses the wrong conformation for a rotamer.

### Running PyPulchra

Rebuild a protein backbone from C-alpha coordinates. Run these commands from the `PyPULCHRA_eval-main` directory.

Create the environment once. On your next run, just activate it.

```bash
conda create -n pypulchra python=3.12 numpy scipy pytest
conda activate pypulchra
```

### Build PULCHRA for the C runner

The Python reconstruction can run on its own. To run the C comparison, compile PULCHRA once for your platform. With a Unix-style C compiler, run these commands from a separate directory.

```bash
git clone https://github.com/euplotes/pulchra.git
cd pulchra
cc -O3 -o pulchra pulchra.c pulchra_data.c -lm
```

Put the directory containing `pulchra` (`pulchra.exe` on Windows) on your `PATH`, or pass the executable's path to the runner from the PyPULCHRA project directory.

```bash
python run_C.py data/demo/Input data/demo/output/C --pulchra "/path/to/pulchra"
```

**To enable Cα optimization**, check the default in `pulchra.c` before compiling. In upstream revision `23a3e4a`, change `int _PRESERVE = 1;` to `int _PRESERVE = 0;` and run the same compiler command. This enables both modes in one executable. The runner passes `-c` to keep the input Cα positions and omits it for `--optimize-ca`. If the executable reports that it preserves input coordinates during an optimization run, the runner stops before writing that result. [Upstream optimizer condition](https://github.com/euplotes/pulchra/blob/23a3e4afc01ab48fe81e5d4a8d5902352d8f0977/pulchra.c#L3636)

### Run the 1UBQ demo

These commands keep the input C-alpha coordinates.

```bash
python run.py reconstruct --input data/demo/Input/y7_1ubq_ca.pdb --output data/demo/output/1ubq_backbone.pdb
python run_C.py data/demo/Input data/demo/output/C
```

With an optimization-enabled C build, add `--optimize-ca` to both commands to optimize the same trace before reconstruction.

```bash
python run.py reconstruct --input data/demo/Input/y7_1ubq_ca.pdb --output data/demo/output/1ubq_backbone_optimized.pdb --optimize-ca
python run_C.py data/demo/Input data/demo/output/C_optimized --optimize-ca
```

Compare the CA atoms in `1ubq_backbone_optimized.pdb` and `C_optimized/y7_1ubq_ca.pdb` under `data/demo/output/`. The C runner keeps the input filename and also rebuilds side chains. For 1UBQ, its blank chain field corresponds to chain A.

### Rebuild side chains

Add `--sidechains` to rebuild all heavy atoms. The default still writes only the backbone.

```bash
python run.py reconstruct --input data/demo/Input/y7_1ubq_ca.pdb --output results/1ubq_full.pdb --sidechains
```

Add `--optimize-ca` for CA optimization. Add `--correct-sidechains` to run the team's C7 correction. Correction is off by default; C7 has not been shown to match the original C correction.

To inspect which candidates were available and selected, use J7. This runs the reconstruction once and returns the pre-correction candidate records.

```python
from pypulchra.function import read_ca_record
from pypulchra.reconstruct import capture_candidate_trace
from pypulchra.stages import ReconstructionEngine

ca = read_ca_record("data/demo/Input/y7_1ubq_ca.pdb")
engine = ReconstructionEngine()
records = capture_candidate_trace(engine, ca, {"correct_sidechains": False}, "nearest_bin")
print(records[0]["residue_key"], records[0]["selected_id"])
```

### Use another PDB

```bash
python run.py reconstruct --input data/Input/108L_A.pdb --output results/108L_A.pdb
```

### Run a whole folder

To compare optimized results for a whole folder, use the same input directory for both runs. Each output keeps its input filename.

```bash
for pdb in data/Input/*.pdb; do
  python run.py reconstruct --input "$pdb" --output "results/Python_optimized/$(basename "$pdb")" --optimize-ca
done
python run_C.py data/Input results/C_optimized --optimize-ca
```

For a run with optimization off, omit `--optimize-ca` from both commands and use `results/Python/` and `results/C/` as the output directories.

Run the tests with `python -m pytest -q tests`.
