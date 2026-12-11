"""Summarize saved benchmark measurements as JSON and Markdown.

AI-authored (Claude). Standard library only; every number is recomputed from proteins.csv,
candidate_residues.csv and python_vs_c/comparison.csv.

Human reviewer: pending team review.
Usage: python tools/summarize_saved_300.py INPUT_DIR [OUTPUT_DIR]
"""
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

CHI1_THRESHOLD = 40.0
RMSD_THRESHOLDS = (0.5, 1.0, 1.5, 2.0)
LABELS = ('selected_correct', 'recoverable_selection_error', 'uncovered')


def spread(values):
    """Return the mean, median and range of nonempty measurements."""
    values = sorted(values)
    return dict(mean=statistics.fmean(values), median=statistics.median(values), min=values[0], max=values[-1])


def label_counts(labels):
    """Counts and fractions of the three diagnosis labels, plus coverage."""
    counts = Counter(labels)
    total = sum(counts.values())
    covered = counts['selected_correct'] + counts['recoverable_selection_error']
    return dict(eligible=total, counts={k: counts[k] for k in LABELS},
                fractions={k: counts[k] / total for k in LABELS},
                coverage=covered / total,
                selection_error_given_covered=counts['recoverable_selection_error'] / covered)


def classify(selected, best, threshold):
    """Assign a diagnosis from the selected and lowest candidate errors."""
    if selected <= threshold:
        return 'selected_correct'
    return 'recoverable_selection_error' if best <= threshold else 'uncovered'


def pool_bucket(n):
    """Group candidate pools of size eight and above for the summary."""
    return str(n) if n <= 7 else '8+'


def protein_summary(rows):
    """Aggregate accuracy and correction metrics from successful reconstructions."""
    ok = [r for r in rows if r['status'] == 'ok']
    number = lambda r, k: float(r[k])
    stages = {}
    for stage in ('selected', 'corrected'):
        eligible = sum(int(r['chi1_eligible']) for r in ok)
        correct = sum(int(r[f'{stage}_chi1_correct']) for r in ok)
        clashes = [int(r[f'{stage}_clashes']) for r in ok]
        stages[stage] = dict(
            backbone_rmsd=spread([number(r, f'{stage}_backbone_rmsd') for r in ok]),
            sidechain_rmsd=spread([number(r, f'{stage}_sidechain_rmsd') for r in ok]),
            all_heavy_rmsd=spread([number(r, f'{stage}_all_heavy_rmsd') for r in ok]),
            pooled_chi1_accuracy=correct / eligible, chi1_correct=correct, chi1_eligible=eligible,
            total_clashes=sum(clashes), proteins_without_clashes=sum(c == 0 for c in clashes))
    delta = [number(r, 'corrected_sidechain_rmsd') - number(r, 'selected_sidechain_rmsd') for r in ok]
    return dict(
        proteins=len(rows), succeeded=len(ok), failed=[r['protein'] for r in rows if r['status'] != 'ok'],
        residues=sum(int(r['n_residues']) for r in ok), chain_length=spread([int(r['n_residues']) for r in ok]),
        ca_max_shift=spread([number(r, 'ca_max_shift') for r in ok]),
        python_atoms_missing_in_native=sum(int(r['python_atoms_missing_in_native']) for r in ok),
        native_atoms_missing_in_python=sum(int(r['native_atoms_missing_in_python']) for r in ok),
        seconds_total=sum(number(r, 'seconds') for r in ok), **stages,
        correction=dict(
            sidechain_rmsd_improved=sum(d < -1e-10 for d in delta),
            sidechain_rmsd_worsened=sum(d > 1e-10 for d in delta),
            sidechain_rmsd_unchanged=sum(abs(d) <= 1e-10 for d in delta),
            residues_changed=sum(int(r['residues_changed_by_correction']) for r in ok),
            clash_reduction=1 - stages['corrected']['total_clashes'] / stages['selected']['total_clashes']))


def compare_summary(rows):
    """The port against the C program, for both settings, and the C program's own accuracy for reference."""
    ok = [r for r in rows if r['status'] == 'ok']
    out = dict(proteins=len(rows), succeeded=len(ok), failed=[r['protein'] for r in rows if r['status'] != 'ok'])
    for mode in ('kept', 'opt'):
        value = lambda r, k: float(r[f'{mode}_{k}'])
        worst = max(ok, key=lambda r: value(r, 'all_max'))
        out[mode] = dict(
            atoms=sum(int(r[f'{mode}_matched_atoms']) for r in ok),
            unmatched_atoms=sum(int(r[f'{mode}_c_only_atoms']) + int(r[f'{mode}_python_only_atoms']) for r in ok),
            ca_identical=sum(value(r, 'ca_max') == 0 for r in ok),
            ca_within_0p01=sum(value(r, 'ca_max') <= 0.01 for r in ok),
            ca_rmsd=spread([value(r, 'ca_rmsd') for r in ok]), ca_max=max(value(r, 'ca_max') for r in ok),
            backbone_rmsd=spread([value(r, 'backbone_rmsd') for r in ok]),
            all=dict(mean_rmsd=statistics.fmean(value(r, 'all_rmsd') for r in ok),
                     median_rmsd=statistics.median(value(r, 'all_rmsd') for r in ok),
                     max_rmsd=max(value(r, 'all_rmsd') for r in ok)),
            proteins_within_0p01=sum(value(r, 'all_max') <= 0.01 for r in ok),
            proteins_within_0p05=sum(value(r, 'all_max') <= 0.05 for r in ok),
            proteins_with_atom_over_1A=sum(value(r, 'all_max') > 1 for r in ok),
            atoms_over_1A=sum(int(r[f'{mode}_atoms_over_1A']) for r in ok),
            largest_atom_difference=value(worst, 'all_max'), largest_atom_difference_protein=worst['protein'])
    eligible = sum(int(r['c_default_chi1_eligible']) for r in ok)
    out['c_reference'] = dict(
        note='C PULCHRA against the native structures, CA optimization on: with its own corrections (default) '
             'and with them switched off (-o -z)',
        default=dict(backbone_rmsd=spread([float(r['c_default_backbone_rmsd']) for r in ok]),
                     sidechain_rmsd=spread([float(r['c_default_sidechain_rmsd']) for r in ok]),
                     pooled_chi1_accuracy=sum(int(r['c_default_chi1_correct']) for r in ok) / eligible,
                     total_clashes=sum(int(r['c_default_clashes']) for r in ok)),
        uncorrected=dict(sidechain_rmsd=spread([float(r['c_uncorrected_sidechain_rmsd']) for r in ok]),
                         total_clashes=sum(int(r['c_uncorrected_clashes']) for r in ok)))
    return out


def candidate_summary(path, n_proteins):
    """Aggregate the per-residue errors by threshold, residue type and pool size."""
    chi1_status, rmsd_status = Counter(), Counter()
    chi1_labels, rmsd_labels = [], []
    sensitivity = {t: Counter() for t in RMSD_THRESHOLDS}
    by_type = defaultdict(lambda: dict(chi1=Counter(), rmsd=Counter(), pool=0, residues=0,
                                       corrected_chi1=0, wells=Counter()))
    by_pool = defaultdict(lambda: dict(chi1=Counter(), rmsd=Counter()))
    well_available = well_correct = corrected_correct = fallback = 0
    selected_rmsd = best_rmsd = corrected_rmsd = 0.0
    changed = Counter()                          # residues moved by correction: chi1 right -> wrong and so on
    residues = 0
    with open(path, newline='', encoding='utf-8') as handle:
        for r in csv.DictReader(handle):
            residues += 1
            chi1_status[r['chi1_status']] += 1
            rmsd_status[r['rmsd_status']] += 1
            kind, n = by_type[r['residue_name']], int(r['n_candidates'])
            kind['residues'] += 1
            kind['pool'] += n
            if r['rmsd_status'] == 'eligible':
                chosen, best = float(r['selected_rmsd']), float(r['best_rmsd'])
                rmsd_labels.append(r['rmsd_label'])
                kind['rmsd'][r['rmsd_label']] += 1
                by_pool[pool_bucket(n)]['rmsd'][r['rmsd_label']] += 1
                selected_rmsd += chosen
                best_rmsd += best
                corrected_rmsd += float(r['corrected_rmsd'])
                for threshold in RMSD_THRESHOLDS:
                    sensitivity[threshold][classify(chosen, best, threshold)] += 1
            if r['chi1_status'] == 'eligible':
                chi1_labels.append(r['chi1_label'])
                kind['chi1'][r['chi1_label']] += 1
                by_pool[pool_bucket(n)]['chi1'][r['chi1_label']] += 1
                native = float(r['native_chi1'])
                # Baseline that ignores the structure: one fixed angle per residue type (see chi1_oracles).
                for centre in (60.0, 180.0, -60.0):
                    kind['wells'][centre] += abs((native - centre + 180.0) % 360.0 - 180.0) <= CHI1_THRESHOLD
                available = r['native_well_available'] == '1'
                well_available += available
                fallback += not available
                well_correct += float(r['native_well_first_error']) <= CHI1_THRESHOLD
                after = float(r['corrected_chi1_error']) <= CHI1_THRESHOLD
                corrected_correct += after
                kind['corrected_chi1'] += after
                if r['changed_by_correction'] == '1':
                    before = float(r['selected_chi1_error']) <= CHI1_THRESHOLD
                    changed[('right' if before else 'wrong') + '_to_' + ('right' if after else 'wrong')] += 1

    chi1, rmsd = label_counts(chi1_labels), label_counts(rmsd_labels)
    chi1['status_counts'], rmsd['status_counts'] = dict(chi1_status), dict(rmsd_status)
    table = lambda counter: dict(of=sum(counter.values()), **{k: counter[k] for k in LABELS})
    return dict(
        proteins=n_proteins, residues=residues, candidate_scope='nearest_bin',
        stage='before side-chain correction',
        alignment='One N/CA/C/O backbone fit; the same transform scores every candidate',
        warning='Uncovered refers to this placed candidate pool, not the complete library; '
                'backbone placement can contribute.',
        chi1_threshold_deg=CHI1_THRESHOLD, sidechain_rmsd_threshold_angstrom=1.0, chi1=chi1, rmsd=rmsd,
        chi1_oracles=dict(
            selected_accuracy=chi1['fractions']['selected_correct'], best_candidate_accuracy=chi1['coverage'],
            native_well_first_with_fallback_accuracy=well_correct / chi1['eligible'],
            native_well_available=well_available, fallback_count=fallback,
            # always answering each residue type's best single angle among +60, 180 and -60 degrees
            commonest_well_per_residue_type_accuracy=sum(max(k['wells'].values()) for k in by_type.values()
                                                          if k['wells']) / chi1['eligible'],
            after_correction_accuracy=corrected_correct / chi1['eligible']),
        rmsd_oracle=dict(mean_residue_selected_rmsd=selected_rmsd / rmsd['eligible'],
                         mean_residue_best_rmsd=best_rmsd / rmsd['eligible'],
                         mean_residue_corrected_rmsd=corrected_rmsd / rmsd['eligible']),
        rmsd_sensitivity={str(t): {k: dict(count=c[k], fraction=c[k] / rmsd['eligible']) for k in LABELS}
                          for t, c in sensitivity.items()},
        correction_chi1_changes=dict(changed),
        by_residue_type={name: dict(residues=k['residues'], mean_candidates=k['pool'] / k['residues'],
                                    chi1=table(k['chi1']), rmsd=table(k['rmsd']),
                                    corrected_chi1_correct=k['corrected_chi1'])
                         for name, k in sorted(by_type.items())},
        by_pool_size={size: dict(chi1=table(k['chi1']), rmsd=table(k['rmsd']))
                      for size, k in sorted(by_pool.items())})


def report(summary, candidates, compare, timing=None):
    """Format the reconstructed benchmark statistics as a Markdown report."""
    pc = lambda x: f'{100 * x:.1f}%'
    sel, cor, fix = summary['selected'], summary['corrected'], summary['correction']
    lines = [
        f"# Test-set evaluation ({summary['succeeded']} proteins)", '',
        f"Proteins: {summary['split']}. {summary['proteins']} proteins, "
        f"{summary['residues']:,} residues (chain length {summary['chain_length']['min']}-"
        f"{summary['chain_length']['max']}, median {summary['chain_length']['median']:.0f}). "
        f"{len(summary['failed'])} runs failed.", '',
        f"Code: PyPULCHRA_eval `{summary['code']}`. Settings: CA optimization on, nearest-bin candidates, "
        'first-conformer selection, then the C7 correction (cutoff 2.0 A, up to 3 passes). Each structure is '
        'superposed on the native once, on N/CA/C/O; side-chain RMSD and every candidate use that one fit.', '',
        '## Accuracy against the native structures', '',
        '| | Before correction | After C7 correction |', '|---|---:|---:|',
        f"| Backbone RMSD, mean per protein | {sel['backbone_rmsd']['mean']:.3f} A | {cor['backbone_rmsd']['mean']:.3f} A |",
        f"| Side-chain RMSD, mean per protein | {sel['sidechain_rmsd']['mean']:.3f} A | {cor['sidechain_rmsd']['mean']:.3f} A |",
        f"| All-heavy-atom RMSD, mean per protein | {sel['all_heavy_rmsd']['mean']:.3f} A | {cor['all_heavy_rmsd']['mean']:.3f} A |",
        f"| chi1 within 40 deg, pooled over {sel['chi1_eligible']:,} residues | {pc(sel['pooled_chi1_accuracy'])} | {pc(cor['pooled_chi1_accuracy'])} |",
        f"| Clashes (pairs under 2.0 A, C7 exclusions) | {sel['total_clashes']:,} | {cor['total_clashes']:,} |", '',
        f"Correction removes {pc(fix['clash_reduction'])} of the clashes and moves {fix['residues_changed']:,} "
        f"residues. Side-chain RMSD improves in {fix['sidechain_rmsd_improved']} proteins, worsens in "
        f"{fix['sidechain_rmsd_worsened']} and is unchanged in {fix['sidechain_rmsd_unchanged']}. "
        f"chi1 of the moved residues: {candidates['correction_chi1_changes']}.", '',
        '## Candidate diagnosis (before correction)', '',
        '| | chi1 error <= 40 deg | Side-chain RMSD <= 1 A |', '|---|---:|---:|']
    names = dict(selected_correct='Selected correctly', recoverable_selection_error='Present, but not selected',
                 uncovered='Absent from this pool')
    for key in LABELS:
        lines.append(f"| {names[key]} | {pc(candidates['chi1']['fractions'][key])} | {pc(candidates['rmsd']['fractions'][key])} |")
    oracle = candidates['chi1_oracles']
    lines += [f"| Eligible residues | {candidates['chi1']['eligible']:,} | {candidates['rmsd']['eligible']:,} |", '',
              f"chi1 baselines: commonest well per residue type {pc(oracle['commonest_well_per_residue_type_accuracy'])}, "
              f"PULCHRA's first conformer {pc(oracle['selected_accuracy'])}, first conformer in the native well "
              f"{pc(oracle['native_well_first_with_fallback_accuracy'])}, best candidate {pc(oracle['best_candidate_accuracy'])}. "
              f"Mean per-residue side-chain RMSD: selected {candidates['rmsd_oracle']['mean_residue_selected_rmsd']:.3f} A, "
              f"best candidate {candidates['rmsd_oracle']['mean_residue_best_rmsd']:.3f} A.", '',
              '| RMSD threshold | Selected correctly | Present, not selected | Absent |', '|---|---:|---:|---:|']
    for threshold, row in candidates['rmsd_sensitivity'].items():
        lines.append(f"| {threshold} A | " + ' | '.join(pc(row[k]['fraction']) for k in LABELS) + ' |')
    lines += ['', '| Pool size | Residues (chi1) | chi1 selected | chi1 present, not selected | chi1 absent | RMSD absent |',
              '|---|---:|---:|---:|---:|---:|']
    for size, row in candidates['by_pool_size'].items():
        c, r = row['chi1'], row['rmsd']
        if c['of']:
            lines.append(f"| {size} | {c['of']:,} | {pc(c['selected_correct'] / c['of'])} | "
                         f"{pc(c['recoverable_selection_error'] / c['of'])} | {pc(c['uncovered'] / c['of'])} | "
                         f"{pc(r['uncovered'] / r['of'])} |")
    lines += ['', '| Residue | Mean candidates | chi1 selected | chi1 present, not selected | chi1 absent | RMSD absent |',
              '|---|---:|---:|---:|---:|---:|']
    for name, row in candidates['by_residue_type'].items():
        c, r = row['chi1'], row['rmsd']
        chi = (f"{pc(c['selected_correct'] / c['of'])} | {pc(c['recoverable_selection_error'] / c['of'])} | "
               f"{pc(c['uncovered'] / c['of'])}") if c['of'] else '- | - | -'
        absent = pc(r['uncovered'] / r['of']) if r['of'] else '-'
        lines.append(f"| {name} | {row['mean_candidates']:.1f} | {chi} | {absent} |")
    if compare:
        lines += ['', '## Python port against C PULCHRA', '',
                  'Same CA input, corrections off in both (C: `-o -z`), no alignment; Python coordinates rounded to '
                  'the three decimals of the C PDB file.', '',
                  '| | CA kept (`-c`) | CA optimized |', '|---|---:|---:|']
        kept, opt = compare['kept'], compare['opt']
        rows = [('Proteins', lambda m: f"{compare['succeeded']}"),
                ('Atoms compared', lambda m: f"{m['atoms']:,}"),
                ('Atoms in only one output', lambda m: f"{m['unmatched_atoms']}"),
                ('Proteins with identical CA', lambda m: f"{m['ca_identical']}"),
                ('Largest CA difference', lambda m: f"{m['ca_max']:.3f} A"),
                ('All-atom RMSD, mean per protein', lambda m: f"{m['all']['mean_rmsd']:.4f} A"),
                ('All-atom RMSD, median', lambda m: f"{m['all']['median_rmsd']:.4f} A"),
                ('Proteins with every atom within 0.01 A', lambda m: f"{m['proteins_within_0p01']}"),
                ('Proteins with an atom over 1 A apart', lambda m: f"{m['proteins_with_atom_over_1A']}"),
                ('Largest atom difference', lambda m: f"{m['largest_atom_difference']:.2f} A ({m['largest_atom_difference_protein']})")]
        lines += [f'| {label} | {show(kept)} | {show(opt)} |' for label, show in rows]
        ref = compare['c_reference']
        lines += ['', f"C PULCHRA itself against the native structures (CA optimized): side-chain RMSD "
                  f"{ref['uncorrected']['sidechain_rmsd']['mean']:.3f} A and {ref['uncorrected']['total_clashes']:,} clashes "
                  f"with corrections off; {ref['default']['sidechain_rmsd']['mean']:.3f} A, "
                  f"{ref['default']['total_clashes']:,} clashes and chi1 {pc(ref['default']['pooled_chi1_accuracy'])} "
                  'with its own excluded-volume and chirality corrections.']
    if timing:
        kept, opt = timing['kept'], timing['optimized']
        lines += ['', '## Run time', '',
                  f"{timing['proteins']} proteins (mean {timing['mean_residues']:.0f} residues), one at a time on one "
                  'core, corrections off in both programs. C wall-clock time includes starting the process; Python '
                  f"time leaves out starting the interpreter and loading the tables ({timing['python_library_load_s']:.1f} s, once).", '',
                  '| Mean per protein | CA kept | CA optimized |', '|---|---:|---:|',
                  f"| C, wall clock | {kept['c_wall_mean_s']:.3f} s | {opt['c_wall_mean_s']:.3f} s |",
                  f"| C, as PULCHRA reports | {kept['c_reported_mean_s']:.3f} s | {opt['c_reported_mean_s']:.3f} s |",
                  f"| Python | {kept['python_mean_s']:.2f} s | {opt['python_mean_s']:.2f} s |",
                  f"| Python / C wall clock | {kept['ratio_to_c_wall']:.0f}x | {opt['ratio_to_c_wall']:.0f}x |"]
    return '\n'.join(lines) + '\n'


def main():
    """Read one set of recorded measurements and write its summaries."""
    folder = Path(sys.argv[1])
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else folder
    (output / 'python_vs_c').mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(folder / 'proteins.csv', newline='', encoding='utf-8')))
    summary = protein_summary(rows)
    meta = json.loads((folder / 'run.json').read_text()) if (folder / 'run.json').exists() else {}
    summary.update(split=meta.get('split', 'Test'), code=meta.get('code', 'unknown'), settings=meta.get('settings'))
    candidates = candidate_summary(folder / 'candidate_residues.csv', summary['succeeded'])
    compare = None
    if (folder / 'python_vs_c' / 'comparison.csv').exists():
        compare = compare_summary(list(csv.DictReader(
            open(folder / 'python_vs_c' / 'comparison.csv', newline='', encoding='utf-8'))))
        (output / 'python_vs_c' / 'summary.json').write_text(json.dumps(compare, indent=1) + '\n', encoding='utf-8')
    (output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
    (output / 'candidate_summary.json').write_text(json.dumps(candidates, indent=1) + '\n', encoding='utf-8')
    timing_path = folder / 'python_vs_c' / 'timing.json'
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else None
    text = report(summary, candidates, compare, timing)
    (output / 'ANALYSIS.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
