"""Reproduce the five-minute slides' analysis on the supplied proteins.

written by codex
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from pypulchra.evaluate import _compare_structures, classify_selection, evaluate_pools, summarize_recovery
from pypulchra.function import (angular_error_deg, coordinate_rmsd, dihedral_degrees,
                               parse_pdb_atoms, pdb_paths, read_ca_record)
from pypulchra.reconstruct import _find_clashes
from pypulchra.clashes import build_excluded_pairs
from pypulchra.stages import ReconstructionEngine

LABELS = ('selected_correct', 'recoverable_selection_error', 'uncovered')
GAMMA = dict(SER='OG', CYS='SG', THR='OG1', VAL='CG1', ILE='CG1')
NCHI = dict(ALA=0, SER=1, CYS=1, THR=1, VAL=1, ASP=2, ASN=2, LEU=2, ILE=2,
            HIS=2, PHE=2, TYR=2, TRP=2, GLU=3, GLN=3, MET=3, LYS=4, ARG=4)
WELLS = (-60, 60, 180)


def read_structure(path, chain):
    atoms = parse_pdb_atoms(Path(path).read_text().splitlines())
    chains = {a['key'][0] for a in atoms}
    # C drops single-chain IDs. Never guess between multiple native chains.
    if chains == {''}:
        atoms = [dict(a, key=(chain, *a['key'][1:])) for a in atoms]
    atoms = [a for a in atoms if a['key'][0] == chain]
    if not atoms:
        raise ValueError(f'No atoms for chain {chain!r}: {path}')
    return dict(atom_keys=[a['key'] for a in atoms], coords=np.array([a['xyz'] for a in atoms]))


def atom_map(structure):
    return dict(zip(structure['atom_keys'], structure['coords']))


def chi(atoms, residue, name):
    names = ('N', 'CA', 'CB', GAMMA.get(name, 'CG'))
    return dihedral_degrees(*(atoms[residue + (atom,)] for atom in names))


def well(angle):
    return min(WELLS, key=lambda centre: angular_error_deg(angle, centre))


def average(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def csv_write(path, rows):
    import csv
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def score_residues(native, result, protein):
    truth, selected, corrected = map(atom_map, (native, result['selected'], result['corrected']))
    scores = evaluate_pools(native, result, dict(candidate_scope='nearest_bin', threshold=1.0))
    _, rotation, shift = _compare_structures(native, result['selected'], align=True)
    rows = []
    for pool, score in zip(result['candidate_pools'], scores, strict=True):
        residue, name = tuple(pool['residue_key']), pool['residue_name']
        candidates = pool['candidates']
        row = dict(protein=protein, chain=residue[0], number=residue[1], insertion=residue[2],
                   residue_name=name, n_candidates=len(candidates), chi_angles=NCHI.get(name),
                   rmsd_status='not_applicable' if name == 'GLY' else score.get('reason', 'eligible'),
                   chi1_status='not_applicable', rmsd_label=None, chi1_label=None)
        if score['status'] == 'valid':
            keys = [residue + (atom,) for atom in candidates[0]['atom_names']]
            after = coordinate_rmsd([truth[k] for k in keys],
                                   np.array([corrected[k] for k in keys]) @ rotation + shift)
            row.update(rmsd_label=score['label'], selected_rmsd=score['selected_error'],
                       oracle_rmsd=score['oracle_error'], corrected_rmsd=after)
        if name not in ('GLY', 'ALA') and candidates:
            try:
                native_chi = chi(truth, residue, name)
                angles = [chi({**selected, **dict(zip(
                    (residue + (a,) for a in c['atom_names']), c['global_coords']))}, residue, name)
                          for c in candidates]
                errors = [angular_error_deg(native_chi, a) for a in angles]
                chosen = next(i for i, c in enumerate(candidates) if c['id'] == pool['selected_id'])
                post = chi(corrected, residue, name)
                first = next((i for i, a in enumerate(angles) if well(a) == well(native_chi)), chosen)
                row.update(chi1_status='eligible', native_chi1=native_chi, selected_chi1=angles[chosen],
                           corrected_chi1=post, selected_chi1_error=errors[chosen],
                           oracle_chi1_error=min(errors), corrected_chi1_error=angular_error_deg(native_chi, post),
                           native_well_first_correct=errors[first] <= 40,
                           chi1_label=classify_selection(errors[chosen], errors, 40))
            except KeyError:
                row['chi1_status'] = 'missing_atoms'
            except ValueError:
                row['chi1_status'] = 'degenerate_geometry'
        rows.append(row)
    return rows


def summarize(rows):
    summary = {}
    for metric in ('chi1', 'rmsd'):
        valid = [r for r in rows if r[f'{metric}_status'] == 'eligible']
        summary[metric] = summarize_recovery(r[f'{metric}_label'] for r in valid)
        summary[metric]['status_counts'] = dict(Counter(r[f'{metric}_status'] for r in rows))
    return summary


def plot_results(summary, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    fig.suptitle(f"PyPULCHRA — {summary['proteins']} proteins")
    same, accuracy, coverage = summary['parity'], summary['accuracy'], summary['coverage']
    axes[0, 0].bar(['CA kept', 'Optimized'], [same[m]['mean_rmsd'] for m in ('kept', 'optimized')])
    axes[0, 0].set(title='Python vs C (no alignment)', ylabel='Mean protein RMSD (Å)')
    for i, stage in enumerate(('selected', 'corrected')):
        axes[0, 1].bar(np.arange(2) + i * .35, [accuracy[stage][k] if accuracy[stage][k] is not None else np.nan for k in ('backbone', 'sidechain')],
                       width=.35, label=stage)
    axes[0, 1].set(xticks=[.175, 1.175], xticklabels=['Backbone', 'Side chains'], ylabel='Mean protein RMSD (Å)')
    axes[0, 1].legend()
    bottom = np.zeros(2)
    for label in LABELS:
        values = [100 * (coverage[m]['fractions'][label] or 0) for m in ('chi1', 'rmsd')]
        axes[0, 2].bar(['χ1 ≤ 40°', 'Side chain ≤ 1 Å'], values, bottom=bottom, label=label)
        bottom += values
    axes[0, 2].set(ylabel='Eligible residues (%)', ylim=(0, 100))
    axes[0, 2].legend(fontsize=6)
    axes[1, 0].bar(['Commonest χ1', 'Selected', 'Best in pool'],
                   [100 * summary['chi1_oracles'][k] if summary['chi1_oracles'][k] is not None else np.nan for k in ('commonest', 'selected', 'best')])
    axes[1, 0].set(ylabel='χ1 correct (%)', ylim=(0, 100))
    groups = {k: g for k, g in summary['by_pool_size'].items() if g['chi1']['eligible']}
    axes[1, 1].plot(list(groups), [100 * (g['chi1']['fractions']['recoverable_selection_error'] or 0)
                                  for g in groups.values()], 'o-')
    axes[1, 1].set(title='Right χ1 present, but not selected', xlabel='Candidates per residue',
                   ylabel='Residues in this group (%)', xticks=range(len(groups)),
                   xticklabels=[f'{k}\n(n={g["chi1"]["eligible"]})' for k, g in groups.items()])
    groups, gap = summary['by_chi_angles'], axes[1, 2]
    values = [100 * groups[str(n)]['rmsd']['fractions']['uncovered']
              if groups.get(str(n), {}).get('rmsd', {}).get('eligible') else np.nan for n in range(5)]
    gap.axvspan(3.65, 4.35, color='#e9edf5', zorder=0)
    bars = gap.bar(range(5), values, width=.36, color='#98a6bc')
    gap.bar_label(bars, labels=[f'{v:.1f}%' if np.isfinite(v) else 'N/A' for v in values], padding=4, fontsize=9)
    gap.set(xticks=range(5), xticklabels=['0\nAla', '1\nSer Val', '2\nLeu Phe', '3\nGln Met', '4\nLys Arg'],
            yticks=range(0, 101, 25), yticklabels=[f'{n}%' for n in range(0, 101, 25)], ylim=(0, 110))
    gap.set_title('Missing from the pool, by number of χ angles', fontsize=10)
    gap.text(.5, -.22, 'Side-chain RMSD > 1 Å for every candidate; PRO excluded',
             transform=gap.transAxes, ha='center', fontsize=7)
    gap.grid(axis='y', color='#e5e7eb', linewidth=.7)
    gap.set_axisbelow(True)
    gap.spines[['top', 'right', 'left']].set_visible(False)
    gap.tick_params(length=0)
    gap.get_xticklabels()[-1].set(color='#315bd6', weight='bold')
    fig.savefig(out / 'analysis.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/Input'))
    parser.add_argument('--native', type=Path, required=True, help='Native full-atom PDBs, same filenames as inputs')
    parser.add_argument('--results', type=Path, default=Path('results'))
    args = parser.parse_args()
    files = pdb_paths(args.input)
    out = args.results / 'analysis'
    manifests = {name: json.loads((args.results / f'{name}_output/run.json').read_text()) for name in ('python', 'C')}
    if not manifests['python'].get('sidechains') or any(m['correct_sidechains'] for m in manifests.values()):
        raise ValueError('Run both programs with side chains and correction off (see README).')
    # Validate every dependency before creating any analysis outputs.
    for source in files:
        for name, manifest in manifests.items():
            for optimize in (False, True):
                record = next((r for r in manifest['records'] if r['file'] == source.name and r['optimize_ca'] == optimize), None)
                if record is None or record['sha256'] != hashlib.sha256(source.read_bytes()).hexdigest():
                    raise ValueError(f'Missing/stale {name} run for {source}; rerun with --both-modes')
                path = args.results / f'{name}_output' / ('optimized' if optimize else '') / source.name
                if not path.is_file():
                    raise FileNotFoundError(path)
        if not (args.native / source.name).is_file():
            raise FileNotFoundError(args.native / source.name)
    engine, proteins, residues, parity = ReconstructionEngine(), [], [], []
    for source in files:
        ca = read_ca_record(source)
        chains = {key[0] for key in ca['atom_keys']}
        if len(chains) != 1:
            raise ValueError(f'Use one chain per input PDB (as in the slides): {source}')
        chain = next(iter(chains))
        native = read_structure(args.native / source.name, chain)
        if all(k[3] == 'CA' for k in native['atom_keys']):
            raise ValueError(f'Native structure contains only CA atoms: {source.name}')
        result = engine.run(ca, dict(optimize_ca=True, correct_sidechains=True), 'nearest_bin')
        protein = dict(protein=source.stem, residues=len(ca['atom_keys']))
        for mode in ('kept', 'optimized'):
            sub = 'optimized' if mode == 'optimized' else ''
            py, c = [read_structure(args.results / f'{name}_output' / sub / source.name, chain) for name in ('python', 'C')]
            score, _, _ = _compare_structures(c, py, align=False)
            cm, pm = atom_map(c), atom_map(py)
            displacements = [float(np.linalg.norm(pm[k] - cm[k])) for k in cm if k in pm]
            ca_delta = [float(np.linalg.norm(pm[k] - cm[k])) for k in cm if k[3] == 'CA' and k in pm]
            parity.append(dict(protein=source.stem, mode=mode, rmsd=score['all_heavy_rmsd'],
                               matched=score['n_matched_all'], unmatched=len(score['missing_atoms']) + len(score['extra_atoms']),
                               max_atom_difference=max(displacements, default=None),
                               ca_max=max(ca_delta, default=None),
                               ca_identical=bool(ca_delta) and not score['missing_atoms'] and not score['extra_atoms'] and max(ca_delta) == 0))
            if mode == 'optimized':
                check, _, _ = _compare_structures(py, result['selected'], align=False)
                if check['missing_atoms'] or check['extra_atoms'] or (check['all_heavy_rmsd'] or 0) > .001:
                    raise ValueError(f'Python output differs from candidate reconstruction: {source}')
        for stage in ('selected', 'corrected'):
            metrics, _, _ = _compare_structures(native, result[stage], align=True)
            if metrics['status'] != 'ok':
                raise ValueError(f'{source}: {metrics["status"]}')
            protein.update({f'{stage}_{key}': metrics[key] for key in ('backbone_rmsd', 'sidechain_rmsd')})
            protein[f'{stage}_clashes'] = len(_find_clashes(result[stage]['coords'], result[stage]['atom_keys'],
                                                         build_excluded_pairs(result[stage]), 1.6))
        proteins.append(protein)
        residues.extend(score_residues(native, result, source.stem))
        print(f'Analyzed {source.name}', flush=True)
    summary = dict(proteins=len(proteins), residues=len(residues), coverage=summarize(residues),
                   settings=dict(scope='nearest_bin', accuracy_ca_optimized=True, chi1_threshold_degrees=40,
                                 rmsd_threshold_angstrom=1, alignment='one N/CA/C/O fit per protein, shared by all candidates',
                                 atom_matching='exact names, no symmetry swaps', clash_cutoff=1.6),
                   warning='Uncovered means absent from this placed pool; backbone placement can contribute.')
    summary['parity'] = {m: dict(mean_rmsd=average(r['rmsd'] for r in parity if r['mode'] == m),
                                  median_rmsd=float(np.median([r['rmsd'] for r in parity if r['mode'] == m])),
                                  atoms=sum(r['matched'] for r in parity if r['mode'] == m),
                                  ca_max=max(r['ca_max'] for r in parity if r['mode'] == m),
                                  proteins_with_atom_over_1A=sum(r['max_atom_difference'] > 1 for r in parity if r['mode'] == m),
                                  unmatched_atoms=sum(r['unmatched'] for r in parity if r['mode'] == m),
                                  ca_identical=sum(r['ca_identical'] for r in parity if r['mode'] == m)) for m in ('kept', 'optimized')}
    eligible = [r for r in residues if r['chi1_status'] == 'eligible']
    baseline = sum(max(sum(angular_error_deg(r['native_chi1'], centre) <= 40 for r in eligible if r['residue_name'] == name)
                       for centre in WELLS) for name in {r['residue_name'] for r in eligible})
    summary['chi1_oracles'] = dict(commonest=baseline / len(eligible) if eligible else None,
                                   selected=average(r['selected_chi1_error'] <= 40 for r in eligible),
                                   best=average(r['oracle_chi1_error'] <= 40 for r in eligible),
                                   native_well_first=average(r['native_well_first_correct'] for r in eligible))
    summary['accuracy'] = {stage: dict(backbone=average(r[f'{stage}_backbone_rmsd'] for r in proteins),
                                      sidechain=average(r[f'{stage}_sidechain_rmsd'] for r in proteins),
                                      chi1=average(r[f'{stage}_chi1_error'] <= 40 for r in eligible),
                                      clashes=sum(r[f'{stage}_clashes'] for r in proteins)) for stage in ('selected', 'corrected')}
    summary['timing'] = {name: {mode: average(r['seconds'] for r in manifest['records'] if r['file'] in {p.name for p in files}
                                             and r['optimize_ca'] == (mode == 'optimized')) for mode in ('kept', 'optimized')}
                         for name, manifest in manifests.items()}
    for group, key_fn in (('by_residue_type', lambda r: r['residue_name']),
                          ('by_pool_size', lambda r: str(min(r['n_candidates'], 8)) if r['n_candidates'] < 8 else '8+'),
                          ('by_chi_angles', lambda r: str(r['chi_angles']) if r['chi_angles'] is not None else None)):
        keys = sorted({key_fn(r) for r in residues if key_fn(r) is not None})
        summary[group] = {key: summarize([r for r in residues if key_fn(r) == key]) for key in keys}
    valid = [r for r in residues if r['rmsd_status'] == 'eligible']
    summary['rmsd_sensitivity'] = {str(t): summarize_recovery(classify_selection(r['selected_rmsd'],
                                      [r['selected_rmsd'], r['oracle_rmsd']], t) for r in valid) for t in (.5, 1., 1.5, 2.)}
    out.mkdir(parents=True, exist_ok=True)
    csv_write(out / 'proteins.csv', proteins)
    csv_write(out / 'candidate_residues.csv', residues)
    csv_write(out / 'python_vs_c.csv', parity)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    plot_results(summary, out)
    table = ['# PyPULCHRA analysis', '', 'written by codex', '',
             f'{len(proteins)} proteins; {len(residues)} rebuilt residues. Recomputed from the supplied data.', '',
             '| Metric | Before correction | After correction |', '|---|---:|---:|']
    for key in ('backbone', 'sidechain', 'chi1', 'clashes'):
        values = [summary['accuracy'][stage][key] for stage in ('selected', 'corrected')]
        table.append(f"| {key} | {values[0]} | {values[1]} |")
    table += ['', 'RMSD unit: Å; χ1 values are fractions.', '',
              '| Candidate diagnosis | χ1 ≤ 40° | Side chain ≤ 1 Å |', '|---|---:|---:|']
    for label in LABELS:
        cells = [summary['coverage'][m]['fractions'][label] for m in ('chi1', 'rmsd')]
        table.append(f"| {label} | {cells[0]} | {cells[1]} |")
    table += ['', '![Analysis](analysis.png)', '',
              'RMSD is averaged over proteins; χ1 and candidate diagnoses pool eligible residues. '
              'summary.json contains Python/C agreement, runtime, commonest-χ1 baseline, oracles, '
              'threshold sensitivity and group statistics. It also records denominators and excluded statuses.', '',
              'Timing uses this input set: Python excludes interpreter/table loading; C includes process startup. '
              'The commonest-χ1 baseline uses this sample’s native angles, so it is descriptive, not a held-out predictor.', '',
              summary['warning'], '']
    (out / 'REPORT.md').write_text('\n'.join(table))
    print(f'Wrote analysis to {out}')


if __name__ == '__main__':
    main()
