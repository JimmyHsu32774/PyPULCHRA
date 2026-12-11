"""Verify presentation metrics against the saved measurements and regenerate slide-style charts.

Author: OpenAI Codex. Human reviewer: pending team review.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLIDE_SOURCES = ROOT / 'docs/figures/presentation_sources'
CHI_GROUPS = ('ALA', 'SER CYS THR VAL', 'ASP ASN LEU ILE HIS PHE TYR TRP', 'GLU GLN MET', 'LYS ARG')


# Author: OpenAI Codex. Human reviewer: pending team review.
def read_json(path):
    """Read a bundled UTF-8 result or slide data file."""
    return json.loads(path.read_text(encoding='utf-8'))


# Author: OpenAI Codex. Human reviewer: pending team review.
def main():
    """Verify values against the deck snapshots, then write plot inputs and figures."""
    source = Path(sys.argv[1])
    output = Path(sys.argv[2])
    summary = read_json(output / 'summary.json')
    candidate = read_json(output / 'candidate_summary.json')
    parity = read_json(output / 'python_vs_c/summary.json')
    timing = read_json(source / 'python_vs_c/timing.json')
    story = read_json(SLIDE_SOURCES / 'story.json')
    gap = read_json(SLIDE_SOURCES / 'gap.json')
    assert summary['succeeded'] == story['same']['proteins'] == 300
    assert candidate['chi1']['eligible'] == story['selection']['eligible']
    assert candidate['chi1']['counts']['selected_correct'] == story['selection']['selected']
    assert candidate['chi1']['eligible'] - candidate['chi1']['counts']['uncovered'] == story['selection']['covered']
    bars = []
    for names in CHI_GROUPS:
        groups = [candidate['by_residue_type'][name]['rmsd'] for name in names.split()]
        n = sum(g['of'] for g in groups)
        m = sum(g['uncovered'] for g in groups)
        bars.append({'residue_types':names.split(), 'eligible':n, 'uncovered':m, 'percent':100*m/n})
    assert [round(row['percent'],1) for row in bars] == [1.3,7.2,41.1,65.1,76.1]
    chi = candidate['chi1_oracles']
    scores = [chi['commonest_well_per_residue_type_accuracy'], chi['selected_accuracy'], chi['best_candidate_accuracy']]
    assert [round(100*f,1) for f in scores] == [57.5,59.7,91.9]
    assert [round(parity[m]['all']['mean_rmsd'],4) for m in ('kept','opt')] == [0.0031,0.1603]
    for stored_mode, slide_mode in (('kept','kept'), ('opt','optimized')):
        assert math.isclose(parity[stored_mode]['all']['mean_rmsd'], story['same'][slide_mode]['mean_rmsd'])
        assert parity[stored_mode]['atoms'] == story['same'][slide_mode]['atoms']
        assert math.isclose(timing[slide_mode]['python_mean_s'], story['same']['timing'][slide_mode]['python'])
        assert math.isclose(timing[slide_mode]['c_wall_mean_s'], story['same']['timing'][slide_mode]['c'])
    assert [summary[s]['total_clashes'] for s in ('selected','corrected')] == [32606,5339]
    assert [round(summary['selected'][k]['mean'],3) for k in ('backbone_rmsd','sidechain_rmsd')] == [0.460,2.368]
    examples = [{k:g[k] for k in ('residue_name','residue_number','rmsd','chosen')} for g in (gap['short'],gap['long'])]
    for case in (gap['short'], gap['long']):
        for coordinates, expected in zip(case['candidates'], case['rmsd'], strict=True):
            squared = [math.dist(a, b)**2 for a, b in zip(coordinates, case['native'], strict=True)]
            assert abs(math.sqrt(sum(squared)/len(squared)) - expected) < .002
    values = {'proteins':summary['succeeded'],'parity':parity,'accuracy':summary,'timing':timing,
              'chi1':candidate['chi1'],'sidechain_rmsd':candidate['rmsd'],'chi1_baseline_selected_oracle':scores,
              'uncovered_by_chi_count_excluding_pro':bars,'examples_from_saved_slide_geometry':examples}
    (output / 'slide_metrics.json').write_text(json.dumps(values,indent=2)+'\n',encoding='utf-8')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for font in (ROOT/'docs/fonts').glob('*.ttf'):
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':'Lato','axes.spines.top':False,'axes.spines.right':False})
    fig,(left,right)=plt.subplots(1,2,figsize=(10.2,3.05),layout='constrained')
    left_bar=left.bar(['Commonest well','PULCHRA first','Oracle'],[100*f for f in scores],color=['#9aa7ba','#dca635','#3154df'])
    left.bar_label(left_bar,fmt='%.1f%%',padding=3)
    left.set(ylabel='Correct χ1 (%)',title='Selection headroom in the same pool',ylim=(0,106))
    right_bar=right.bar(range(5),[r['percent'] for r in bars],color=['#9aa7ba']*4+['#3154df'])
    right.bar_label(right_bar,fmt='%.1f%%',padding=3)
    right.set(xlabel='Number of χ angles',ylabel='Uncovered at 1 Å (%)',title='Coverage falls with side-chain complexity',ylim=(0,100),xticks=range(5))
    for ax in (left,right):
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.2)
    fig.savefig(output/'figures/04_selection_and_coverage.png',dpi=190)
    plt.close(fig)
    print('PASS: verified the headline slide metrics. See', output/'slide_metrics.json')


if __name__ == '__main__':
    main()
