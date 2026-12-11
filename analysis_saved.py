"""Author: OpenAI Codex. Human reviewer: pending team review.

Regenerate the presentation statistics and plots from the archived measurements.
Run from the repository root: python analysis_saved.py
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

def main():
    """Read the recorded benchmark and write a fresh set of reports and plots."""
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parent
    parser.add_argument('--saved',type=Path,default=root/'results/saved_300')
    parser.add_argument('--output',type=Path,default=root/'results/slide_reproduction')
    args=parser.parse_args()
    folder=args.saved.resolve()
    output=args.output.resolve()
    if folder == output:
        parser.error('--output must be different from the saved measurements directory')
    raw=['proteins.csv','candidate_residues.csv','run.json','sample.txt','python_vs_c/comparison.csv','python_vs_c/timing.csv','python_vs_c/timing.json']
    hashes={f:hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in raw}
    subprocess.run([sys.executable,'-X','utf8',str(root/'tools/summarize_saved_300.py'),str(folder),str(output)],check=True,stdout=subprocess.DEVNULL)
    rows=list(csv.DictReader((folder/'candidate_residues.csv').open(encoding='utf-8',newline='')))
    summary=json.loads((output/'summary.json').read_text(encoding='utf-8'))
    diag=json.loads((output/'candidate_summary.json').read_text(encoding='utf-8'))
    parity=json.loads((output/'python_vs_c/summary.json').read_text(encoding='utf-8'))
    proteins=list(csv.DictReader((folder/'proteins.csv').open(encoding='utf-8',newline='')))
    assert len(proteins)==300 and len(rows)==66468
    assert set((folder/'sample.txt').read_text().split()) == {r['protein']+'.pdb' for r in proteins} or set((folder/'sample.txt').read_text().split()) == {r['protein'] for r in proteins}
    for metric,selected,best,threshold in [('rmsd','selected_rmsd','best_rmsd',1.),('chi1','selected_chi1_error','best_chi1_error',40.)]:
        eligible=[r for r in rows if r[metric+'_status']=='eligible']
        counts=dict.fromkeys(('selected_correct','recoverable_selection_error','uncovered'),0)
        for r in eligible:
            a,b=float(r[selected]),float(r[best]); assert np.isfinite([a,b]).all() and b<=a+1e-9
            label='selected_correct' if a<=threshold else ('recoverable_selection_error' if b<=threshold else 'uncovered')
            assert label==r[metric+'_label']; counts[label]+=1
        assert counts==diag[metric]['counts']
    assert parity['kept']['atoms']==parity['opt']['atoms']==516038
    assert parity['kept']['unmatched_atoms']==parity['opt']['unmatched_atoms']==0
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in (root/'docs/fonts').glob('*.ttf'): font_manager.fontManager.addfont(str(f))
    plt.rcParams['font.family']='Lato'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    out=output/'figures'; out.mkdir(parents=True,exist_ok=True)
    blue,orange,green='#3154df','#e3ab34','#99a6bd'
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.8,3.2),layout='constrained')
    ax.boxplot([[float(r[f'{m}_all_rmsd']) for r in csv.DictReader((folder/'python_vs_c/comparison.csv').open())] for m in ('kept','opt')],tick_labels=['CA kept','CA optimized'],showfliers=True,flierprops={'markersize':2})
    ax.set(ylabel='Direct Python/C heavy-atom RMSD (angstrom)',title='Agreement is strongest with CA kept')
    for j,stage in enumerate(('selected','corrected')):
        vals=[summary[stage][k+'_rmsd']['mean'] for k in ('backbone','sidechain')]
        bars=bx.bar(np.arange(2)+j*.34,vals,width=.34,color=[blue,orange][j],label=['Before C7','After C7'][j]); bx.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    bx.set(xticks=[.17,1.17],xticklabels=['Backbone','Side chain'],ylabel='Mean protein RMSD to native (angstrom)',ylim=(0,2.9),title='Native accuracy, CA optimization on'); bx.legend(frameon=False)
    fig.savefig(out/'01_agreement_accuracy.png',dpi=190); plt.close(fig)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.8,3.5),layout='constrained')
    bottom=np.zeros(2)
    for lab,color,display in [('selected_correct',green,'Selected correctly'),('recoverable_selection_error',blue,'Better candidate available'),('uncovered',orange,'No acceptable candidate')]:
        vals=np.array([diag[m]['fractions'][lab]*100 for m in ('chi1','rmsd')])
        ax.bar(['Chi1 <= 40 deg','Side-chain RMSD <= 1 A'],vals,bottom=bottom,color=color,label=display)
        for j,v in enumerate(vals): ax.text(j,bottom[j]+v/2,f'{v:.1f}%',ha='center',va='center',color='white',fontsize=10)
        bottom+=vals
    ax.set(ylabel='Eligible residues (%)',ylim=(0,100)); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.1),fontsize=8,frameon=False)
    rr=[r for r in rows if r['rmsd_status']=='eligible']
    bx.scatter([float(r['selected_rmsd']) for r in rr],[float(r['best_rmsd']) for r in rr],s=1,alpha=.15,color=blue,rasterized=True)
    bx.plot([0,10],[0,10],'--',color='#9aa3ad',lw=1); bx.axhline(1,ls=':',color='#9aa3ad'); bx.axvline(1,ls=':',color='#9aa3ad')
    bx.set(xlabel='Selected side-chain RMSD (angstrom)',ylabel='Oracle RMSD (angstrom)',title='Each candidate uses the same backbone fit')
    maxerr=max(float(r['selected_rmsd']) for r in rr); bx.set_xlim(0,maxerr*1.03); bx.set_ylim(0,maxerr*1.03)
    fig.savefig(out/'02_oracle_diagnosis.png',dpi=190); plt.close(fig)
    timing=json.loads((folder/'python_vs_c/timing.json').read_text())
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.8,3.1),layout='constrained')
    vals=[summary[s]['total_clashes'] for s in ('selected','corrected')]
    bars=ax.bar(['Before C7','After C7'],vals,color=[orange,blue]); ax.bar_label(bars,fmt='%d',padding=3); ax.set(ylabel='Clash pairs across 300 proteins',title='Historical C7 cutoff: 2.0 angstrom',ylim=(0,38000))
    x=np.arange(2)
    for j,(key,col,lab) in enumerate([('c_wall_mean_s',green,'C (includes process startup)'),('python_mean_s',blue,'Python (excludes loading)')]):
        vals=[timing[m][key] for m in ('kept','optimized')]; bars=bx.bar(x+j*.34,vals,width=.34,color=col,label=lab); bx.bar_label(bars,fmt='%.3f',padding=3,fontsize=8)
    bx.set(xticks=[.17,1.17],xticklabels=['CA kept','CA optimized'],yscale='log',ylabel='Mean seconds per protein (log scale)',ylim=(.01,55),title='Separate timing sample: 30 proteins'); bx.legend(frameon=False,fontsize=8)
    fig.savefig(out/'03_correction_timing.png',dpi=190); plt.close(fig)
    manifest=dict(action='Recomputed statistics and figures only; no protein reconstruction.',source_run=json.loads((folder/'run.json').read_text()),input_sha256=hashes,proteins=300,residues=len(rows),verified=['CSV diagnosis labels recomputed from numeric errors','All eligible oracle errors <= selected errors','Sample names agree with proteins.csv','516038 atoms per C-comparison mode; zero unmatched'],historical_cutoff=2.0,current_repository_cutoff=1.6)
    (output/'reanalysis_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    if folder == (root/'results/saved_300').resolve():
        subprocess.run([sys.executable,str(root/'tools/verify_slide_metrics.py'),str(folder),str(output)],check=True)
    print('PASS: 300 proteins; 66468 residues; all diagnostic labels and totals verified. Figures:',out)

if __name__=='__main__': main()
