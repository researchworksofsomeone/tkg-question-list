"""Prints the gain from the question list and the effect of the changed lists for every saved run of LogCL and Re-Temp (nan: not in this release)."""
import json,glob,numpy as np
LM='results/list_models/'; R={}
for f in glob.glob(LM+'*results*json')+glob.glob('work/lcl/live*/*results*json')+glob.glob('results/list_controls/*results*json'):
    d=json.load(open(f)); 
    if not isinstance(d.get('test'),dict) or 'half_mrr' not in d['test']: continue
    b=f.split('results__')[-1][:-5]; R[b]=100*d['test']['half_mrr']
for k in sorted(R): print(k,round(R[k],2),end=' | ')
print()
g=lambda m,d,s:R.get(f'{m}_{d}_released_seed{s}',np.nan)-R.get(f'{m}_{d}_strict_seed{s}',np.nan)
for d,sd in (('orig',(0,1,2)),('i18',(0,1)),('one18',(0,)),('wiki',(0,))): print('Re-Temp',d,[round(g('retemp',d,s),2) for s in sd])
for d,sd in (('orig',(0,1)),('i18',(0,))):
    for s in sd:
        if f'retemp_{d}_strict_seed{s}' not in R: continue
        A=R[f'retemp_{d}_released_seed{s}'];B=R[f'retemp_{d}_strict_seed{s}']; print(d,s,{a:'%.2f (vs strict %+.2f, loses %.0f%%)'%(R[f'retemp_{d}_{a}_seed{s}'],R[f'retemp_{d}_{a}_seed{s}']-B,100*(A-R[f'retemp_{d}_{a}_seed{s}'])/(A-B)) for a in('nine','placebo','shuffled','empty','matched','active') if f'retemp_{d}_{a}_seed{s}' in R})
