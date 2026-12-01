"""Reproduce the 240 experiments and generate aggregate tables and figures."""
import csv
from itertools import product
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ga import run_ga, benchmark_fitness, peak_locations
METHODS=('standard','sharing','crowding')
LABELS={'standard':'Standard GA','sharing':'Fitness sharing','crowding':'Deterministic crowding'}
SETTINGS=list(product((.5,.9),(.01,.05)))
METRICS=('fitness_max','fitness_mean','fitness_min','peak_count')
def save_csv(path,header,rows):
    with path.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)
def main():
    out=Path('results/full');out.mkdir(parents=True,exist_ok=True)
    summary=[]; per_run=[]; curves=[]; best=[]; data={}
    for b in ('M1','M4'):
        n=len(peak_locations(b)); print(b,peak_locations(b),flush=True)
        fp,ap=plt.subplots(2,2,figsize=(10,6),sharex=True,sharey=True,layout='constrained')
        fl,al=plt.subplots(3,2,figsize=(10,7.5),sharex=True,sharey=True,layout='constrained')
        for mi,m in enumerate(METHODS):
            fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True,layout='constrained'); candidates=[]
            for i,(pc,pm) in enumerate(SETTINGS):
                runs=[run_ga(b,m,pc,pm,s) for s in range(10)]; candidates.extend(runs); data[(b,m,pc,pm)]=runs
                means={k:np.mean([r[k] for r in runs],axis=0) for k in METRICS}
                counts=np.array([r['peak_count'][-1] for r in runs]); occ=np.mean([r['peak_occupancy'][-1] for r in runs],axis=0)
                summary.append([b,m,pc,pm,*[means[k][-1] for k in METRICS],counts.std(ddof=1),(counts==n).mean()*100,*occ])
                for r in runs: per_run.append([b,m,pc,pm,r['settings']['seed'],*[r[k][-1] for k in METRICS],*r['peak_occupancy'][-1].astype(int)])
                for g in range(201): curves.append([b,m,pc,pm,g,*[means[k][g] for k in METRICS]])
                ax=axes.flat[i]
                for k,label in zip(METRICS[:3],('Maximum','Average','Minimum')): ax.plot(means[k],label=label)
                ax.set(title=f'Pc = {pc}, Pm = {pm}',xlabel='Generation',ylabel='Raw fitness',ylim=(0,1.05));ax.grid(alpha=.25)
                ax=ap.flat[i];ax.plot(means['peak_count'],label=LABELS[m]);ax.set(title=f'Pc = {pc}, Pm = {pm}',xlabel='Generation',ylabel='Mean occupied peaks',ylim=(0,n+.2));ax.grid(alpha=.25)
            axes[0,0].legend();fig.suptitle(f'{b}: {LABELS[m]} (mean of 10 runs)');fig.savefig(out/f'{b}_{m}_fitness.png',dpi=160);plt.close(fig)
            r=max(candidates,key=lambda r:(r['peak_count'][-1],r['fitness_max'][-1],-r['settings']['seed']));s=r['settings'];best.append([b,m,s['crossover_rate'],s['mutation_rate'],s['seed'],r['peak_count'][0],r['peak_count'][-1],r['fitness_max'][-1]])
            x=np.linspace(0,1,3000)
            for j,(key,title) in enumerate((('initial_population','Initial'),('final_population','Final'))):
                ax=al[mi,j];pts=r[key];unique,cnt=np.unique(pts,return_counts=True)
                ax.plot(x,benchmark_fitness(x,b),color='#526476',lw=1.3);ax.scatter(unique,benchmark_fitness(unique,b),s=12+cnt*3,alpha=.75,color=('#2176ae' if j==0 else '#d06b2b'),edgecolors='white',linewidths=.3,zorder=3)
                for p in peak_locations(b): ax.axvspan(p-.01,p+.01,color='#5c9e74',alpha=.10)
                ax.set(title=f'{LABELS[m]} — {title} ({r["peak_count"][0 if j==0 else -1]}/{n} peaks)',xlim=(0,1),ylim=(-.025,1.05),ylabel='Raw fitness');ax.grid(alpha=.15)
                if mi==2: ax.set_xlabel('Decoded position x')
        ap[0,0].legend(fontsize=8,loc='lower right');fp.suptitle(f'{b}: mean occupied peaks (10 runs per setting)');fp.savefig(out/f'{b}_peak_history.png',dpi=160);plt.close(fp)
        fl.suptitle(f'{b}: selected runs — initial and final populations');fl.savefig(out/f'{b}_populations.png',dpi=170);plt.close(fl)
    save_csv(out/'summary.csv',['benchmark','method','Pc','Pm','Fmax','Favg','Fmin','mean_peaks','peak_sd','all_peaks_pct',*[f'peak{i+1}_fraction' for i in range(5)]],summary)
    save_csv(out/'individual_runs.csv',['benchmark','method','Pc','Pm','seed',*METRICS,*[f'peak{i+1}' for i in range(5)]],per_run)
    save_csv(out/'curves.csv',['benchmark','method','Pc','Pm','generation',*METRICS],curves)
    save_csv(out/'best_runs.csv',['benchmark','method','Pc','Pm','seed','initial_peaks','final_peaks','Fmax'],best)
    np.savez_compressed(out/'run_data.npz',**{f'{b}_{m}_{pc}_{pm}_{k}':np.stack([r[k] for r in rs]) for (b,m,pc,pm),rs in data.items() for k in (*METRICS,'initial_population','final_population','peak_occupancy')})
    from export_results import export_results
    export_results()
    print('Completed',len(per_run),'runs',flush=True)
if __name__=='__main__': main()
