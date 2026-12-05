"""One-command training, evaluation, artifact persistence and plots."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import csv
import json
import hashlib
import scipy
import platform
import random
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models import build,NAMES
from data import SYSTEMS
from train import fit
from evaluate import evaluate

def plots(output,system,rows,curves,seed):
    names=list(curves)
    fig,axes=plt.subplots(len(names),2,figsize=(12,2.1*len(names)),squeeze=False)
    for i,name in enumerate(names):
        for j,split in enumerate(['interpolation','long']):
            d=curves[name][split]; ax=axes[i,j]; t=d['t']; k=2
            ax.plot(t,d['truth'][:,k,0],color='black',lw=1.1,label='truth')
            ax.plot(t,d['prediction'][:,k,0],lw=1,label=name,alpha=.8)
            ax.set_title(f'{name}: {split}, p={d["p"][k]:.2f} (seed {seed})')
            ax.set_xlabel('time'); ax.set_ylabel('position / field'); ax.grid(alpha=.2)
    axes[0,0].legend(); fig.tight_layout(); fig.savefig(output/f'{system}_trajectories.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,key in zip(axes,['interpolation_nrmse','long_nrmse','ood_nrmse']):
        vals=[[r[key] for r in rows if r['model']==n] for n in names]
        ax.bar(range(len(names)),[np.mean(v) for v in vals],alpha=.65)
        for i,v in enumerate(vals): ax.scatter(np.full(len(v),i),v,c='black',s=15)
        ax.set_xticks(range(len(names)),names,rotation=40,ha='right'); ax.set_yscale('log'); ax.set_title(key)
    fig.tight_layout(); fig.savefig(output/f'{system}_comparison.png',dpi=150); plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--systems',nargs='+',choices=SYSTEMS,default=['harmonic'])
    parser.add_argument('--models',nargs='+',choices=NAMES,default=NAMES)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--steps',type=int,default=2500)
    parser.add_argument('--batch',type=int,default=256)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--target-params',type=int,default=1200)
    parser.add_argument('--modes',type=int,default=4)
    parser.add_argument('--fourier-frequencies',type=int,default=12)
    parser.add_argument('--fourier-scale',type=float,default=3.)
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--output',type=Path,default=Path('results/initial'))
    args=parser.parse_args()
    if args.steps < 1 or args.batch < 1 or args.lr <= 0 or args.target_params < 1 or args.modes < 1 or args.fourier_frequencies < 1 or args.fourier_scale <= 0:
        parser.error("Training budgets, learning rate, model sizes and frequency scale must be positive")
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        parser.error("Seeds must be unique nonnegative integers")
    args.output.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else torch.device(args.device)
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    config=vars(args).copy(); config['output']=str(args.output)
    config.update(device_used=str(device),python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,platform=platform.platform())
    config['source_sha256']={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ['models.py','data.py','train.py','evaluate.py','run_experiment.py']}
    (args.output/'config.json').write_text(json.dumps(config,indent=2))
    rows=[]
    for system in args.systems:
        curves={}; system_rows=[]
        for seed in args.seeds:
            for name in args.models:
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                model=build(name,3 if system=='wave' else 2,4 if system=='coupled' else 2,args.target_params,args.modes,args.fourier_frequencies,args.fourier_scale,system=='damped').to(device)
                history,seconds,scale=fit(model,system,seed,device,args.steps,args.batch,args.lr)
                metrics,arrays=evaluate(model,system,device)
                row=dict(system=system,model=name,seed=seed,parameters=sum(p.numel() for p in model.parameters()),train_seconds=seconds,**metrics)
                rows.append(row); system_rows.append(row)
                stem=f'{system}_{name}_seed{seed}'
                torch.save(model.state_dict(),args.output/(stem+'.pt'))
                metadata={'output_rms_scale':scale,'best_step':min(history,key=lambda h:h['val_loss'])['step'],
                          'selection_metric':'interpolation_validation_scaled_mse','model':name,'seed':seed,'system':system}
                (args.output/(stem+'_metadata.json')).write_text(json.dumps(metadata,indent=2))
                (args.output/(stem+'_history.json')).write_text(json.dumps(history,indent=2))
                np.savez_compressed(args.output/(stem+'_predictions.npz'),**{f'{s}_{k}':v for s,d in arrays.items() for k,v in d.items()})
                if name.startswith('modal'):
                    ps=torch.tensor([[.85],[1.1],[1.35],[1.9]],device=device)
                    modes={'p':ps.cpu().tolist(),'omega':model.frequencies(ps).detach().cpu().tolist(),
                           'readout_weight':model.readout.weight.detach().cpu().tolist(),
                           'amplitude_phase':model.envelope_phase((ps-1.1)/.3).detach().cpu().tolist()}
                    if system=='wave': modes['spatial_k']=model.spatial_k.detach().cpu().tolist()
                    if system=='damped': modes['decay']=torch.nn.functional.softplus(model.log_decay).detach().cpu().tolist()
                    (args.output/(stem+'_modes.json')).write_text(json.dumps(modes,indent=2))
                if seed==args.seeds[0]: curves[name]=arrays
                (args.output/'results.json').write_text(json.dumps(rows,indent=2))
                print(f'{system:8} {name:22} seed={seed} params={row["parameters"]} interp={row["interpolation_nrmse"]:.4g} long={row["long_nrmse"]:.4g} OOD={row["ood_nrmse"]:.4g} seconds={seconds:.1f}',flush=True)
        plots(args.output,system,system_rows,curves,args.seeds[0])
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (args.output/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader(); writer.writerows(rows)
    lines=['| System | Model | Seeds | Parameters | Interp NRMSE | Long NRMSE | OOD NRMSE | Joint NRMSE | Seconds |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for system in args.systems:
        for name in args.models:
            subset=[r for r in rows if r['system']==system and r['model']==name]
            def summary(key):
                v=[r[key] for r in subset]; return f'{np.mean(v):.4g} ± {np.std(v,ddof=1):.2g}' if len(v)>1 else f'{v[0]:.4g}'
            lines.append(f'| {system} | {name} | {len(subset)} | {subset[0]["parameters"]} | '+ ' | '.join(summary(k) for k in ['interpolation_nrmse','long_nrmse','ood_nrmse','joint_nrmse','train_seconds'])+' |')
    (args.output/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__': main()
