import numpy as np
import torch
from data import grid, energy, truth, encode, wave_energy

def predict(model,x,device):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(torch.from_numpy(c).to(device)).cpu() for c in np.array_split(x,max(1,len(x)//4096+1))]).numpy()

def dominant_omega(y,dt):
    # A collapsed constant output has no identifiable frequency.  Returning
    # the first FFT bin would make it look like a very slow oscillator.
    if np.std(y) <= 1e-10 * max(1., float(np.max(np.abs(y)))):
        return float('nan')
    spec=np.abs(np.fft.rfft((y-y.mean())*np.hanning(len(y))))
    j=np.argmax(spec[1:])+1
    if 1<=j<len(spec)-1:
        a,b,c=np.log(spec[j-1:j+2]+1e-12)
        delta=.5*(a-c)/(a-2*b+c) if abs(a-2*b+c)>1e-12 else 0.
    else: delta=0.
    return float(2*np.pi*(j+delta)/(len(y)*dt))

def diagnostics(system,y,ref,t,ps):
    mse=float(np.mean((y-ref)**2))
    per_channel=np.mean((y-ref)**2,axis=(0,1))/np.maximum(np.mean(ref**2,axis=(0,1)),1e-12)
    out={'mse':mse,'nrmse':float(np.sqrt(per_channel.mean()))}
    window=np.hanning(len(t))[:,None]
    a=np.abs(np.fft.rfft((y[:,:,0]-y[:,:,0].mean(0))*window,axis=0))
    b=np.abs(np.fft.rfft((ref[:,:,0]-ref[:,:,0].mean(0))*window,axis=0))
    out['fft_relative_error']=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))
    estimates=np.array([dominant_omega(y[:,j,0],t[1]-t[0]) for j in range(len(ps))])
    true_est=np.array([dominant_omega(ref[:,j,0],t[1]-t[0]) for j in range(len(ps))])
    valid=np.isfinite(estimates) & np.isfinite(true_est)
    out['dominant_omega_valid_fraction']=float(valid.mean())
    out['dominant_omega_relative_error']=(float(np.mean(abs(estimates[valid]-true_est[valid])/np.maximum(abs(true_est[valid]),1e-12)))
                                          if valid.any() else None)
    if system in ['harmonic','damped']:
        # Phase-space angle, using independently predicted velocity.
        phase=np.unwrap(np.arctan2(-y[:,:,1]/ps,y[:,:,0]),axis=0)
        target=np.unwrap(np.arctan2(-ref[:,:,1]/ps,ref[:,:,0]),axis=0)
        # unwrap may choose an equivalent 2pi branch; retain any real initial
        # phase error while removing only that representation ambiguity.
        phase-=2*np.pi*np.round((phase[0]-target[0])/(2*np.pi))
        out['phase_rmse_rad']=float(np.sqrt(np.mean((phase-target)**2)))
        if system=='harmonic':
            out['omega_relative_error']=(float(np.mean(abs(estimates[valid]-ps[valid])/ps[valid]))
                                         if valid.any() else None)
    else: out['phase_rmse_rad']=None
    e=energy(system,y,ps); er=energy(system,ref,ps)
    if e is not None:
        e0=energy(system,truth(system,np.zeros_like(ps),ps),ps)
        out['energy_relative_error']=float(np.mean(abs(e-er)/e0))
        # Conservative drift relative to true initial energy, not fitted energy.
        out['energy_drift_max']=float(np.max(np.ptp(e,axis=0)/e0)) if system!='damped' else None
    if system=='wave':
        # The truth's largest spatial component has k=1, so its temporal
        # angular frequency is its phase velocity.  This is a mode-1 proxy,
        # reported only when the predicted temporal spectrum is identifiable.
        out['phase_velocity_relative_error']=(float(np.mean(abs(estimates[valid]-ps[valid])/ps[valid]))
                                              if valid.any() else None)
    return out

def wave_field_diagnostics(model, device, long, ood):
    """Evaluate field error and integrated energy on a periodic x--t grid.

    This grid is deliberately separate from the x=0 temporal curves above:
    a model can fit that slice while having the wrong spatial derivative.
    """
    t = np.linspace(10, 100, 181)[1:] if long else np.linspace(0, 10, 181)
    ps = np.linspace(1.6, 2.2, 3) if ood else np.linspace(.85, 1.35, 3)
    s = np.linspace(0, 2*np.pi, 129)[:-1]  # periodic endpoint appears once
    tt, pp, ss = np.meshgrid(t, ps, s, indexing='ij')
    ref = truth('wave', tt, pp, ss)
    y = predict(model, encode(tt.ravel(), pp.ravel(), ss.ravel()), device).reshape(ref.shape)
    channel_nrmse = np.mean((y-ref)**2, axis=(0,1,2)) / np.maximum(np.mean(ref**2, axis=(0,1,2)), 1e-12)
    ep, et = wave_energy(y, pp, s), wave_energy(ref, pp, s)
    e0 = et[0]
    return {
        'field_nrmse': float(np.sqrt(channel_nrmse.mean())),
        'wave_energy_relative_error': float(np.mean(np.abs(ep-et) / np.maximum(et, 1e-12))),
        'wave_energy_drift_max': float(np.max(np.ptp(ep, axis=0) / np.maximum(e0, 1e-12))),
    }

def consistency(model,system,device):
    t=np.linspace(0,100,201); p=np.full_like(t,1.1)
    x=torch.tensor(encode(t,p,np.zeros_like(t) if system=='wave' else None),device=device,requires_grad=True)
    y=model(x)
    # Coordinate derivative dtau/dt=1/5; no clipping outside training domain.
    dx=torch.autograd.grad(y[:,0].sum(),x,create_graph=True)[0][:,0]/5
    # Check both coordinates for the coupled system.  This catches a model
    # that predicts one oscillator correctly while violating the other.
    if system == 'coupled':
        # Per-output gradients need separate reverse passes, rather than the
        # gradient of their sum.
        dqs = [torch.autograd.grad(y[:,j].sum(), x, create_graph=True, retain_graph=True)[0][:,0]/5 for j in range(2)]
        mismatch = torch.stack([(dqs[j]-y[:,j+2]).square() for j in range(2)], -1).mean().sqrt().item()
    else:
        vi=1
        mismatch=(dx-y[:,vi]).square().mean().sqrt().item()
    out={'velocity_consistency_rmse':mismatch}
    if system in ['harmonic','damped']:
        d2=torch.autograd.grad(dx.sum(),x)[0][:,0]/5
        residual=d2+1.1**2*y[:,0]
        if system=='damped': residual=residual+.16*dx
        out['ode_residual_rmse']=residual.square().mean().sqrt().item()
    if system=='wave':
        out['pde_residual_rmse']=wave_residual(model,device)
    return out

def wave_residual(model,device):
    rng=np.random.default_rng(901)
    t=rng.uniform(0,100,256); p=rng.uniform(.85,1.35,256); s=rng.uniform(0,2*np.pi,256)
    x=torch.tensor(encode(t,p,s),device=device,requires_grad=True)
    u=model(x)[:,0]; du=torch.autograd.grad(u.sum(),x,create_graph=True)[0]
    utt=torch.autograd.grad(du[:,0].sum(),x,retain_graph=True)[0][:,0]/25
    uxx=torch.autograd.grad(du[:,2].sum(),x)[0][:,2]/np.pi**2
    return (utt-torch.tensor(p,device=device)**2*uxx).square().mean().sqrt().item()

def evaluate(model,system,device):
    metrics={}; arrays={}
    for split,long,ood in [('interpolation',False,False),('long',True,False),('ood',False,True),('joint',True,True)]:
        t,ps,x,ref=grid(system,long,ood)
        y=predict(model,x,device).reshape(ref.shape)
        metrics.update({split+'_'+k:v for k,v in diagnostics(system,y,ref,t,ps).items()})
        arrays[split]={'t':t,'p':ps,'prediction':y,'truth':ref}
    metrics.update(consistency(model,system,device))
    # Full periodic fields, rather than random points or just x=0, support
    # derivative-sensitive energy diagnostics.
    if system=='wave':
        for split,long,ood in [('interpolation',False,False),('long',True,False),('ood',False,True),('joint',True,True)]:
            metrics.update({split+'_'+k:v for k,v in wave_field_diagnostics(model,device,long,ood).items()})
    return metrics,arrays
