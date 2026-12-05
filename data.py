"""Analytic systems with fixed initial conditions; p controls stiffness/speed."""
import numpy as np

SYSTEMS = ['harmonic', 'damped', 'coupled', 'wave']

def truth(system, t, p, x=None):
    if system == 'harmonic':
        return np.stack([np.cos(p*t), -p*np.sin(p*t)], -1)
    if system == 'damped':
        # x''+2 gamma x'+p^2 x=0; x(0)=1,v(0)=0.
        g=.08; w=np.sqrt(p*p-g*g); e=np.exp(-g*t)
        return np.stack([e*(np.cos(w*t)+g/w*np.sin(w*t)),
                         -e*p*p/w*np.sin(w*t)], -1)
    if system == 'coupled':
        # m=1, grounding stiffness p^2, coupling .4; x(0)=(1,0).
        w=np.sqrt(p*p+.8)
        a,b=np.cos(p*t),np.cos(w*t)
        va,vb=-p*np.sin(p*t),-w*np.sin(w*t)
        return np.stack([.5*(a+b),.5*(a-b),.5*(va+vb),.5*(va-vb)], -1)
    if system == 'wave':
        q=x-p*t
        return np.stack([np.cos(q)+.3*np.cos(2*q+.4),
                         p*np.sin(q)+.6*p*np.sin(2*q+.4)], -1)
    raise ValueError(system)

def encode(t,p,x=None):
    # Fixed train-domain transform. No statistics from any test set.
    cols=[t/5-1,(p-1.1)/.3]
    if x is not None: cols.append(x/np.pi-1)
    return np.stack(cols,-1).astype('float32')

def samples(system,n,seed):
    rng=np.random.default_rng(seed)
    t=rng.uniform(0,10,n); p=rng.uniform(.8,1.4,n)
    x=rng.uniform(0,2*np.pi,n) if system=='wave' else None
    return encode(t,p,x),truth(system,t,p,x).astype('float32')

def grid(system,long=False,ood=False,n=1001):
    t=np.linspace(10,100,n+1)[1:] if long else np.linspace(0,10,n)
    ps=np.linspace(1.6,2.2,5) if ood else np.linspace(.85,1.35,5)
    # Temporal slice at x=0 for wave frequency and phase-velocity tests.
    tt,pp=np.meshgrid(t,ps,indexing='ij')
    x=np.zeros_like(tt) if system=='wave' else None
    return t,ps,encode(tt.ravel(),pp.ravel(),None if x is None else x.ravel()),truth(system,tt,pp,x)

def energy(system,y,p):
    if system in ['harmonic','damped']:
        return .5*(y[...,1]**2+(p*y[...,0])**2)
    if system=='coupled':
        return .5*np.sum(y[...,2:]**2,-1)+.5*p*p*np.sum(y[...,:2]**2,-1)+.2*(y[...,0]-y[...,1])**2
    return None

def wave_energy_density(y, p, x):
    """Energy density of the analytic wave field, from u_t and a periodic u_x.

    ``y`` is sampled on the last (spatial) axis.  The centered periodic
    difference makes this also usable for a predicted field without asking a
    model for derivatives.  It is intentionally a diagnostic, not a training
    loss.
    """
    p = np.asarray(p)
    # Callers commonly carry p on the x mesh for convenience; it is spatially
    # constant and the energy formula needs one p per time/parameter slice.
    if p.ndim == y.ndim - 1:
        p = p[..., 0]
    dx = float(x[1] - x[0])
    ux = (np.roll(y[..., 0], -1, axis=-1) - np.roll(y[..., 0], 1, axis=-1)) / (2 * dx)
    return .5 * (y[..., 1] ** 2 + p[..., None] ** 2 * ux ** 2)

def wave_energy(y, p, x):
    """Spatially integrated periodic wave energy, shape y.shape[:-2]."""
    # x deliberately omits the duplicated 2pi endpoint, so a periodic
    # rectangle rule has the correct domain measure and no edge bias.
    return wave_energy_density(y, p, x).sum(axis=-1) * float(x[1] - x[0])
