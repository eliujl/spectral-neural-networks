"""Independent implementations of published mathematical primitives."""
import math
import torch
from torch import nn

NAMES = ['mlp', 'fourier', 'siren', 'fan', 'modal', 'modal_no_interactions']

def mlp(din, width, dout):
    return nn.Sequential(nn.Linear(din, width), nn.SiLU(),
                         nn.Linear(width, width), nn.SiLU(), nn.Linear(width, dout))

class Fourier(nn.Module):
    def __init__(self, din, width, dout, frequencies=12, scale=3.):
        super().__init__()
        # Angular frequencies in normalized-coordinate units, not cycles/time.
        self.register_buffer('B', torch.randn(din, frequencies) * scale)
        self.net = mlp(2 * frequencies, width, dout)

    def forward(self, x):
        q = x @ self.B
        return self.net(torch.cat([q.sin(), q.cos()], -1))

class Sine(nn.Module):
    def __init__(self, din, dout, first=False, omega=30.):
        super().__init__()
        self.linear, self.omega = nn.Linear(din, dout), omega
        bound = 1 / din if first else math.sqrt(6 / din) / omega
        nn.init.uniform_(self.linear.weight, -bound, bound)

    def forward(self, x):
        return torch.sin(self.omega * self.linear(x))

class Siren(nn.Sequential):
    def __init__(self, din, width, dout):
        final = nn.Linear(width, dout)
        nn.init.uniform_(final.weight, -math.sqrt(6 / width) / 30,
                         math.sqrt(6 / width) / 30)
        super().__init__(Sine(din, width, True), Sine(width, width), final)

class FANLayer(nn.Module):
    def __init__(self, din, width):
        super().__init__()
        n = max(1, width // 4)
        self.periodic = nn.Linear(din, n, bias=False)
        self.regular = nn.Linear(din, width - 2*n)

    def forward(self, x):
        q = self.periodic(x)
        return torch.cat([q.sin(), q.cos(), torch.nn.functional.silu(self.regular(x))], -1)

class Modal(nn.Module):
    """Stationary parameter-conditioned modes; finite polynomial readout.

    z_k = softplus(a_k(p)) exp(-gamma_k t + i(phi_k(p)+kx-omega_k(p)t)).
    omega is learned affine in physical p. No true frequency is supplied.
    All i<=j sum products and i<=j difference products are explicit.
    Self-conjugate products include amplitude-squared (zero-frequency) terms.
    This is a restricted global modal model, not a generic local field solver.
    """
    def __init__(self, din, width, dout, modes=4, interactions=True, damped=False):
        super().__init__()
        self.modes, self.interactions, self.wave = modes, interactions, din == 3
        self.envelope_phase = mlp(1, width, 2*modes)
        self.omega_slope = nn.Parameter(torch.empty(modes).uniform_(.3, 1.5))
        self.omega_intercept = nn.Parameter(torch.empty(modes).uniform_(-.3, .3))
        if self.wave:
            self.spatial_k = nn.Parameter(torch.empty(modes).uniform_(.5, 3.))
        if damped:
            self.log_decay = nn.Parameter(torch.full((modes,), -3.5))
        else:
            self.register_parameter('log_decay', None)
        pairs_sum = torch.triu_indices(modes, modes)
        pairs_diff = torch.triu_indices(modes, modes)
        self.register_buffer('sum_i', pairs_sum[0]); self.register_buffer('sum_j', pairs_sum[1])
        self.register_buffer('diff_i', pairs_diff[0]); self.register_buffer('diff_j', pairs_diff[1])
        features = 2*modes + (2*(pairs_sum.shape[1]+pairs_diff.shape[1]) if interactions else 0)
        self.readout = nn.Linear(features, dout)

    def frequencies(self, p):
        return p * self.omega_slope + self.omega_intercept

    def features(self, x):
        t, p = (x[:, :1]+1)*5, x[:, 1:2]*.3+1.1
        a, phi = self.envelope_phase(x[:, 1:2]).chunk(2, -1)
        a = torch.nn.functional.softplus(a)
        if self.log_decay is not None:
            a = a * torch.exp(-torch.nn.functional.softplus(self.log_decay)*t)
        phi = phi - t*self.frequencies(p)
        if self.wave:
            phi = phi + (x[:, 2:3]+1)*math.pi*self.spatial_k
        re, im = a*phi.cos(), a*phi.sin()
        features = [re, im]
        if self.interactions:
            # z_i*z_j and z_i*conj(z_j), real and imaginary channels.
            i,j = self.sum_i,self.sum_j
            features += [re[:,i]*re[:,j]-im[:,i]*im[:,j],
                         re[:,i]*im[:,j]+im[:,i]*re[:,j]]
            i,j = self.diff_i,self.diff_j
            features += [re[:,i]*re[:,j]+im[:,i]*im[:,j],
                         im[:,i]*re[:,j]-re[:,i]*im[:,j]]
        return torch.cat(features, -1)

    def forward(self, x):
        return self.readout(self.features(x))

def build(name, din, dout, target=1200, modes=4, frequencies=12, fourier_scale=3., damped=False):
    if name not in NAMES:
        raise ValueError(f'Unknown model: {name}')
    if modes < 1 or frequencies < 1 or target < 1 or fourier_scale <= 0:
        raise ValueError('Modes, Fourier frequencies, target and scale must be positive')
    def make(w):
        if name == 'mlp': return mlp(din,w,dout)
        if name == 'fourier': return Fourier(din,w,dout,frequencies,fourier_scale)
        if name == 'siren': return Siren(din,w,dout)
        if name == 'fan': return nn.Sequential(FANLayer(din,w),FANLayer(w,w),nn.Linear(w,dout))
        return Modal(din,w,dout,modes,name=='modal',damped)
    # Count candidates without perturbing the experiment's random initialization.
    state = torch.random.get_rng_state()
    candidates = []
    for width in range(8,65):
        candidates.append((abs(sum(p.numel() for p in make(width).parameters())-target),width))
    torch.random.set_rng_state(state)
    return make(min(candidates)[1])
