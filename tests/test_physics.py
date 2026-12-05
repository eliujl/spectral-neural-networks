"""Meaningful numerical checks for ground truth, units and complex algebra."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import torch
from data import truth,energy,encode,grid,wave_energy
from models import Modal,build,NAMES
from evaluate import diagnostics,dominant_omega

class PhysicsTests(unittest.TestCase):
    def test_conservation_and_initial_conditions(self):
        t=np.linspace(0,100,10001); p=np.full_like(t,1.17)
        for s in ['harmonic','coupled']:
            y=truth(s,t,p); e=energy(s,y,p)
            self.assertLess(np.ptp(e),1e-12)
        np.testing.assert_allclose(truth('damped',np.array([0.]),np.array([1.1])),[[1,0]])
        self.assertLess(energy('damped',truth('damped',t,p),p)[-1],1e-6)

    def test_complex_products(self):
        torch.manual_seed(3); m=Modal(2,8,2)
        x=torch.tensor(encode(np.array([2.,9.]),np.array([1.,1.3])))
        f=m.features(x).detach().numpy(); z=f[:,:4]+1j*f[:,4:8]
        sums=z[:,m.sum_i]*z[:,m.sum_j]; diffs=z[:,m.diff_i]*z[:,m.diff_j].conj()
        expected=np.concatenate([z.real,z.imag,sums.real,sums.imag,diffs.real,diffs.imag],-1)
        np.testing.assert_allclose(f,expected,rtol=1e-5,atol=1e-6)

    def test_metrics_and_frequency_units(self):
        t=np.linspace(10,100,2001); ps=np.array([.9,1.2]); tt,pp=np.meshgrid(t,ps,indexing='ij')
        y=truth('harmonic',tt,pp); d=diagnostics('harmonic',y,y,t,ps)
        self.assertEqual(d['nrmse'],0); self.assertEqual(d['phase_rmse_rad'],0)
        self.assertLess(d['energy_drift_max'],1e-12)
        self.assertLess(abs(dominant_omega(np.cos(1.2*t),t[1]-t[0])-1.2),.005)
        self.assertTrue(np.isnan(dominant_omega(np.ones_like(t),t[1]-t[0])))
        # Isolated true oscillator has no derivative inconsistency.
        h=1e-4; yp=truth('harmonic',t+h,np.full_like(t,1.2)); ym=truth('harmonic',t-h,np.full_like(t,1.2))
        np.testing.assert_allclose((yp[:,0]-ym[:,0])/(2*h),truth('harmonic',t,np.full_like(t,1.2))[:,1],atol=1e-7)

    def test_evaluation_domains_and_wave_energy(self):
        # All evaluation domains are disjoint from at least one training axis:
        # long changes time, OOD changes p, and joint changes both.
        for long, ood in [(False, False), (True, False), (False, True), (True, True)]:
            t, ps, _, _ = grid('harmonic', long=long, ood=ood, n=20)
            if long: self.assertGreater(t.min(), 10.)
            else: self.assertGreaterEqual(t.min(), 0.)
            if ood: self.assertGreater(ps.min(), 1.4)
            else: self.assertGreaterEqual(ps.min(), .8)
        # The traveling-wave truth satisfies a stable periodic integrated
        # energy.  Numerical spatial differentiation is used consistently for
        # every time, so this tests the evaluator's units and axes.
        t=np.linspace(0,10,41); p=np.array([.9,1.2]); x=np.linspace(0,2*np.pi,257)[:-1]
        tt,pp,xx=np.meshgrid(t,p,x,indexing='ij')
        e=wave_energy(truth('wave',tt,pp,xx),pp,x)
        self.assertLess(np.max(np.ptp(e,axis=0)/e[0]),1e-10)

    def test_shapes_gradients_and_capacity(self):
        for n in NAMES:
            for din,dout in [(2,2),(2,4),(3,2)]:
                model=build(n,din,dout)
                self.assertLess(abs(sum(p.numel() for p in model.parameters())-1200),70)
                x=torch.randn(8,din,requires_grad=True); y=model(x)
                self.assertEqual(tuple(y.shape),(8,dout)); y.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())

if __name__=='__main__': unittest.main()
