# Spectral neural networks

This repository proposes the **spectral modal network**, which predicts oscillatory physical trajectories as a readout of a few learned complex modes. It compares that model against conventional and periodic-activation baselines on analytic benchmark systems, and includes numerical physics tests.

This repository is updated periodically as experiments from ongoing work are reproduced and checked.

## Terminology

| Term | Meaning |
|---|---|
| Spectral modal network (`modal` in code) | The proposed model, described under [Model](#model). |
| `modal_no_interactions` | An ablation of the proposed model with no complex pair products. |
| Baselines (`mlp`, `fourier`, `siren`, `fan`) | A SiLU MLP and three periodic neural representations: random Fourier features, SIREN-style sine activations, and a FAN-like periodic/SiLU hybrid. |
| Benchmark systems (`harmonic`, `damped`, `coupled`, `wave`) | The physical systems the models are trained to predict. They are test problems, not models. |

## Reproduce

Use Python 3.11 in a separate virtual environment, activate it, then run:

```sh
# CPU-only PyTorch (much smaller download); omit the index URL for a CUDA build.
python -m pip install torch==2.1.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_experiment.py --systems harmonic damped coupled wave --seeds 0 1 2 --steps 2500 --device cpu --output results/benchmark
```

The full run trains 72 models (6 models × 4 systems × 3 seeds) and takes about 2.5 minutes on one CPU thread. The committed results were produced with Python 3.11, NumPy 1.26.4, SciPy 1.11.4, Matplotlib 3.8.2 and PyTorch 2.1.1 (`requirements.txt`) on Linux. An earlier Windows run with NumPy 1.23.0 reproduced the harmonic-oscillator numbers for the MLP and the spectral modal network to within a 4e-5 relative difference. Training times are machine-dependent.

`results/benchmark/` holds per-run metrics (`results.csv`, `results.json`), a summary table, training histories, learned mode parameters, trained weights, the configuration with source hashes, and plots. Prediction arrays (`*_predictions.npz`, about 40 MB) are not committed. Rerunning the command regenerates them.

## Model

The spectral modal network represents the state as a small set of complex modes,

z_k(t, p) = a_k(p) · exp(−γ_k t + i(φ_k(p) − ω_k(p) t)),   with ω_k(p) affine in p,

where p is the system parameter, and the amplitudes a_k(p) ≥ 0 and phases φ_k(p) come from a small MLP of p. The output is a linear readout of Re z_k, Im z_k and, optionally, the complex pair products z_i z_j and z_i conj(z_j) for i ≤ j. These products carry sum and difference frequencies, including zero-frequency |z_k|² terms. Everything is implemented with real tensors, using separate real and imaginary channels rather than PyTorch complex dtypes. The decay γ_k is used only for the damped system. For the wave system, a learned spatial wavenumber term k·x is added to the phase.

The baselines are compact local implementations, not exact replications of the published systems.

## Benchmarks

Every system has fixed initial conditions and one parameter p, and the true solutions are analytic.

| System | Truth | Frequency content |
|---|---|---|
| Harmonic oscillator | x = cos(pt) | one frequency, p |
| Damped oscillator | x″ + 0.16x′ + p²x = 0, x(0)=1, x′(0)=0 | one decaying frequency, √(p² − 0.0064) |
| Coupled oscillators | two unit masses, grounding stiffness p², coupling 0.4 | two unrelated frequencies, p and √(p² + 0.8) |
| Traveling wave | u = cos(x − pt) + 0.3 cos(2(x − pt) + 0.4) | a fundamental and its second harmonic |

Each model predicts position and velocity (or u and u_t for the wave). Training uses 4,096 points with t∈[0,10] and p∈[0.8,1.4]. A separate 1,024-point validation set selects the checkpoint, and test sets are never used for selection. Evaluation covers interpolation, long time t∈(10,100], parameter OOD p∈[1.6,2.2], and both shifts together (joint). Normalizations use fixed training ranges and training output statistics.

The spectral modal network learns frequencies as an affine function of p, and the true frequency of the harmonic system is p itself. This structural match favors the model, so these benchmarks cannot show that it discovers physics or handles general nonlinear dynamics.

Models are approximately matched in parameter count (1,174–1,234), not in compute, and all models get the same 2,500 optimization steps. The spectral modal network takes about 3× longer per step than the baselines.

## Results

All five tests pass. They cover conservation and initial conditions, complex product algebra, frequency units and constant-signal behavior, evaluation domains and wave energy, and shapes, gradients and parameter counts for all six models.

The tables give NRMSE as mean ± sample SD over seeds 0–2, with the best mean in each column in bold. NRMSE normalizes each output channel by the RMS of the true values, so predicting zero everywhere scores 1. For the damped oscillator the true signal decays, so long-time errors are divided by a small RMS and look large. For the wave, a separate full-field metric over a periodic x–t grid agrees with these x=0 values on the best model for every split.

**Harmonic oscillator**

| Model | Params | Interp | Long | OOD | Joint |
|---|---:|---:|---:|---:|---:|
| MLP | 1,218 | 0.137 ± 0.036 | 36.8 ± 11 | 2.23 ± 0.36 | 36.7 ± 9.8 |
| Fourier features | 1,175 | 0.0185 ± 0.0038 | 1.36 ± 0.078 | 1.25 ± 0.16 | 1.27 ± 0.049 |
| SIREN | 1,218 | 0.0155 ± 0.0024 | 1.15 ± 0.015 | 1.13 ± 0.021 | 1.12 ± 0.013 |
| FAN | 1,206 | 0.0245 ± 0.0039 | 3.34 ± 2 | 0.862 ± 0.03 | 3.6 ± 2.2 |
| **Spectral modal network** | 1,206 | **0.00716 ± 0.0023** | 1.26 ± 0.17 | 0.893 ± 0.33 | 1.52 ± 0.12 |
| Spectral modal network, no pair products | 1,194 | 0.0133 ± 0.0049 | **0.455 ± 0.44** | **0.305 ± 0.19** | **0.715 ± 0.57** |

**Damped oscillator**

| Model | Params | Interp | Long | OOD | Joint |
|---|---:|---:|---:|---:|---:|
| MLP | 1,218 | 0.133 ± 0.021 | 156 ± 66 | 2.41 ± 0.46 | 138 ± 55 |
| Fourier features | 1,175 | 0.018 ± 0.0038 | 5.72 ± 0.22 | 1.2 ± 0.16 | 4.89 ± 0.21 |
| SIREN | 1,218 | 0.0196 ± 0.00069 | 3.92 ± 0.31 | 1.11 ± 0.06 | 3.55 ± 0.26 |
| FAN | 1,206 | 0.0329 ± 0.0022 | 14 ± 8.2 | 0.946 ± 0.023 | 14.2 ± 7.3 |
| **Spectral modal network** | 1,210 | **0.0068 ± 0.0013** | 1.57 ± 0.2 | 0.705 ± 0.1 | 2.04 ± 0.19 |
| Spectral modal network, no pair products | 1,198 | 0.0206 ± 0.0028 | **1 ± 0.5** | **0.36 ± 0.16** | **1.68 ± 0.92** |

**Coupled oscillators**

| Model | Params | Interp | Long | OOD | Joint |
|---|---:|---:|---:|---:|---:|
| MLP | 1,213 | 0.213 ± 0.06 | 51.1 ± 19 | 2.85 ± 0.77 | 52.1 ± 16 |
| Fourier features | 1,223 | 0.0223 ± 0.0059 | 1.28 ± 0.056 | 1.21 ± 0.1 | 1.23 ± 0.018 |
| SIREN | 1,213 | 0.0394 ± 0.023 | 1.24 ± 0.069 | 1.18 ± 0.085 | **1.18 ± 0.035** |
| FAN | 1,210 | 0.0423 ± 0.0039 | 5.37 ± 3.4 | 1.04 ± 0.029 | 4.56 ± 2.8 |
| **Spectral modal network** | 1,174 | **0.0175 ± 0.0022** | 1.43 ± 0.13 | 0.817 ± 0.41 | 1.63 ± 0.13 |
| Spectral modal network, no pair products | 1,212 | 0.052 ± 0.014 | **1.04 ± 0.41** | **0.558 ± 0.42** | 1.48 ± 0.13 |

**Traveling wave**

| Model | Params | Interp | Long | OOD | Joint |
|---|---:|---:|---:|---:|---:|
| MLP | 1,180 | 0.674 ± 0.14 | 14.3 ± 12 | 1.66 ± 0.49 | 12.3 ± 9.6 |
| Fourier features | 1,175 | 0.446 ± 0.17 | 1.82 ± 0.11 | 1.4 ± 0.087 | 1.57 ± 0.088 |
| SIREN | 1,180 | 0.0317 ± 0.0027 | 1.18 ± 0.022 | 0.988 ± 0.024 | 1.14 ± 0.0088 |
| FAN | 1,234 | 0.394 ± 0.034 | 3.58 ± 1.9 | 1.61 ± 0.7 | 2.63 ± 1.1 |
| **Spectral modal network** | 1,210 | **0.028 ± 0.012** | **0.368 ± 0.33** | **0.214 ± 0.055** | **0.828 ± 0.48** |
| Spectral modal network, no pair products | 1,198 | 0.288 ± 0.22 | 0.494 ± 0.22 | 0.443 ± 0.19 | 1.16 ± 0.41 |

These are results for the tested configurations: four analytic systems, about 1,200 parameters, 2,500 steps and three seeds. Within them:

- **Interpolation:** the spectral modal network has the lowest error on all four systems. Its error is about 2–3× below the best baseline on the harmonic and damped oscillators, and only 1.1–1.3× below on the coupled oscillators and the wave.
- **Parameter extrapolation (OOD):** one of the two spectral modal variants is best on every system.
- **Traveling wave:** the full model has the lowest mean error on every split, and it is the only model on this system whose mean long-time and joint errors are both below 1. Its joint error still varies widely across seeds (1.37, 0.49 and 0.62), and in seed 0 it is worse than SIREN (1.14). This system's true solution contains a second harmonic, which pair products can represent directly. That may explain the advantage, but these runs do not test it.
- **Single-frequency systems (harmonic, damped):** the variant without pair products has lower mean extrapolation errors than the full model, though with large seed variance. In the learned modes, the full model tends to place modes near p/2 and build the true frequency from their sum products. That fits the training window, but a small frequency error doubles and the phase drifts outside it. This is a hypothesis from the fitted parameters, not a tested result.
- **Coupled oscillators:** the two frequencies are unrelated, and no model extrapolates in time accurately. SIREN has the best joint error, and the variant without pair products has the best long-time and OOD errors.
- **Seed variance:** several extrapolation results vary widely between seeds. For example, the full model's long-time wave error ranges from 0.13 to 0.75, so three seeds are not enough to rank close results.

In these runs, pair products were associated with better extrapolation on the one system with harmonic structure and worse extrapolation on the two single-frequency systems. These results do not show that pair products help harmonic signals in general or hurt single-frequency ones. Testing that needs more systems, more seeds and controlled ablations.

Accurate extrapolation remains a limitation for every model here. Long-time and joint errors are near or above 1 on most systems, and where they are lower they vary widely across seeds.

![Long-time predictions on the traveling wave](results/benchmark/wave_trajectories.png)

Comparison plots for each system are in `results/benchmark/*_comparison.png`, and trajectory plots in `results/benchmark/*_trajectories.png`.

The FFT magnitude ignores phase, so the phase, energy and derivative diagnostics each capture a different kind of error. A small equation residual alone does not prove that a trajectory is accurate. These analytic benchmarks do not show that the model is better in general, mechanistically interpretable, able to discover physical laws, or a replacement for the FFT.

## References

- [Sitzmann et al., Implicit Neural Representations with Periodic Activation Functions](https://arxiv.org/abs/2006.09661).
- [Tancik et al., Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains](https://arxiv.org/abs/2006.10739).
- [Dong et al., FAN: Fourier Analysis Networks](https://arxiv.org/abs/2410.02675).

## License

Copyright 2026 J. Licensed under the [Apache License, Version 2.0](LICENSE); see [NOTICE](NOTICE).
