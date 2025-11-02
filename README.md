# Photonic Qudit-Based Time Crystals Simulator

An interactive real-time simulator for exploring discrete time crystals in photonic multi-level quantum systems. Construct Floquet operators, simulate Kerr-driven quantum dynamics, visualize phase-space evolution, and detect time-crystal signatures through spectral analysis.

## Overview

**Time crystals** are exotic quantum phases that spontaneously break discrete time-translation symmetry under periodic driving. This project implements a Floquet-engineering framework to simulate time-crystal phenomena in photonic qudits—higher-dimensional quantum systems that offer rich phase-space structure and control flexibility.

**Key capabilities:**
- Build Floquet operators for single and coupled photonic qudits
- Real-time Wigner function visualization with Numba acceleration
- Parametric exploration via interactive sliders
- FFT-based time-crystal detection (subharmonic signatures)
- Randomized parameter search to identify promising time-crystal configurations
- 60 FPS interactive GUI with live time-series and spectral analysis

## Installation

### Requirements
- Python 3.8+
- NumPy
- SciPy
- Pygame
- Numba (optional, for JIT Wigner acceleration)

### Setup

```bash
pip install numpy scipy pygame numba
```

## Running the Simulator

```bash
python run.py
```

The application will launch a 1100×720 window displaying:
1. **Time Series** (top-left): \(\langle X \rangle\) expectation value evolution
2. **Wigner Function** (top-right): Phase-space quasi-probability distribution
3. **FFT Spectrum** (middle): Frequency content of time-series data
4. **Control Panel** (bottom): Sliders and search buttons

---

## Usage Guide

### Basic Workflow

1. **Start the simulator** with default parameters (single-qudit, K=3.0, chi=0.12)
2. **Press SPACE** to begin evolution
3. **Watch the plots**: Time-series shows oscillations, Wigner function evolves, FFT builds up
4. **Adjust sliders** to explore parameter space
5. **Click APPLY** to commit changes and rebuild the Floquet operator
6. **Use Preset TC** to jump to a known time-crystal configuration

### Finding Time Crystals

Time crystals exhibit **subharmonic oscillations**—peaks in the FFT at half (or lower fractions) of the driving frequency.

**Visual signatures:**
- FFT shows prominent peak at \(\approx 0.5\) cycles/period (red vertical line)
- Subharmonic ratio (bottom of FFT panel) > 0.3–0.5 indicates potential time-crystal
- Wigner function shows structured patterns rather than diffuse noise

**Using Search:**
1. Click **"Search TC"** to run randomized parameter sweep (18 samples × 100 steps each)
2. Best candidates auto-populate the sliders
3. Click **"APPLY"** to load the top candidate
4. Inspect results

### Advanced: Mode Switching

- **Single mode** (\(d\) qudits): Kerr-driven single-mode dynamics
- **Coupled mode** (\(d \times d\) qudits): Two-mode system with Kerr + cross-coupling
  - Click **"Toggle Mode"** to switch
  - Increase \(J\) slider for stronger coupling effects

---

## Physics Background

### Floquet Engineering

Under periodic driving with period \(T\), the Floquet operator is:

$$ U(T) = \mathcal{T} \exp\left(-i \int_0^T H(t) \, dt\right)$$

For the kick-and-drift decomposition:

$$
U = e^{-i H_{\text{Kerr}} (T - t_{\text{kick}})} e^{-i H_{\text{kick}} t_{\text{kick}}}
$$

where:
- $H_{\text{Kerr}} = \chi n(n-1)$ (photonic nonlinearity)
- $H_{\text{kick}} = K(a + a^\dagger)$ (linear drive)

Repeated application creates a "discrete time-crystal" when the system returns to near-identical states at multiples of some integer $ (\tau > 1) $ (not just $(T)$).

### Wigner Function

The Wigner function provides a phase-space picture of quantum dynamics:

$$
W(\alpha) = \frac{2}{\pi} \text{Tr}\left[ D(\alpha) \rho D^\dagger(\alpha) (-1)^{\hat{n}} \right]
$$

Negative regions indicate non-classical behavior; structured patterns often correlate with coherence and time-crystalline order.

### Subharmonic Detection

FFT analysis reveals the oscillation period. A time-crystal typically shows:
- Dominant frequency at the driving frequency $(f_d)$
- Secondary peak at $(f_d / 2)$ (half-period oscillation)

The **subharmonic ratio** quantifies this signature:

$$
\text{score} = \frac{|\text{FFT}(f_d/2)|}{|\text{FFT}(f_{\text{dominant}})|}
$$

Values > 0.3 suggest possible time-crystal behavior.

---

## Key Parameters

| Parameter | Range | Role |
|-----------|-------|------|
| **K** | 0–8 | Drive amplitude (controls excitation) |
| **chi** | 0–0.6 | Kerr coefficient (nonlinearity strength) |
| **T** | 0.3–2.0 | Floquet period (driving frequency inverse) |
| **d** | 6–20 | Hilbert dimension (larger = more levels) |
| **J** | 0–1.5 | Coupling strength (coupled-mode only) |
| **Wigner NX/NY** | 24–150 | Phase-space resolution |

**Recommended starting point for time-crystals:**
- K = 4.5, chi = 0.12, T = 1.0, d = 12, J = 0.08

---

## Performance Notes

- **Numba acceleration**: If available, Wigner computation is ~10–50× faster via JIT + parallelization
- **Resolution tradeoff**: Higher Wigner NX/NY improves visualization clarity but increases computation cost
- **Target FPS**: 60 Hz rendering; simulation step rate is decoupled
- **Memory**: Hilbert dimension d=20 requires ~1.6 MB for Floquet operator storage

---

## Troubleshooting

**Simulator runs slowly:**
- Reduce Wigner resolution (NX/NY sliders)
- Ensure Numba is installed and properly JIT-compiling
- Check system resources

**No visible subharmonic peaks:**
- Parameters may not support time-crystal phase; try "Preset TC" or "Search TC"
- Increase simulation duration (more periods → better FFT resolution)
- Try different Hilbert dimensions

**Wigner function looks noisy:**
- May indicate chaotic or ergodic regime rather than ordered time-crystal
- Try reducing K (drive amplitude)

---

## References

- Time crystals in Floquet systems: *Phys. Rev. Lett.* **134**, 160601 (2024)
- Photonic qudits and time-crystal observation: *arXiv:2012.08217*
- Discrete time crystals: Wilczek, *Phys. Rev. Lett.* **109**, 160401 (2012)

---
