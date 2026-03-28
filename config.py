"""
Shared radar hardware parameters.
Edit here — all other modules import from this file.
"""

# ── Hardware ────────────────────────────────────────────────────────────────
c   = 3e8          # speed of light  (m/s)
fc  = 77e9         # carrier freq    (Hz)
B   = 1e9          # sweep bandwidth (Hz)
Tc  = 10e-6        # chirp duration  (s)
S   = B / Tc       # chirp slope     (Hz/s)

Ns  = 1024         # fast-time samples per chirp
Nc  = 64           # chirps per frame
Nt  = 4            # TX antennas
Nr  = 4            # RX antennas
Nva = Nt * Nr      # virtual aperture size = 16

d          = c / (2 * fc)   # λ/2 element spacing
fs         = Ns / Tc        # ADC sample rate
lambda_c   = c / fc         # wavelength

# ── Derived axes (pre-computed for reuse) ───────────────────────────────────
import numpy as np

freq_axis    = np.fft.fftfreq(Ns, d=1/fs)[:Ns//2]   # beat freq axis
range_axis   = c * freq_axis / (2 * S)                # range axis (m)

doppler_axis = np.fft.fftshift(np.fft.fftfreq(Nc, d=Tc))  # Doppler freq (Hz)
vel_axis     = doppler_axis * lambda_c / 2             # velocity axis (m/s)

spatial_freq = (np.arange(Nva) - Nva / 2) / Nva
angle_axis   = np.degrees(np.arcsin(np.clip(2 * spatial_freq, -1, 1)))

# ── RD-map input shape for the CNN ──────────────────────────────────────────
RD_ROWS = Nc          # Doppler bins  (64)
RD_COLS = Ns // 2     # Range bins    (512)

# ── Classes ─────────────────────────────────────────────────────────────────
CLASSES      = ["Human", "Vehicle", "Drone", "Others"]
NUM_CLASSES  = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
