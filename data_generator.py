"""
data_generator.py  (3D Range-Doppler-Angle Multi-Label Version)
"""

import numpy as np
from config import *

# ─────────────────────────────────────────────────────────────────────────────
# Low-level helpers 
# ─────────────────────────────────────────────────────────────────────────────

def _beat_signal(R, v, theta, chirp_idx):
    tau       = 2 * R / c
    fd        = 2 * v / lambda_c
    fb        = S * tau
    t         = np.arange(Ns) / fs
    slow_time = chirp_idx * Tc
    return np.exp(1j * 2 * np.pi * ((fb + fd) * t + fd * slow_time))


def _build_cube(targets):
    cube = np.zeros((Nva, Nc, Ns), dtype=complex)
    for R, v, theta_deg, amp in targets:
        theta = np.deg2rad(theta_deg)
        for tx in range(Nt):
            for rx in range(Nr):
                va  = tx * Nr + rx
                pos = tx * (Nr * d) + rx * d
                sp  = 2 * np.pi * pos * np.sin(theta) / lambda_c
                for chirp in range(Nc):
                    cube[va, chirp, :] += (
                        amp * _beat_signal(R, v, theta, chirp) * np.exp(1j * sp)
                    )
    return cube


def _cube_to_rd(cube, snr_db=15):
    """
    cube -> Range FFT -> Doppler FFT -> Angle FFT -> dB -> normalise [0,1]
    Returns (16, 64, 512) float32.
    """
    snr_linear = 10 ** (snr_db / 10)
    noise_pwr  = 1.0 / snr_linear
    noise = (
        np.random.randn(*cube.shape) + 1j * np.random.randn(*cube.shape)
    ) * np.sqrt(noise_pwr / 2)
    cube = cube + noise

    # 1. Range FFT
    win_r = np.hanning(Ns)
    rfft  = np.fft.fft(cube * win_r, axis=2)[:, :, : Ns // 2]

    # 2. Doppler FFT
    win_d = np.hanning(Nc)
    dfft  = np.fft.fftshift(
        np.fft.fft(rfft * win_d[:, None], axis=1), axes=1
    )

    # 3. Angle FFT (Spatial FFT across virtual antennas)
    win_a = np.hanning(Nva)
    afft  = np.fft.fftshift(
        np.fft.fft(dfft * win_a[:, None, None], axis=0), axes=0
    )

    rda_power = np.abs(afft) ** 2
    rda_db    = 10 * np.log10(rda_power + 1e-12)
    rda_norm  = (rda_db - rda_db.min()) / (rda_db.max() - rda_db.min() + 1e-12)
    return rda_norm.astype(np.float32)

# ─────────────────────────────────────────────────────────────────────────────
# Per-class target descriptors (Hardware Limit + Strict Physics Edition)
# ─────────────────────────────────────────────────────────────────────────────

def _human_targets(rng):
    # Hardware Max Range & Angle. Physics Max Velocity: 12 m/s (Olympic Sprint)
    R_body = rng.uniform(2.0, 76.0)
    v_body = rng.uniform(0.2, 12.0) * rng.choice([-1, 1]) 
    theta  = rng.uniform(-90.0, 90.0)
    targets = [(R_body, v_body, theta, 1.0)]

    # Arms and legs swing faster than the body's core speed
    n_limbs = rng.integers(2, 4)
    for _ in range(n_limbs):
        v_offset = rng.uniform(1.0, 6.0) * rng.choice([-1, 1])
        v_limb   = v_body + v_offset
        targets.append((
            R_body + rng.uniform(-0.3, 0.3),
            v_limb,
            theta + rng.uniform(-4, 4),
            rng.uniform(0.05, 0.2),
        ))
    return targets


def _vehicle_targets(rng):
    # Hardware Max Range, Angle, and Velocity (97.4 m/s = ~217 mph)
    R     = rng.uniform(5.0, 76.0)
    v     = rng.uniform(5.0, 97.4) * rng.choice([-1, 1])
    theta = rng.uniform(-90.0, 90.0)
    amp   = rng.uniform(5.0, 15.0)
    targets = [(R, v, theta, amp)]

    # Occasional multipath/bumper reflection off the road
    if rng.random() > 0.4:
        targets.append((
            R + rng.uniform(-1.0, 1.0),
            v + rng.uniform(-0.5, 0.5),
            theta + rng.uniform(-2, 2),
            rng.uniform(0.5, 1.5),
        ))
    return targets


def _drone_targets(rng):
    # Hardware Max Range & Angle. Physics Max Velocity: 50 m/s (Racing Drones)
    R_body = rng.uniform(2.0, 76.0)
    v_body = rng.uniform(1.0, 50.0) * rng.choice([-1, 1])
    theta  = rng.uniform(-90.0, 90.0)
    amp    = rng.uniform(0.8, 1.2)
    targets = [(R_body, v_body, theta, amp)]

    # Rotors spinning extremely fast (creating wide micro-Doppler spread)
    blade_v_max = rng.uniform(15.0, 35.0)
    for sign in [-1, 1]:
        for frac, a_frac in zip([0.33, 0.66, 1.0], [0.35, 0.25, 0.15]):
            targets.append((
                R_body + rng.uniform(-0.5, 0.5),
                v_body + sign * frac * blade_v_max,
                theta  + rng.uniform(-6, 6),
                rng.uniform(a_frac * 0.8, a_frac * 1.2),
            ))
    return targets


def _other_targets(rng):
    # Clutter everywhere, but essentially stationary (wind-blown trees/signs)
    n = rng.integers(3, 8)
    targets = []
    for _ in range(n):
        R   = rng.uniform(1.0, 76.5)
        # Max velocity 1.5 m/s for heavy wind moving branches
        v   = rng.uniform(-1.5, 1.5) 
        th  = rng.uniform(-90.0, 90.0)
        amp = rng.uniform(0.02, 0.3)
        targets.append((R, v, th, amp))
    return targets

_GENERATORS = {
    "Human":   _human_targets,
    "Vehicle": _vehicle_targets,
    "Drone":   _drone_targets,
    "Others":  _other_targets,
}

# ─────────────────────────────────────────────────────────────────────────────
# Public API (Upgraded for Multi-Label)
# ─────────────────────────────────────────────────────────────────────────────

def generate_multi_rd_map(present_classes, snr_db=None, seed=None):
    """
    Generates a single 3D RDA map containing MULTIPLE target classes.
    Returns the map and a multi-hot encoded label vector.
    """
    rng = np.random.default_rng(seed)
    snr = snr_db if snr_db is not None else rng.uniform(8, 20)
    
    all_targets = []
    label = np.zeros(NUM_CLASSES, dtype=np.float32) # e.g. [0., 0., 0., 0.]

    for cls in present_classes:
        all_targets.extend(_GENERATORS[cls](rng))
        label[CLASS_TO_IDX[cls]] = 1.0              # Mark class as present (1.0)

    cube    = _build_cube(all_targets)
    rd_map  = _cube_to_rd(cube, snr_db=snr)
    return rd_map, label

def generate_rd_map(class_name, snr_db=None, seed=None):
    """ Backward compatibility wrapper for test.py quick mode """
    return generate_multi_rd_map([class_name], snr_db, seed)

def build_dataset(n_per_class=500, snr_range=(8, 20), seed=42):
    rng        = np.random.default_rng(seed)
    maps, labels = [], []
    
    # We will generate total samples = n_per_class * 4 
    # to maintain roughly the same dataset size for training.
    total = n_per_class * NUM_CLASSES 
    print(f"Generating {total} MULTI-LABEL 3D RDA scenes ...")

    for i in range(total):
        # Randomly choose if this scene has 1, 2, or 3 targets simultaneously
        n_targets = rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1])
        present_classes = rng.choice(CLASSES, size=n_targets, replace=False)
        
        snr    = rng.uniform(*snr_range)
        s_seed = int(rng.integers(0, 2**31))
        
        rd, lbl = generate_multi_rd_map(present_classes, snr_db=snr, seed=s_seed)
        maps.append(rd)
        labels.append(lbl)
        
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{total} scenes built", end="\r", flush=True)

    print(f"\nFinished building {total} multi-label samples.")
    X = np.stack(maps,  axis=0).astype(np.float32)
    # y is now float32 for PyTorch BCEWithLogitsLoss
    y = np.stack(labels, axis=0).astype(np.float32) 
    return X, y


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    # Let's preview 4 multi-target scenarios
    scenarios = [
        ["Human", "Drone"],
        ["Vehicle", "Drone"],
        ["Human", "Others"],
        ["Human", "Vehicle", "Drone"]
    ]

    fig = plt.figure(figsize=(18, 10))
    gs  = gridspec.GridSpec(2, 4, hspace=0.45, wspace=0.3)

    for col, present_classes in enumerate(scenarios):
        rd, lbl = generate_multi_rd_map(present_classes, snr_db=14, seed=col+10)
        
        # SQUISH 3D TO 2D FOR VISUALIZATION
        rd_plot = np.max(rd, axis=0)

        ax_img = fig.add_subplot(gs[0, col])
        ax_img.imshow(
            rd_plot, aspect="auto", origin="lower", cmap="viridis",
            extent=[range_axis[0], range_axis[-1], vel_axis[0], vel_axis[-1]],
            vmin=0, vmax=1,
        )
        title_str = " + ".join(present_classes)
        ax_img.set_title(title_str, fontsize=11, fontweight="bold")
        ax_img.set_xlabel("Range (m)")
        ax_img.set_ylabel("Velocity (m/s)")

        ax_dop = fig.add_subplot(gs[1, col])
        doppler_profile = rd_plot.sum(axis=1)
        ax_dop.plot(vel_axis, doppler_profile, linewidth=1.2)
        ax_dop.set_xlabel("Velocity (m/s)")
        ax_dop.set_ylabel("Power (summed)")
        ax_dop.set_title(f"Doppler Profile")
        ax_dop.grid(True, alpha=0.3)

    plt.suptitle("Multi-Target RDA map Previews", fontsize=14, fontweight="bold")
    plt.savefig("multi_target_preview.png", dpi=130, bbox_inches="tight")
    plt.show()