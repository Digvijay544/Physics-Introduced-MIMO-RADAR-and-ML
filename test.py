"""
test.py — Interactive target tester (3D RDA Edition)
"""

import argparse
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import CLASSES, NUM_CLASSES, range_axis, vel_axis
from data_generator import _build_cube, _cube_to_rd, generate_rd_map
from model import get_model

# ─────────────────────────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────────────────────────

def load_model(checkpoint="best_model.pth", device="cpu"):
    from pathlib import Path
    if not Path(checkpoint).exists():
        print(f"\nERROR: {checkpoint} not found.")
        sys.exit(1)

    ckpt  = torch.load(checkpoint, map_location=device, weights_only=False)
    model_name = ckpt["args"].get("model", "cnn")
    dropout    = ckpt["args"].get("dropout", 0.5)
    model = get_model(model_name, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded {checkpoint}  (epoch {ckpt['epoch']},  "
          f"val acc={ckpt['val_acc']:.1%},  model={model_name.upper()})")
    return model

# ─────────────────────────────────────────────────────────────────────────────
# Predict from a raw target description
# ─────────────────────────────────────────────────────────────────────────────

def predict_from_params(model, targets, snr_db, device):
    cube   = _build_cube(targets)
    rd_map = _cube_to_rd(cube, snr_db=snr_db)

    # Add batch dimension to make it 4D (1, 16, 64, 512)
    tensor = torch.from_numpy(
        rd_map[np.newaxis, :, :, :].astype(np.float32)
    ).to(device)

    with torch.no_grad():
            # Run the model to get the raw outputs
            outputs = model(tensor)
            
            # 🔥 UPGRADE: Use Sigmoid for Multi-Label detection!
            probs = torch.sigmoid(outputs).squeeze().cpu().numpy()

            # ─── FINAL POST-PROCESSING: STRICT PHYSICS FILTER ───
            # If NO targets in the entire scene are moving at 12 m/s or slower,
            # it is physically impossible for a human to be present. Force to 0%.
            has_slow_target = any(abs(t[1]) <= 12.0 for t in targets)
            
            if not has_slow_target:
                human_idx = CLASSES.index("Human")
                probs[human_idx] = 0.0
            # ────────────────────────────────────────────────────

            # ─── INDUSTRY UPGRADE: CLASS-SPECIFIC THRESHOLDS ───
            # Humans are faint and easily masked, so we lower their detection threshold to 35%.
            THRESHOLDS = {
                "Human": 0.35,   
                "Vehicle": 0.50, 
                "Drone": 0.50,   
                "Others": 0.50   
            }

            detected = []
            for i, cls in enumerate(CLASSES):
                if probs[i] > THRESHOLDS[cls]:
                    detected.append(cls)

            if not detected:
                detected = ["None"]
            # ───────────────────────────────────────────────────
    
    pred_str = " + ".join(detected)

    print(f"\n  ─── MULTI-LABEL PREDICTION RESULT ──────────")
    print(f"  Detected Targets : {pred_str}")
    print(f"  Probabilities    :")
    for i, cls in enumerate(CLASSES):
        # In Sigmoid, they don't add up to 100%. Each is independent!
        print(f"    {cls:8s}: {probs[i]:.2%}")
    print(f"  ────────────────────────────────────────────\n")

    return (rd_map,
            pred_str,
            probs.max() if len(probs) > 0 else 0.0,
            dict(zip(CLASSES, probs.tolist())))

# ─────────────────────────────────────────────────────────────────────────────
# Plot RD map + probability bar chart side by side
# ─────────────────────────────────────────────────────────────────────────────

def plot_result(rd_map, pred_cls, confidence, probs, title=""):
    fig = plt.figure(figsize=(13, 4))
    gs  = gridspec.GridSpec(1, 2, width_ratios=[2.5, 1], wspace=0.35)

    if rd_map.ndim == 3:
        rd_map_plot = np.max(rd_map, axis=0) 
    else:
        rd_map_plot = rd_map

    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(
        rd_map_plot, aspect="auto", origin="lower", cmap="viridis",
        extent=[range_axis[0], range_axis[-1], vel_axis[0], vel_axis[-1]],
        vmin=0, vmax=1,
    )
    ax1.set_xlabel("Range (m)")
    ax1.set_ylabel("Velocity (m/s)")
    ax1.set_title(f"Range-Doppler Map (Max Projected)\n{title}", fontsize=11)
    ax1.axhline(0, color="white", linewidth=0.6, linestyle="--", alpha=0.5)

    ax2 = fig.add_subplot(gs[1])
    colors = ["#378ADD" if c == pred_cls else "#B4B2A9" for c in CLASSES]
    bars   = ax2.barh(CLASSES, [probs[c] * 100 for c in CLASSES],
                      color=colors, height=0.5)
    ax2.set_xlim(0, 110)
    ax2.set_xlabel("Probability (%)")
    ax2.set_title(f"Prediction\n{pred_cls}  ({confidence:.1%})", fontsize=11)
    ax2.axvline(50, color="gray", linewidth=0.5, linestyle="--", alpha=0.4)

    for bar, cls in zip(bars, CLASSES):
        w = bar.get_width()
        ax2.text(w + 1.5, bar.get_y() + bar.get_height() / 2,
                 f"{probs[cls]:.1%}", va="center", fontsize=10)

    plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1, wspace=0.3)
    plt.savefig("test_result.png", dpi=130, bbox_inches="tight")
    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# Helper — safe float/int input with default
# ─────────────────────────────────────────────────────────────────────────────

def ask(prompt, default, cast=float):
    raw = input(f"  {prompt} [{default}]: ").strip()
    if raw == "":
        return cast(default)
    try:
        return cast(raw)
    except ValueError:
        return cast(default)

def ask_choice(prompt, options):
    print(f"\n  {prompt}")
    for i, o in enumerate(options, 1):
        print(f"    {i}. {o}")
    while True:
        raw = input("  Enter number: ").strip()
        try:
            idx = int(raw) - 1
            if 0 <= idx < len(options):
                return options[idx]
        except ValueError:
            pass
        print("  Please enter a valid number.")

# ─────────────────────────────────────────────────────────────────────────────
# Modes
# ─────────────────────────────────────────────────────────────────────────────

def mode_custom(model, device):
    targets = []
    n = ask("How many target components", 1, int)
    
    print("\n  [INFO] Hardware Limits based on config.py:")
    print("  - Range limit    : 0.0 to 76.8 m")
    print("  - Velocity limit : -97.4 to +97.4 m/s")
    print("  - Angle limit    : -90.0 to +90.0 °\n")

    for i in range(n):
        print(f"  Component {i+1} of {n}:")
        R     = ask("Range (0 to 76.8 m)               ",   30.0)
        v     = ask("Velocity (-97.4 to 97.4 m/s)      ",   15.0)
        theta = ask("Angle (-90.0 to 90.0 °)           ",    0.0)
        amp   = ask("Amplitude (1.0 = normal, 5 = high)",    1.0)
        
        if not (0 <= R <= 76.8):
            print("    [!] Warning: Range is out of bounds.")
        if not (-97.4 <= v <= 97.4):
            print("    [!] Warning: Velocity will cause aliasing.")
        if not (-90.0 <= theta <= 90.0):
            print("    [!] Warning: Angle exceeds field of view.")

        targets.append((R, v, theta, amp))
        print("") 

    snr = ask("SNR in dB", 15.0)
    
    # Run the Neural Network
    rd_map, pred_str, conf, probs = predict_from_params(model, targets, snr, device)
    detected_classes = [c for c in CLASSES if probs[c] > 0.5]
    
# ─── CLUSTERING HEURISTIC (Mapping components to AI predictions) ───
    print(f"  ─── COMPONENT BREAKDOWN ────────────────────")
    print(f"  Total AI Targets Detected : {len(detected_classes)}")
    
    if len(detected_classes) > 0 and len(targets) > 0:
        # Group components by Range (expand to 6 meters to group messy targets)
        clusters = []
        for i, t in enumerate(targets):
            matched = False
            for cluster in clusters:
                if abs(t[0] - cluster['range_center']) < 3.5:
                    cluster['components'].append(i + 1)
                    cluster['amplitudes'].append(t[3])
                    cluster['velocities'].append(t[1]) # Now tracking velocity!
                    matched = True
                    break
            if not matched:
                clusters.append({
                    'range_center': t[0], 
                    'components': [i + 1], 
                    'amplitudes': [t[3]],
                    'velocities': [t[1]]
                })
        
        # Smart Match based on Amplitude AND Velocity
        for cluster in clusters:
            avg_amp = sum(cluster['amplitudes']) / len(cluster['amplitudes'])
            v_spread = max(cluster['velocities']) - min(cluster['velocities'])
            avg_v = sum(cluster['velocities']) / len(cluster['velocities'])
            
            assigned_class = "Unknown"
            
            if "Vehicle" in detected_classes and avg_amp >= 2.0:
                assigned_class = "Vehicle"
            elif "Others" in detected_classes and abs(avg_v) <= 0.5 and v_spread <= 1.0:
                assigned_class = "Others" # Static or very slow objects
            elif "Drone" in detected_classes and v_spread > 8.0:
                assigned_class = "Drone"  # High velocity spread (spinning rotors)
            elif "Human" in detected_classes:
                assigned_class = "Human"  # Moderate velocity spread
            elif len(detected_classes) > 0:
                assigned_class = detected_classes[0] # Fallback

            comp_str = ", ".join(map(str, cluster['components']))
            print(f"  Components [{comp_str}] combined -> {assigned_class} (at ~{cluster['range_center']:.1f}m)")
    else:
        print("  No distinct targets mapped.")
    print(f"  ────────────────────────────────────────────\n")

    desc = "  ".join([f"R={t[0]:.0f}m" for t in targets])
    plot_result(rd_map, pred_str, conf, probs, title="Multi-Label Custom Test")

PRESETS = {
    "Human":   [(20,  1.2,  0,  1.0), (20,  2.8,  2,  0.12), (20, -1.5, -2,  0.08)],       
    "Vehicle": [(60, 25.0,  5, 7.0), (60, 25.4,  5, 0.9)],          
    "Drone":   [
        (30,  2.0, 10, 1.0),    # Main Body
        (30,  4.0, 12, 0.6),    # Inner blades 
        (30,  0.0,  8, 0.6),
        (30,  6.0, 11, 0.4),    # Mid blades 
        (30, -2.0,  9, 0.4),
        (30,  8.0, 13, 0.3),    # Outer blades 
        (30, -4.0,  7, 0.3)
    ],          
    "Others":  [(10,  0.1, -30, 0.15), (25,  0.0,  20, 0.10), (40, -0.2,   5, 0.08), (15,  0.3, -10, 0.20)],        
}
PRESET_SNR = {"Human": 15.0, "Vehicle": 18.0, "Drone": 14.0, "Others": 12.0}

def mode_quick(model, device):
    cls = ask_choice("Which class do you want to test?", CLASSES)
    use_preset = input(f"\n  Use preset {cls} parameters? (y/n) [y]: ").strip().lower()

    if use_preset in ("n", "no"):
        snr  = ask("SNR in dB", 15.0)
        seed = ask("Random seed", 42, int)
        from data_generator import generate_rd_map
        rd_map, _ = generate_rd_map(cls, snr_db=snr, seed=seed)

        tensor = torch.from_numpy(
            rd_map[np.newaxis, :, :, :].astype(np.float32)
        ).to(device)
        with torch.no_grad():
            probs_t = torch.softmax(model(tensor), dim=1).squeeze().cpu().numpy()
        pred  = CLASSES[probs_t.argmax()]
        conf  = float(probs_t.max())
        probs = dict(zip(CLASSES, probs_t.tolist()))

        print(f"\n  ─── PREDICTION RESULT ──────────────────────")
        print(f"  Target           : {cls}")
        print(f"  Final Prediction : {pred}")
        print(f"  Confidence       : {conf:.2%}")
        print(f"  Probabilities    :")
        for c, p in probs.items():
            print(f"    {c:8s}: {p:.2%}")
        print(f"  ────────────────────────────────────────────\n")

    else:
        snr     = PRESET_SNR[cls]          
        targets = PRESETS[cls]

        print(f"\n  ─── PRESET PARAMETERS FOR {cls.upper()} ──────────")
        print(f"  {'Range (m)':<10} | {'Vel (m/s)':<10} | {'Angle (°)':<10} | {'Amplitude':<10}")
        print(f"  " + "─"*50)
        for t in targets:
            print(f"  {t[0]:<10.1f} | {t[1]:<10.1f} | {t[2]:<10.1f} | {t[3]:<10.2f}")
        print(f"  SNR: {snr} dB")
        print(f"  ──────────────────────────────────────────────────")

        rd_map, pred, conf, probs = predict_from_params(model, targets, snr, device)

    plot_result(rd_map, pred, conf, probs, title=f"True={cls}   Pred={pred}")

def mode_batch(model, device):
    R     = ask("Range (m)",             30.0)
    theta = ask("Angle (degrees)",         0.0)
    amp   = ask("Amplitude",               1.0)
    snr   = ask("SNR (dB)",               15.0)
    v_min = ask("Velocity start (m/s)",  -30.0)
    v_max = ask("Velocity end (m/s)",     30.0)
    steps = ask("Number of steps",        20,  int)

    velocities = np.linspace(v_min, v_max, steps)
    results    = []

    for v in velocities:
        targets = [(R, float(v), theta, amp)]
        _, pred, conf, probs = predict_from_params(model, targets, snr, device)
        results.append((v, pred, conf, probs))
        bar = "█" * int(conf * 30)
        print(f"  v={v:7.1f} m/s  →  {pred:10s}  {conf:.1%}  {bar}")

    fig, ax = plt.subplots(figsize=(12, 4))
    colors = {"Human": "#378ADD", "Vehicle": "#D85A30", "Drone": "#1D9E75", "Others":  "#888780"}
    for cls in CLASSES:
        probs_line = [r[3][cls] * 100 for r in results]
        ax.plot(velocities, probs_line, label=cls, color=colors[cls], linewidth=2)

    ax.set_xlabel("Target Velocity (m/s)")
    ax.set_ylabel("Predicted Probability (%)")
    ax.set_title(f"Class probability vs velocity  (R={R:.0f} m, θ={theta:.0f}°, amp={amp:.1f}, SNR={snr:.0f} dB)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
    plt.show()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default=None, choices=["custom", "quick", "batch"])
    parser.add_argument("--checkpoint", default="best_model.pth")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = load_model(args.checkpoint, device)

    mode = args.mode
    if mode is None:
        mode = ask_choice(
            "Select test mode:",
            ["custom  — enter your own R, v, θ, amplitude",
             "quick   — pick a class, use preset parameters",
             "batch   — sweep velocity, see prediction change"]
        ).split()[0]   

    if mode == "custom":
        mode_custom(model, device)
    elif mode == "quick":
        mode_quick(model, device)
    elif mode == "batch":
        mode_batch(model, device)

if __name__ == "__main__":
    main()