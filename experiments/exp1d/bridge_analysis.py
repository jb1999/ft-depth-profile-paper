"""Exp 1B ↔ 1D Bridge Analysis: Layerwise plasticity-causal coupling.

Two analyses:
  1. Layerwise coupling: Do layers with high fine-tuning plasticity (1B)
     also show high concept-erasure sensitivity (1D)?
  2. Gradient coherence vs slope: Does gradient coherence predict
     locality gradient slope across objectives?

Produces:
  - Plasticity vs causal-sensitivity scatter (raw + depth-residualized)
  - Gradient coherence vs slope scatter
  - JSON summary with Spearman correlations

Usage:
    MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    uv run python -m experiments.exp1d.bridge_analysis
"""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from src.utils.config import RESULTS_ROOT

logger = logging.getLogger(__name__)

EXP1B_DIR = RESULTS_ROOT / "exp1b"
EXP1D_DIR = RESULTS_ROOT / "exp1d" / "full"
FIGURES_DIR = EXP1D_DIR / "figures"

OBJECTIVES = ["o1_mlm", "o2_nsp", "o3_span_denoise", "o4_simcse", "o5_barlow_twins"]
CONCEPTS = ["negation", "sentiment", "entailment", "readability"]
ALL_LAYERS = list(range(12))

# Gradient statistics from spec.md — computed at initialization
GRADIENT_COHERENCE = {
    "o1_mlm": 0.079,
    "o2_nsp": 0.616,
    "o3_span_denoise": 0.129,
    "o4_simcse": 0.254,
    "o5_barlow_twins": 0.000,
}

# Per-sample gradient norm (mean-pooled over seq_len, 1600 samples)
GRADIENT_MAGNITUDE = {
    "o1_mlm": 7.4e-4,
    "o2_nsp": 4.1e-4,
    "o3_span_denoise": 1.1e-3,
    "o4_simcse": 1.4e-4,
    "o5_barlow_twins": 2.4e-2,
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_1b_plasticity(model: str = "bert-base", condition: str = "standard") -> dict:
    """Load per-depth delta-CKA from 1B locality gradient files.

    Returns dict: objective -> {"depths": [...], "deltas_cka": [...],
                                "deltas_procrustes": [...], "slope_cka": float, ...}
    """
    result = {}
    for obj in OBJECTIVES:
        path = EXP1B_DIR / model / obj / condition / "locality_gradient.json"
        if not path.exists():
            continue
        with open(path) as f:
            data = json.load(f)
        result[obj] = {
            "depths": data["depths"],
            "deltas_cka": data["deltas"]["cka"],
            "deltas_procrustes": data["deltas"]["procrustes"],
            "slope_cka": data["slopes"]["cka"],
            "slope_procrustes": data["slopes"]["procrustes"],
        }
    return result


def load_1d_causal_sensitivity() -> dict:
    """Load per-layer delta_C from 1D intervention summary.

    Returns dict: concept -> [delta_C at L0, L1, ..., L11]
    """
    path = EXP1D_DIR / "intervention_summary.json"
    with open(path) as f:
        data = json.load(f)

    result = {}
    for concept in CONCEPTS:
        if concept not in data:
            continue
        delta_cs = []
        for L in ALL_LAYERS:
            lk = f"layer_{L}"
            delta_cs.append(data[concept][lk]["target_delta_c_mean"])
        result[concept] = delta_cs
    return result


def interpolate_plasticity_to_layers(
    depths: list[float], deltas: list[float], n_layers: int = 12,
) -> list[float]:
    """Interpolate 1B plasticity from relative depths to absolute layer indices.

    1B measures at relative depths [0.10, 0.25, 0.40, 0.60, 0.75, 0.90, 1.00].
    Map to layer indices 0-11 by treating layer L as relative depth (L+1)/12.
    """
    layer_depths = [(L + 1) / n_layers for L in range(n_layers)]
    return list(np.interp(layer_depths, depths, deltas))


def residualize(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove linear trend (shared depth effect) from both variables."""
    depth = np.arange(len(x), dtype=float)
    # Fit and subtract linear depth trend from x
    cx = np.polyfit(depth, x, 1)
    x_resid = x - np.polyval(cx, depth)
    # Fit and subtract linear depth trend from y
    cy = np.polyfit(depth, y, 1)
    y_resid = y - np.polyval(cy, depth)
    return x_resid, y_resid


# ---------------------------------------------------------------------------
# Analysis 1: Layerwise plasticity ↔ causal sensitivity
# ---------------------------------------------------------------------------


def analyze_coupling(plasticity: dict, causal: dict) -> dict:
    """Correlate layerwise plasticity with causal sensitivity."""
    results = {}

    # --- Version A: Aggregate ---
    # Average plasticity across objectives, average delta_C across concepts
    all_plast = []
    for obj, d in plasticity.items():
        interp = interpolate_plasticity_to_layers(d["depths"], d["deltas_cka"])
        all_plast.append(interp)
    mean_plast = np.mean(all_plast, axis=0)

    all_causal = []
    for concept, dc in causal.items():
        all_causal.append(dc)
    mean_causal = np.mean(all_causal, axis=0)

    # Raw correlation
    rho_raw, p_raw = spearmanr(mean_plast, mean_causal)
    # Depth-residualized
    plast_resid, causal_resid = residualize(mean_plast, mean_causal)
    rho_resid, p_resid = spearmanr(plast_resid, causal_resid)

    results["version_a"] = {
        "plasticity_per_layer": mean_plast.tolist(),
        "causal_per_layer": mean_causal.tolist(),
        "spearman_raw": {"rho": float(rho_raw), "p": float(p_raw)},
        "spearman_residualized": {"rho": float(rho_resid), "p": float(p_resid)},
    }

    # --- Version B: By objective ---
    obj_results = {}
    for obj, d in plasticity.items():
        interp = np.array(interpolate_plasticity_to_layers(d["depths"], d["deltas_cka"]))
        rho, p = spearmanr(interp, mean_causal)
        interp_r, causal_r = residualize(interp, mean_causal)
        rho_r, p_r = spearmanr(interp_r, causal_r)
        obj_results[obj] = {
            "spearman_raw": {"rho": float(rho), "p": float(p)},
            "spearman_residualized": {"rho": float(rho_r), "p": float(p_r)},
        }
    results["version_b"] = obj_results

    # --- Version C: By concept ---
    concept_results = {}
    for concept, dc in causal.items():
        dc_arr = np.array(dc)
        rho, p = spearmanr(mean_plast, dc_arr)
        plast_r, dc_r = residualize(mean_plast, dc_arr)
        rho_r, p_r = spearmanr(plast_r, dc_r)
        concept_results[concept] = {
            "spearman_raw": {"rho": float(rho), "p": float(p)},
            "spearman_residualized": {"rho": float(rho_r), "p": float(p_r)},
        }
    results["version_c"] = concept_results

    return results


def plot_coupling(plasticity: dict, causal: dict, coupling: dict):
    """Three-panel figure: plasticity profile, causal profile, scatter."""
    va = coupling["version_a"]
    plast = np.array(va["plasticity_per_layer"])
    caus = np.array(va["causal_per_layer"])
    plast_r, caus_r = residualize(plast, caus)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel A: Layerwise plasticity profile
    ax = axes[0]
    for obj, d in plasticity.items():
        interp = interpolate_plasticity_to_layers(d["depths"], d["deltas_cka"])
        ax.plot(ALL_LAYERS, interp, "o-", alpha=0.5, markersize=4,
                label=obj.replace("o", "O").replace("_", " "))
    ax.plot(ALL_LAYERS, plast, "k^-", linewidth=2, markersize=6, label="Mean")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Delta-CKA (fine-tuning change)")
    ax.set_title("A. Layerwise plasticity (Exp 1B)")
    ax.legend(fontsize=7, loc="upper left")

    # Panel B: Layerwise causal sensitivity profile
    ax = axes[1]
    for concept, dc in causal.items():
        ax.plot(ALL_LAYERS, dc, "o-", alpha=0.6, markersize=4,
                label=concept.capitalize())
    ax.plot(ALL_LAYERS, caus, "k^-", linewidth=2, markersize=6, label="Mean")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean delta_C (concept erasure effect)")
    ax.set_title("B. Layerwise causal sensitivity (Exp 1D)")
    ax.legend(fontsize=8)
    ax.axhline(0, color="gray", ls="--", lw=0.5)

    # Panel C: Scatter — plasticity vs causal sensitivity
    ax = axes[2]
    # Raw
    ax.scatter(plast, caus, c=ALL_LAYERS, cmap="viridis", s=60, zorder=5,
               edgecolors="black", linewidth=0.5)
    for L in ALL_LAYERS:
        ax.annotate(f"L{L}", (plast[L], caus[L]), fontsize=7,
                    textcoords="offset points", xytext=(4, 4))

    # Fit line
    m, b = np.polyfit(plast, caus, 1)
    x_fit = np.linspace(plast.min(), plast.max(), 50)
    ax.plot(x_fit, m * x_fit + b, "r--", alpha=0.7)

    rho_raw = va["spearman_raw"]["rho"]
    p_raw = va["spearman_raw"]["p"]
    rho_resid = va["spearman_residualized"]["rho"]
    p_resid = va["spearman_residualized"]["p"]

    ax.set_xlabel("Mean plasticity (delta-CKA)")
    ax.set_ylabel("Mean causal sensitivity (delta_C)")
    ax.set_title(f"C. Coupling (rho={rho_raw:.2f}, p={p_raw:.3f})")
    ax.text(0.05, 0.95,
            f"Raw: rho={rho_raw:.2f}, p={p_raw:.3f}\n"
            f"Resid: rho={rho_resid:.2f}, p={p_resid:.3f}",
            transform=ax.transAxes, fontsize=8, va="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    fig.suptitle("Layerwise coupling: fine-tuning plasticity vs concept-erasure sensitivity",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "plasticity_causal_coupling.png", dpi=150)
    plt.close(fig)
    logger.info("Saved plasticity_causal_coupling.png")

    # Residualized scatter (supplementary)
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    ax2.scatter(plast_r, caus_r, c=ALL_LAYERS, cmap="viridis", s=60,
                edgecolors="black", linewidth=0.5, zorder=5)
    for L in ALL_LAYERS:
        ax2.annotate(f"L{L}", (plast_r[L], caus_r[L]), fontsize=7,
                     textcoords="offset points", xytext=(4, 4))
    m2, b2 = np.polyfit(plast_r, caus_r, 1)
    x_fit2 = np.linspace(plast_r.min(), plast_r.max(), 50)
    ax2.plot(x_fit2, m2 * x_fit2 + b2, "r--", alpha=0.7)
    ax2.set_xlabel("Plasticity residual (depth removed)")
    ax2.set_ylabel("Causal sensitivity residual (depth removed)")
    ax2.set_title(f"Depth-residualized coupling (rho={rho_resid:.2f}, p={p_resid:.3f})")
    ax2.axhline(0, color="gray", ls="--", lw=0.5)
    ax2.axvline(0, color="gray", ls="--", lw=0.5)
    fig2.tight_layout()
    fig2.savefig(FIGURES_DIR / "plasticity_causal_coupling_residualized.png", dpi=150)
    plt.close(fig2)
    logger.info("Saved plasticity_causal_coupling_residualized.png")


# ---------------------------------------------------------------------------
# Analysis 2: Gradient coherence vs slope
# ---------------------------------------------------------------------------


def analyze_coherence_vs_slope(plasticity: dict) -> dict:
    """Correlate gradient coherence with locality gradient slope.

    Also computes effective_update = coherence × magnitude, which should
    better predict slope by accounting for BarlowTwins (high magnitude,
    zero coherence) and NSP (high coherence, low magnitude).
    """
    objectives = []
    coherences = []
    magnitudes = []
    slopes_cka = []
    slopes_proc = []

    for obj in OBJECTIVES:
        if obj not in plasticity:
            continue
        objectives.append(obj)
        coherences.append(GRADIENT_COHERENCE[obj])
        magnitudes.append(GRADIENT_MAGNITUDE[obj])
        slopes_cka.append(plasticity[obj]["slope_cka"])
        slopes_proc.append(plasticity[obj]["slope_procrustes"])

    coh = np.array(coherences)
    mag = np.array(magnitudes)
    s_cka = np.array(slopes_cka)
    s_proc = np.array(slopes_proc)

    # Effective update: coherence × magnitude
    eff = coh * mag

    rho_cka, p_cka = spearmanr(coh, s_cka)
    rho_proc, p_proc = spearmanr(coh, s_proc)
    rho_eff_cka, p_eff_cka = spearmanr(eff, s_cka)
    rho_eff_proc, p_eff_proc = spearmanr(eff, s_proc)
    rho_mag_cka, p_mag_cka = spearmanr(mag, s_cka)

    return {
        "objectives": objectives,
        "coherences": coherences,
        "magnitudes": magnitudes,
        "effective_update": eff.tolist(),
        "slopes_cka": list(s_cka),
        "slopes_procrustes": list(s_proc),
        "spearman_cka": {"rho": float(rho_cka), "p": float(p_cka)},
        "spearman_procrustes": {"rho": float(rho_proc), "p": float(p_proc)},
        "spearman_effective_cka": {"rho": float(rho_eff_cka), "p": float(p_eff_cka)},
        "spearman_effective_proc": {"rho": float(rho_eff_proc), "p": float(p_eff_proc)},
        "spearman_magnitude_cka": {"rho": float(rho_mag_cka), "p": float(p_mag_cka)},
    }


def plot_coherence_vs_slope(coherence_results: dict):
    """Two-panel scatter: coherence vs slope, effective_update vs slope."""
    objs = coherence_results["objectives"]
    coh = np.array(coherence_results["coherences"])
    np.array(coherence_results["magnitudes"])
    eff = np.array(coherence_results["effective_update"])
    slopes = np.array(coherence_results["slopes_cka"])

    labels = {
        "o1_mlm": "MLM",
        "o2_nsp": "NSP",
        "o3_span_denoise": "Span\nDenoise",
        "o4_simcse": "SimCSE",
        "o5_barlow_twins": "Barlow\nTwins",
    }
    colors = ["C0", "C1", "C2", "C3", "C4"][:len(objs)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Panel A: Coherence vs slope
    rho_coh = coherence_results["spearman_cka"]["rho"]
    p_coh = coherence_results["spearman_cka"]["p"]

    ax1.scatter(coh, slopes, s=100, zorder=5, edgecolors="black",
                linewidth=0.5, c=colors)
    for i, obj in enumerate(objs):
        ax1.annotate(labels.get(obj, obj), (coh[i], slopes[i]),
                     fontsize=9, textcoords="offset points", xytext=(8, 5),
                     fontweight="bold")
    m, b = np.polyfit(coh, slopes, 1)
    x_fit = np.linspace(-0.05, max(coh) + 0.05, 50)
    ax1.plot(x_fit, m * x_fit + b, "r--", alpha=0.7)
    ax1.set_xlabel("Gradient coherence (mean/std ratio)", fontsize=11)
    ax1.set_ylabel("Locality gradient slope (delta-CKA)", fontsize=11)
    ax1.set_title(f"A. Coherence alone (rho={rho_coh:.2f}, p={p_coh:.3f})")
    ax1.set_xlim(-0.05, 0.7)

    # Panel B: Effective update vs slope
    rho_eff = coherence_results["spearman_effective_cka"]["rho"]
    p_eff = coherence_results["spearman_effective_cka"]["p"]

    ax2.scatter(eff, slopes, s=100, zorder=5, edgecolors="black",
                linewidth=0.5, c=colors)
    for i, obj in enumerate(objs):
        ax2.annotate(labels.get(obj, obj), (eff[i], slopes[i]),
                     fontsize=9, textcoords="offset points", xytext=(8, 5),
                     fontweight="bold")
    # Fit line
    m2, b2 = np.polyfit(eff, slopes, 1)
    x_fit2 = np.linspace(min(eff) - 0.0001, max(eff) + 0.0001, 50)
    ax2.plot(x_fit2, m2 * x_fit2 + b2, "r--", alpha=0.7)
    ax2.set_xlabel("Effective update (coherence x magnitude)", fontsize=11)
    ax2.set_ylabel("Locality gradient slope (delta-CKA)", fontsize=11)
    ax2.set_title(f"B. Effective update (rho={rho_eff:.2f}, p={p_eff:.3f})")

    fig.suptitle("Gradient coherence and effective update vs locality gradient slope",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "coherence_vs_slope.png", dpi=150)
    plt.close(fig)
    logger.info("Saved coherence_vs_slope.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info("Loading 1B plasticity data...")
    plasticity = load_1b_plasticity("bert-base", "standard")
    logger.info(f"  Loaded {len(plasticity)} objectives")

    logger.info("Loading 1D causal sensitivity data...")
    causal = load_1d_causal_sensitivity()
    logger.info(f"  Loaded {len(causal)} concepts")

    # Analysis 1: Layerwise coupling
    logger.info("Computing plasticity ↔ causal sensitivity coupling...")
    coupling = analyze_coupling(plasticity, causal)

    print("\n" + "=" * 70)
    print("ANALYSIS 1: LAYERWISE PLASTICITY ↔ CAUSAL SENSITIVITY COUPLING")
    print("=" * 70)

    va = coupling["version_a"]
    print("\nVersion A (aggregate across objectives & concepts):")
    print(f"  Raw Spearman:         rho={va['spearman_raw']['rho']:.3f}, "
          f"p={va['spearman_raw']['p']:.4f}")
    print(f"  Depth-residualized:   rho={va['spearman_residualized']['rho']:.3f}, "
          f"p={va['spearman_residualized']['p']:.4f}")

    print("\nVersion B (by objective, correlated with mean causal sensitivity):")
    for obj, r in coupling["version_b"].items():
        print(f"  {obj:20s}  raw rho={r['spearman_raw']['rho']:+.3f}  "
              f"resid rho={r['spearman_residualized']['rho']:+.3f}")

    print("\nVersion C (by concept, correlated with mean plasticity):")
    for concept, r in coupling["version_c"].items():
        print(f"  {concept:20s}  raw rho={r['spearman_raw']['rho']:+.3f}  "
              f"resid rho={r['spearman_residualized']['rho']:+.3f}")

    # Analysis 2: Gradient coherence vs slope
    logger.info("Computing gradient coherence vs slope...")
    coherence = analyze_coherence_vs_slope(plasticity)

    print("\n" + "=" * 70)
    print("ANALYSIS 2: GRADIENT COHERENCE VS LOCALITY GRADIENT SLOPE")
    print("=" * 70)

    print(f"\n  {'Objective':20s} {'Coherence':>10s} {'Magnitude':>10s} "
          f"{'Eff. Update':>12s} {'Slope (CKA)':>12s}")
    for i, obj in enumerate(coherence["objectives"]):
        print(f"  {obj:20s} {coherence['coherences'][i]:10.3f} "
              f"{coherence['magnitudes'][i]:10.1e} "
              f"{coherence['effective_update'][i]:12.1e} "
              f"{coherence['slopes_cka'][i]:12.4f}")

    print(f"\n  Spearman (coherence vs CKA slope):       "
          f"rho={coherence['spearman_cka']['rho']:.3f}, "
          f"p={coherence['spearman_cka']['p']:.4f}")
    print(f"  Spearman (magnitude vs CKA slope):       "
          f"rho={coherence['spearman_magnitude_cka']['rho']:.3f}, "
          f"p={coherence['spearman_magnitude_cka']['p']:.4f}")
    print(f"  Spearman (eff. update vs CKA slope):     "
          f"rho={coherence['spearman_effective_cka']['rho']:.3f}, "
          f"p={coherence['spearman_effective_cka']['p']:.4f}")
    print(f"  Spearman (coherence vs Procrustes slope): "
          f"rho={coherence['spearman_procrustes']['rho']:.3f}, "
          f"p={coherence['spearman_procrustes']['p']:.4f}")
    print(f"  Spearman (eff. update vs Proc. slope):   "
          f"rho={coherence['spearman_effective_proc']['rho']:.3f}, "
          f"p={coherence['spearman_effective_proc']['p']:.4f}")

    # Generate figures
    logger.info("Generating figures...")
    plot_coupling(plasticity, causal, coupling)
    plot_coherence_vs_slope(coherence)

    # Save summary
    summary = {
        "coupling": coupling,
        "coherence_vs_slope": coherence,
    }
    summary_path = EXP1D_DIR / "bridge_analysis.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
