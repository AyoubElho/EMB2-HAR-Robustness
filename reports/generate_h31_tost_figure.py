from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Exact observed values from experiments/results/h31_equivalence_20261210/summary.json (none_0)
FLOAT32_F1 = 0.9041
INT8_F1 = 0.9052
DELTA_F1 = 0.00108
CI95_LOW = -0.00026
CI95_HIGH = 0.00241
DELTA_MARGIN = 0.01


def build_figure(out_dir: Path, presentation_asset: Path | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11.5,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 1.1,
        }
    )

    fig, ax = plt.subplots(figsize=(8.0, 2.95), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    # Background zones: red outside [-0.01, +0.01], green inside [-0.01, +0.01]
    ax.axvspan(-0.03, -DELTA_MARGIN, color="#dc2626", alpha=0.10, zorder=0)
    ax.axvspan(DELTA_MARGIN, 0.03, color="#dc2626", alpha=0.10, zorder=0)
    ax.axvspan(-DELTA_MARGIN, DELTA_MARGIN, color="#0d9488", alpha=0.14, zorder=0)

    # Vertical dashed lines at equivalence thresholds -0.01 and +0.01
    ax.axvline(-DELTA_MARGIN, color="#b91c1c", linestyle="--", linewidth=1.6, zorder=2)
    ax.axvline(DELTA_MARGIN, color="#b91c1c", linestyle="--", linewidth=1.6, zorder=2)
    ax.axvline(0.0, color="#64748b", linestyle=":", linewidth=1.2, zorder=1)

    # 95% confidence interval and blue point marker
    y_pos = 0.47
    ax.errorbar(
        DELTA_F1,
        y_pos,
        xerr=[[DELTA_F1 - CI95_LOW], [CI95_HIGH - DELTA_F1]],
        fmt="o",
        color="#1d4ed8",
        ecolor="#1d4ed8",
        elinewidth=3.0,
        capsize=7,
        capthick=2.4,
        markersize=9.0,
        markeredgecolor="#0f172a",
        markeredgewidth=1.0,
        zorder=4,
    )

    # Annotations for scores, observed difference, and 95% CI
    ax.text(
        DELTA_F1,
        y_pos + 0.16,
        "ΔF1 = +0,00108\nIC 95 % : [−0,00026 ; +0,00241]",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#eff6ff",
            edgecolor="#1d4ed8",
            linewidth=1.1,
        ),
        zorder=5,
    )

    ax.text(
        0.0,
        0.15,
        "Zone d'équivalence\nacceptable [−0,01 ; +0,01]",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color="#0f766e",
    )
    ax.text(
        -0.02,
        0.15,
        "Hors marge\n(< −0,01)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#991b1b",
    )
    ax.text(
        0.02,
        0.15,
        "Hors marge\n(> +0,01)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#991b1b",
    )

    # Summary box with Float32 and INT8 scores
    ax.text(
        0.015,
        0.95,
        "Float32 = 0,9041  |  INT8 = 0,9052  |  ΔF1 = +0,00108",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.6,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(
            boxstyle="round,pad=0.32",
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
            linewidth=0.9,
        ),
    )

    # Legend
    legend_handles = [
        Patch(facecolor="#0d9488", alpha=0.22, edgecolor="#b91c1c", linestyle="--", label="Marge ±0,01"),
        Patch(facecolor="#dc2626", alpha=0.18, label="Hors marge"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=9.2,
    )

    ax.set_xlim(-0.03, 0.03)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    ax.set_xticks([-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03])
    ax.set_xticklabels(["−0,03", "−0,02", "−0,01", "0", "+0,01", "+0,02", "+0,03"], fontsize=10.5)
    ax.set_xlabel("Différence de Macro F1 : ΔF1 = F1(INT8) − F1(Float32)", fontsize=10.8, fontweight="bold", color="#0f172a")
    ax.set_title(
        "H3.1 — Test d'équivalence TOST (n = 30 sujets LOSO, graines 44, 55, 66)",
        fontsize=11.4,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )

    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    plt.tight_layout()

    png_path = out_dir / "h31_tost_equivalence.png"
    svg_path = out_dir / "h31_tost_equivalence.svg"
    fig.savefig(png_path, dpi=300, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(svg_path, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    if presentation_asset is not None:
        presentation_asset.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(svg_path, presentation_asset)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    build_figure(
        out_dir=root / "reports" / "figures",
        presentation_asset=root / "presentation" / "src" / "assets" / "h31_tost_equivalence.svg",
    )
    print("Generated h31_tost_equivalence.png (300 DPI) and h31_tost_equivalence.svg")
