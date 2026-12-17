from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DEVICE_ORDER = ["xiaomi_m2103k19g", "oppo_cph2307", "xiaomi_23090ra98g"]
DEVICE_LABELS = {
    "xiaomi_m2103k19g": "Xiaomi M2103K19G\n(MT6833 · 3,5 GiB · A13)",
    "oppo_cph2307": "OPPO CPH2307\n(SM8350 · 7,1 GiB · A15)",
    "xiaomi_23090ra98g": "Xiaomi 23090RA98G\n(MT6886 · 11,1 GiB · A16)",
}


def sha256_file(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def audit_phase_a(phase_a_data: dict) -> dict:
    meta = phase_a_data["phase_a_metadata"]
    wins = phase_a_data["windows"]
    arr = np.array([w["window"] for w in wins], dtype=np.float64)
    ch_mean = arr.mean(axis=(0, 1))
    ch_std = arr.std(axis=(0, 1))
    # Dynamic motion across walking/stairs easily exceeds 0.05 g SD; flat desk is ~0.001 g
    is_stationary = bool(np.max(ch_std[:3]) < 0.02 and np.max(ch_std[3:]) < 0.05)
    cls = meta["live_classification"]
    return {
        "n_windows": int(meta["n_windows"]),
        "sensor_sync": meta["sensor_sync"],
        "signal_collection_ms": meta["signal_collection_ms"],
        "window_processing_ms": meta["window_processing_ms"],
        "total_display_latency_ms": meta["total_display_latency_ms"],
        "live_accuracy": float(cls["accuracy"]),
        "live_macro_f1": float(cls["macro_f1"]),
        "per_class_support": {k: int(v["support"]) for k, v in cls["per_class"].items()},
        "confusion_matrix": cls["confusion_matrix"],
        "raw_channel_means": [float(v) for v in ch_mean],
        "raw_channel_stds": [float(v) for v in ch_std],
        "is_physically_stationary": is_stationary,
    }


def decide_h32_status(session_rows: list[dict], phase_a_audits: dict[str, dict]) -> dict:
    devices = sorted({r["device_tag"] for r in session_rows})
    n_devices = len(devices)
    n_sessions = len(session_rows)
    all_release = all(r["build_mode"] == "release" for r in session_rows)
    all_tech_pass = bool(session_rows) and all(r["session_passed"] for r in session_rows)
    any_tech_pass = any(r["session_passed"] for r in session_rows)
    sync_ok = all(
        45.0 <= a["sensor_sync"]["acc_hz_mean"] <= 55.0
        and 45.0 <= a["sensor_sync"]["gyro_hz_mean"] <= 55.0
        and a["sensor_sync"]["sync_skew_p95_ms"] <= 40.0
        for a in phase_a_audits.values()
    )
    all_6_classes_present = all(
        all(cnt > 0 for cnt in a["per_class_support"].values())
        for a in phase_a_audits.values()
    )
    dynamic_motion_verified = all(not a["is_physically_stationary"] for a in phase_a_audits.values())

    if (
        n_devices >= 3
        and n_sessions >= 15
        and all_release
        and all_tech_pass
        and sync_ok
        and all_6_classes_present
    ):
        status = "SUPPORTED"
    elif any_tech_pass and not all_tech_pass:
        status = "PARTIALLY SUPPORTED"
    elif session_rows and not any_tech_pass:
        status = "NOT SUPPORTED"
    else:
        status = "INCONCLUSIVE"

    return {
        "status": status,
        "n_devices": n_devices,
        "n_sessions": n_sessions,
        "all_release": all_release,
        "all_technical_thresholds_passed": all_tech_pass,
        "sync_50hz_verified": sync_ok,
        "all_6_classes_labeled": all_6_classes_present,
        "dynamic_motion_verified": dynamic_motion_verified,
    }


def _aggregate_device(sessions: list[dict]) -> dict:
    def stats_of(vals: list[float]) -> dict:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    return {
        "n_sessions": len(sessions),
        "device_info": sessions[0]["device_start"],
        "sensor_hardware": sessions[0]["sensor_hardware"],
        "inference_mean_ms": stats_of([s["timings_ms"]["inference_ms"]["mean"] for s in sessions]),
        "inference_p95_ms": stats_of([s["timings_ms"]["inference_ms"]["p95"] for s in sessions]),
        "inference_p99_ms": stats_of([s["timings_ms"]["inference_ms"]["p99"] for s in sessions]),
        "preprocessing_mean_ms": stats_of([s["timings_ms"]["preprocessing_ms"]["mean"] for s in sessions]),
        "quantization_mean_ms": stats_of([s["timings_ms"]["quantization_ms"]["mean"] for s in sessions]),
        "window_processing_p95_ms": stats_of([s["timings_ms"]["window_processing_ms"]["p95"] for s in sessions]),
        "total_display_p95_ms": stats_of([s["timings_ms"]["total_display_latency_ms"]["p95"] for s in sessions]),
        "pss_max_mib": stats_of([s["memory_mib"]["max_sampled_pss_mib"] for s in sessions]),
        "rss_max_mib": stats_of([s["memory_mib"]["max_sampled_rss_mib"] for s in sessions]),
        "all_sessions_passed": all(s["session_passed"] for s in sessions),
    }


def build_plots(summary: dict, raw_sessions: list[dict], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    # 1. Latency by device & stage breakdown
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    x = np.arange(len(DEVICE_ORDER))
    inf_p95 = [summary["devices"][d]["inference_p95_ms"]["mean"] for d in DEVICE_ORDER]
    inf_p95_sd = [summary["devices"][d]["inference_p95_ms"]["std"] for d in DEVICE_ORDER]
    proc_p95 = [summary["devices"][d]["window_processing_p95_ms"]["mean"] for d in DEVICE_ORDER]
    proc_p95_sd = [summary["devices"][d]["window_processing_p95_ms"]["std"] for d in DEVICE_ORDER]
    disp_p95 = [summary["devices"][d]["total_display_p95_ms"]["mean"] for d in DEVICE_ORDER]
    disp_p95_sd = [summary["devices"][d]["total_display_p95_ms"]["std"] for d in DEVICE_ORDER]

    w = 0.34
    ax0 = axes[0]
    ax0.bar(x - w / 2, inf_p95, w, yerr=inf_p95_sd, capsize=4, color="#1d4ed8", label="Inférence invoke() p95")
    ax0.bar(x + w / 2, proc_p95, w, yerr=proc_p95_sd, capsize=4, color="#0d9488", label="Traitement fenêtre p95")
    for xi, vi, vp in zip(x, inf_p95, proc_p95):
        ax0.text(xi - w / 2, vi + 0.03, f"{vi:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax0.text(xi + w / 2, vp + 0.03, f"{vp:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels([DEVICE_LABELS[d] for d in DEVICE_ORDER], fontsize=8.2)
    ax0.set_ylabel("Latence p95 (ms)")
    ax0.set_ylim(0, max(proc_p95) * 1.35)
    ax0.set_title("Inférence INT8 vs Traitement fenêtre\n(Seuils : ≤ 128 ms et ≤ 1 280 ms)", fontsize=9.8, fontweight="bold")
    ax0.legend(frameon=True, fontsize=8.2, loc="upper right")
    ax0.grid(axis="y", alpha=0.25)

    ax1 = axes[1]
    ax1.bar(x, disp_p95, 0.48, yerr=disp_p95_sd, capsize=4, color="#311B92", label="Latence totale jusqu'à affichage UI (p95)")
    for xi, vd in zip(x, disp_p95):
        ax1.text(xi, vd + 0.6, f"{vd:.2f} ms", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([DEVICE_LABELS[d] for d in DEVICE_ORDER], fontsize=8.2)
    ax1.set_ylabel("Latence affichage p95 (ms)")
    ax1.set_ylim(0, max(disp_p95) * 1.25)
    ax1.set_title("Latence bout en bout avec rendu Flutter\n(Seuil pas temps réel : ≤ 1 280 ms)", fontsize=9.8, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(fig_dir / "h32_latency_by_device.png", dpi=300, facecolor="#ffffff")
    fig.savefig(fig_dir / "h32_latency_by_device.svg", facecolor="#ffffff")
    plt.close(fig)

    # 2. Memory PSS & RSS across 15 Release sessions vs 512 MiB threshold
    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    pss_vals = [summary["devices"][d]["pss_max_mib"]["mean"] for d in DEVICE_ORDER]
    pss_sd = [summary["devices"][d]["pss_max_mib"]["std"] for d in DEVICE_ORDER]
    rss_vals = [summary["devices"][d]["rss_max_mib"]["mean"] for d in DEVICE_ORDER]
    rss_sd = [summary["devices"][d]["rss_max_mib"]["std"] for d in DEVICE_ORDER]

    ax.bar(x - w / 2, pss_vals, w, yerr=pss_sd, capsize=4, color="#0d9488", label="PSS max échantillonné (moy. ± ET, 5 sessions)")
    ax.bar(x + w / 2, rss_vals, w, yerr=rss_sd, capsize=4, color="#64748b", label="RSS max échantillonné (moy. ± ET, 5 sessions)")
    ax.axhline(512.0, color="#b91c1c", linestyle="--", linewidth=1.4, label="Seuil préenregistré PSS ≤ 512 MiB")
    ax.axhline(359.53, color="#d97706", linestyle=":", linewidth=1.3, label="Réf. historique Debug (Xiaomi 23090RA98G : 359,5 MiB)")

    for xi, vp, vr in zip(x, pss_vals, rss_vals):
        ax.text(xi - w / 2, vp + 8, f"{vp:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.text(xi + w / 2, vr + 8, f"{vr:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([DEVICE_LABELS[d] for d in DEVICE_ORDER], fontsize=8.8)
    ax.set_ylabel("Mémoire processus (MiB)")
    ax.set_ylim(0, 560)
    ax.set_title("H3.2 — Mémoire Release (PSS & RSS) sur 3 smartphones physiques (15 sessions)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(fig_dir / "h32_memory_pss_rss.png", dpi=300, facecolor="#ffffff")
    fig.savefig(fig_dir / "h32_memory_pss_rss.svg", facecolor="#ffffff")
    plt.close(fig)

    # 3. Sensor sampling cadence & signal variance audit (Phase A)
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.4), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    acc_hz = [summary["phase_a"][d]["sensor_sync"]["acc_hz_mean"] for d in DEVICE_ORDER]
    gyro_hz = [summary["phase_a"][d]["sensor_sync"]["gyro_hz_mean"] for d in DEVICE_ORDER]
    acc_sd_g = [max(summary["phase_a"][d]["raw_channel_stds"][:3]) for d in DEVICE_ORDER]

    ax0 = axes[0]
    ax0.bar(x - w / 2, acc_hz, w, color="#1d4ed8", label="Accéléromètre (Hz)")
    ax0.bar(x + w / 2, gyro_hz, w, color="#0d9488", label="Gyroscope (Hz)")
    ax0.axhline(50.0, color="#334155", linestyle="--", linewidth=1.2, label="Cible 50 Hz")
    for xi, va, vg in zip(x, acc_hz, gyro_hz):
        ax0.text(xi - w / 2, va + 0.8, f"{va:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax0.text(xi + w / 2, vg + 0.8, f"{vg:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels([d.replace("_", "\n") for d in DEVICE_ORDER], fontsize=8.2)
    ax0.set_ylim(0, 62)
    ax0.set_ylabel("Fréquence mesurée (Hz)")
    ax0.set_title("Cadence capteurs Phase A (skew p95 ≤ 0,03 ms)", fontsize=9.5, fontweight="bold")
    ax0.legend(fontsize=8.0, loc="lower right")
    ax0.grid(axis="y", alpha=0.25)

    ax1 = axes[1]
    ax1.bar(x, acc_sd_g, 0.45, color="#dc2626", alpha=0.8)
    ax1.axhline(0.02, color="#0f172a", linestyle="--", linewidth=1.2, label="Seuil min. mouvement (0,02 g)")
    for xi, vs in zip(x, acc_sd_g):
        ax1.text(xi, vs + 0.001, f"{vs:.4f} g", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([d.replace("_", "\n") for d in DEVICE_ORDER], fontsize=8.2)
    ax1.set_ylim(0, 0.03)
    ax1.set_ylabel("Écart-type max accéléromètre (g)")
    ax1.set_title("Audit intégrité signal Phase A\n(Téléphones immobiles à plat → F1=0,042–0,048)", fontsize=9.5, fontweight="bold")
    ax1.legend(fontsize=8.0, loc="upper right")
    ax1.grid(axis="y", alpha=0.25)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(fig_dir / "h32_sensor_audit_phase_a.png", dpi=300, facecolor="#ffffff")
    fig.savefig(fig_dir / "h32_sensor_audit_phase_a.svg", facecolor="#ffffff")
    plt.close(fig)


def analyze_campaign(base_dir: Path, protocol_path: Path, model_path: Path) -> dict:
    raw_dir = base_dir / "raw"
    phase_a_audits: dict[str, dict] = {}
    for dev in DEVICE_ORDER:
        pa_path = raw_dir / f"h32_{dev}_phase_a.json"
        phase_a_audits[dev] = audit_phase_a(json.loads(pa_path.read_text()))

    raw_sessions: list[dict] = []
    session_rows: list[dict] = []
    for dev in DEVICE_ORDER:
        for sid in range(1, 6):
            s_path = raw_dir / f"h32_{dev}_session_{sid}.json"
            s_data = json.loads(s_path.read_text())
            raw_sessions.append(s_data)
            session_rows.append(
                {
                    "device_tag": s_data["device_tag"],
                    "session_number": int(s_data["session_number"]),
                    "build_mode": s_data["device_start"]["build_mode"],
                    "inference_mean_ms": s_data["timings_ms"]["inference_ms"]["mean"],
                    "inference_p95_ms": s_data["timings_ms"]["inference_ms"]["p95"],
                    "window_processing_p95_ms": s_data["timings_ms"]["window_processing_ms"]["p95"],
                    "total_display_p95_ms": s_data["timings_ms"]["total_display_latency_ms"]["p95"],
                    "max_sampled_pss_mib": s_data["memory_mib"]["max_sampled_pss_mib"],
                    "max_sampled_rss_mib": s_data["memory_mib"]["max_sampled_rss_mib"],
                    "session_passed": bool(s_data["session_passed"]),
                }
            )

    # Combine raw CSV rows into unified raw_measurements.csv
    unified_csv = base_dir / "raw_measurements.csv"
    with unified_csv.open("w", newline="") as out_f:
        writer = csv.writer(out_f)
        writer.writerow(
            [
                "device_tag",
                "session",
                "iteration",
                "activity_true",
                "activity_pred",
                "confidence",
                "buffer_fetch_us",
                "preprocessing_us",
                "quantization_us",
                "inference_us",
                "postprocessing_us",
                "window_processing_us",
                "total_display_us",
                "pss_kb",
                "rss_kb",
                "vm_hwm_kb",
            ]
        )
        for dev in DEVICE_ORDER:
            for sid in range(1, 6):
                c_path = raw_dir / f"h32_{dev}_session_{sid}_raw.csv"
                with c_path.open("r", newline="") as in_f:
                    reader = csv.reader(in_f)
                    next(reader)  # skip header
                    for row in reader:
                        writer.writerow([dev, *row])

    devices_agg = {
        dev: _aggregate_device([s for s in raw_sessions if s["device_tag"] == dev])
        for dev in DEVICE_ORDER
    }
    decision = decide_h32_status(session_rows, phase_a_audits)

    config = {
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "model_bytes": model_path.stat().st_size if model_path.exists() else None,
        "thresholds": {
            "inference_p95_ms_max": 128.0,
            "window_processing_p95_ms_max": 1280.0,
            "max_sampled_pss_mib_max": 512.0,
        },
        "warmup_iterations": 50,
        "measured_iterations_per_session": 500,
        "sessions_per_device": 5,
        "devices": {d: devices_agg[d]["device_info"] for d in DEVICE_ORDER},
    }
    (base_dir / "configuration.json").write_text(json.dumps(config, indent=2))

    summary = {
        "protocol": "reports/protocole_h32_deployment.md",
        "decision": decision,
        "devices": devices_agg,
        "phase_a": phase_a_audits,
        "sessions": session_rows,
    }
    (base_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    build_plots(summary, raw_sessions, base_dir / "figures")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze H3.2 multi-device Release campaign.")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("experiments/results/h32_deployment"),
    )
    parser.add_argument(
        "--protocol-path",
        type=Path,
        default=Path("reports/protocole_h32_deployment.md"),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("flutter_app/assets/har_model_int8.tflite"),
    )
    args = parser.parse_args()
    summary = analyze_campaign(args.base_dir, args.protocol_path, args.model_path)
    print(json.dumps(summary["decision"], indent=2))


if __name__ == "__main__":
    main()
