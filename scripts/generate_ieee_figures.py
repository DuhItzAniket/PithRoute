#!/usr/bin/env python3
"""Generate publication-quality vector SVG figures for IEEE JSAC / GLOBECOM / ICC
directly from `pith-eval` CSV logs (zero external dependencies).
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

PALETTE = {
    "classical_ip_arq": ("#C0392B", "Classical IP + ARQ", "4,3"),
    "static_compression_50pct": ("#D68910", "Static 50% Pruning", "6,2,2,2"),
    "pithroute_magnitude_adaptive": ("#2980B9", "PithRoute (Magnitude)", "None"),
    "pithroute_sensitivity_adaptive": ("#8E44AD", "PithRoute (Sensitivity)", "2,2"),
    "pithroute_joint_pareto": ("#1E8449", "PithRoute (Joint Pareto)", "None"),
}


def load_ablation_csv(path: Path) -> Dict[str, List[dict]]:
    series: Dict[str, List[dict]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            series[row["mode"]].append(
                {
                    "snr_db": float(row["snr_db"]),
                    "acc": float(row["task_accuracy"]) * 100.0,
                    "bw": float(row["bandwidth_saved_pct"]),
                    "p99_us": max(1.0, float(row["p99_latency_us"])),
                }
            )
    for pts in series.values():
        pts.sort(key=lambda r: r["snr_db"])
    return series


def _svg_line_chart(
    title: str,
    xlabel: str,
    ylabel: str,
    series: Dict[str, List[Tuple[float, float]]],
    y_min: float,
    y_max: float,
    log_y: bool = False,
) -> str:
    w, h = 760, 440
    ml, mr, mt, mb = 78, 30, 48, 62
    pw, ph = w - ml - mr, h - mt - mb

    xs = [x for pts in series.values() for x, _ in pts]
    x_min, x_max = min(xs), max(xs)

    def sx(x: float) -> float:
        return ml + (x - x_min) / max(x_max - x_min, 1e-9) * pw

    def sy(y: float) -> float:
        if log_y:
            ly = math.log10(max(y, 1e-3))
            lmin, lmax = math.log10(y_min), math.log10(y_max)
            return mt + ph - (ly - lmin) / max(lmax - lmin, 1e-9) * ph
        return mt + ph - (y - y_min) / max(y_max - y_min, 1e-9) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        '<style>text{font-family:Helvetica,Arial,sans-serif;fill:#1B2631}.title{font-size:16px;font-weight:700}.axis{font-size:12px}.tick{font-size:11px;fill:#424949}.legend{font-size:11px}</style>',
        f'<text x="{w/2:.1f}" y="28" text-anchor="middle" class="title">{title}</text>',
    ]

    # Grid & Y ticks
    if log_y:
        exp_min, exp_max = int(math.floor(math.log10(y_min))), int(math.ceil(math.log10(y_max)))
        y_ticks = [10.0**e for e in range(exp_min, exp_max + 1)]
    else:
        step = (y_max - y_min) / 5.0
        y_ticks = [y_min + i * step for i in range(6)]

    for yt in y_ticks:
        yp = sy(yt)
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="#E5E8E8" stroke-width="1"/>')
        lbl = f"{yt:.0f}" if yt >= 1 else f"{yt:.1f}"
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" class="tick">{lbl}</text>')

    # X ticks
    unique_x = sorted(set(xs))
    for xt in unique_x:
        xp = sx(xt)
        parts.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" stroke="#F2F4F4" stroke-width="1"/>')
        parts.append(f'<text x="{xp:.1f}" y="{mt+ph+18}" text-anchor="middle" class="tick">{xt:.0f}</text>')

    # Axes border
    parts.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#2C3E50" stroke-width="1.3"/>')
    parts.append(f'<text x="{ml+pw/2:.1f}" y="{h-16}" text-anchor="middle" class="axis">{xlabel}</text>')
    parts.append(
        f'<text x="20" y="{mt+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {mt+ph/2:.1f})" class="axis">{ylabel}</text>'
    )

    # Data series
    legend_entries = []
    for mode, pts in series.items():
        color, label, dash = PALETTE.get(mode, ("#34495E", mode, "None"))
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "None" else ""
        stroke_w = "2.8" if mode == "pithroute_joint_pareto" else "2.0"
        d = " ".join(
            f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts)
        )
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{stroke_w}"{dash_attr}/>')
        for x, y in pts:
            r = "4.0" if mode == "pithroute_joint_pareto" else "3.0"
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="{r}" fill="{color}"/>')
        legend_entries.append((color, label, dash_attr))

    # Legend box (bottom-right for accuracy, top-right for latency)
    lx = ml + pw - 215
    ly = mt + (ph - len(legend_entries) * 19 - 14) if not log_y else mt + 12
    lh = len(legend_entries) * 19 + 12
    parts.append(f'<rect x="{lx}" y="{ly}" width="205" height="{lh}" rx="4" fill="#FFFFFF" fill-opacity="0.92" stroke="#BDC3C7"/>')
    for idx, (color, label, dash_attr) in enumerate(legend_entries):
        cy = ly + 15 + idx * 19
        parts.append(f'<line x1="{lx+10}" y1="{cy}" x2="{lx+34}" y2="{cy}" stroke="{color}" stroke-width="2.4"{dash_attr}/>')
        parts.append(f'<text x="{lx+42}" y="{cy+4}" class="legend">{label}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_stress_bar_chart(stress_csv: Path) -> str:
    rows = []
    with open(stress_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "sessions": row["num_sessions"],
                    "p50": float(row["p50_us"]),
                    "p99": float(row["p99_us"]),
                    "p999": float(row["p999_us"]),
                    "gbps": float(row["throughput_gbps"]),
                }
            )

    w, h = 760, 400
    ml, mr, mt, mb = 78, 30, 48, 62
    pw, ph = w - ml - mr, h - mt - mb
    y_max = max(r["p999"] for r in rows) * 1.25

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        '<style>text{font-family:Helvetica,Arial,sans-serif;fill:#1B2631}.title{font-size:16px;font-weight:700}.axis{font-size:12px}.tick{font-size:11px;fill:#424949}.val{font-size:10px;font-weight:700}</style>',
        f'<text x="{w/2:.1f}" y="28" text-anchor="middle" class="title">GistUPF Multi-Session Tail-Latency Scaling (FP16 [1, 256, 8, 8])</text>',
    ]

    for i in range(6):
        yt = y_max * i / 5.0
        yp = mt + ph - (yt / y_max) * ph
        parts.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="#E5E8E8"/>')
        parts.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" class="tick">{yt:.0f}</text>')

    # 50 us real-time budget reference line
    if 50.0 < y_max:
        y50 = mt + ph - (50.0 / y_max) * ph
        parts.append(f'<line x1="{ml}" y1="{y50:.1f}" x2="{ml+pw}" y2="{y50:.1f}" stroke="#C0392B" stroke-width="1.5" stroke-dasharray="5,3"/>')
        parts.append(f'<text x="{ml+pw-6}" y="{y50-5:.1f}" text-anchor="end" class="val" fill="#C0392B">50 µs Target Budget</text>')

    group_w = pw / len(rows)
    bar_w = min(44.0, group_w * 0.22)
    metrics = [("p50", "#2980B9", "P50"), ("p99", "#E67E22", "P99"), ("p999", "#8E44AD", "P99.9")]

    for gi, r in enumerate(rows):
        gx = ml + gi * group_w + group_w / 2.0
        for mi, (k, color, _) in enumerate(metrics):
            bx = gx + (mi - 1.5) * (bar_w + 4)
            bh = (r[k] / y_max) * ph
            by = mt + ph - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            parts.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-4:.1f}" text-anchor="middle" class="val">{r[k]:.1f}</text>')
        parts.append(
            f'<text x="{gx:.1f}" y="{mt+ph+18}" text-anchor="middle" class="tick">{r["sessions"]} Sessions ({r["gbps"]:.1f} Gbps)</text>'
        )

    parts.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#2C3E50" stroke-width="1.3"/>')
    parts.append(f'<text x="{ml+pw/2:.1f}" y="{h-16}" text-anchor="middle" class="axis">Concurrent 6G Semantic PDU Sessions</text>')
    parts.append(f'<text x="20" y="{mt+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {mt+ph/2:.1f})" class="axis">Forwarding Latency (µs)</text>')

    # Legend
    lx, ly = ml + 14, mt + 10
    parts.append(f'<rect x="{lx}" y="{ly}" width="210" height="26" rx="4" fill="#FFFFFF" stroke="#BDC3C7"/>')
    for mi, (_, color, lbl) in enumerate(metrics):
        cx = lx + 10 + mi * 68
        parts.append(f'<rect x="{cx}" y="{ly+7}" width="12" height="12" fill="{color}" rx="2"/>')
        parts.append(f'<text x="{cx+17}" y="{ly+17}" class="tick">{lbl}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation-csv", type=Path, required=True)
    parser.add_argument("--stress-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--subtitle",
        type=str,
        default="Split ResNet-18 (CIFAR-10) + NVIDIA Sionna 5G LDPC, 3GPP TDL-C",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_ablation_csv(args.ablation_csv)

    acc_series = {m: [(r["snr_db"], r["acc"]) for r in pts] for m, pts in data.items()}
    lat_series = {m: [(r["snr_db"], r["p99_us"]) for r in pts] for m, pts in data.items()}
    bw_series = {m: [(r["snr_db"], r["bw"]) for r in pts] for m, pts in data.items()}

    (args.out_dir / "fig1_accuracy_vs_snr.svg").write_text(
        _svg_line_chart(
            f"Top-1 Accuracy vs. SNR ({args.subtitle})",
            "Average Link SNR (dB)",
            "CIFAR-10 Top-1 Accuracy (%)",
            acc_series,
            y_min=0.0,
            y_max=100.0,
            log_y=False,
        ),
        encoding="utf-8",
    )
    (args.out_dir / "fig2_p99_latency_vs_snr.svg").write_text(
        _svg_line_chart(
            f"P99 End-to-End Forwarding Latency vs. SNR (Log Scale)",
            "Average Link SNR (dB)",
            "P99 Forwarding Latency (µs)",
            lat_series,
            y_min=10.0,
            y_max=50_000.0,
            log_y=True,
        ),
        encoding="utf-8",
    )
    (args.out_dir / "fig3_bandwidth_saved_vs_snr.svg").write_text(
        _svg_line_chart(
            "Channel-Adaptive Wireless Bandwidth Saved (%) vs. SNR",
            "Average Link SNR (dB)",
            "Bandwidth Saved (%)",
            bw_series,
            y_min=0.0,
            y_max=100.0,
            log_y=False,
        ),
        encoding="utf-8",
    )
    (args.out_dir / "fig4_tail_latency_scaling.svg").write_text(
        _svg_stress_bar_chart(args.stress_csv),
        encoding="utf-8",
    )
    print(f"Generated 4 IEEE SVG figures in {args.out_dir}")


if __name__ == "__main__":
    main()
