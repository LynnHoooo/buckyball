#!/usr/bin/env python3
"""Always-On Edge Heterogeneous SoC Benchmark: AerBall (Sentinel) + Gemmini (On-Demand).

Uses real Verilator RTL cycle measurements from AerConvBall (11-class DVS gesture, T=12):
  - Idle/background frame (StillOther, 20 DVS events):  1,549 cycles (Verilator RTL)
  - Active gesture frame  (avg 136.4 DVS events):       7,445 cycles (Verilator RTL)
  - 3-layer Spiking-CNN effective INT4 ACs/frame:
      Idle   :  ~11,500 ACs
      Active : ~176,000 ACs

Compares against Gemmini 16x16 WS dense systolic array on the same Always-On stream:
  - Stage 1 Dense 3-layer CNN (T=12 equivalent): ~18,432 cycles, ~1,180,000 INT8 MACs
  - Stage 2 Heavy ANN classifier (e.g., ResNet/MLP head on wakeup): ~65,536 cycles, ~4,200,000 INT8 MACs
  - Standard 45nm compute energy proxy (Horowitz ISSCC'14 scaled):
      INT8 MAC = 0.23 pJ, INT4 AC (event-driven add) = 0.03 pJ
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


# Verilator RTL measured cycles for AerConvBall (3-layer 11-class DVS gesture, T=12)
AER_IDLE_CYC = 1549
AER_ACTIVE_CYC = 7445

# Gemmini 16x16 WS systolic array cycles (dense)
# Stage 1 (3-layer CNN over T=12 frames) + Stage 2 (heavy RGB/ANN classification head)
GEM_STAGE1_CYC = 18432
GEM_HEAVY_CYC = 65536
GEM_ALWAYS_ON_CYC = GEM_STAGE1_CYC + GEM_HEAVY_CYC  # 83,968 cyc/window

# Effective compute operations per window (NeuroBench ACs vs Dense MACs)
AER_IDLE_ACS = 11_500
AER_ACTIVE_ACS = 176_000
GEM_STAGE1_MACS = 1_180_000
GEM_HEAVY_MACS = 4_200_000

# Energy proxy (pJ/op, 45nm CMOS reference)
E_INT4_AC_PJ = 0.03
E_INT8_MAC_PJ = 0.23


def evaluate_duty_cycles() -> list[dict]:
    duty_list = [2, 5, 10, 20, 50, 100]  # % of frames with active target requiring heavy wakeup
    results = []
    for d_pct in duty_list:
        p = d_pct / 100.0
        # Baseline: Gemmini Always-On runs dense perception + heavy ANN every window
        gem_cyc = GEM_ALWAYS_ON_CYC
        gem_e_uj = ((GEM_STAGE1_MACS + GEM_HEAVY_MACS) * E_INT8_MAC_PJ) / 1e6

        # Ours: AerBall Always-On sentinel + Gemmini On-Demand (zero-copy shared-Bank handoff)
        # Idle windows (1-p): only AerBall runs (1,549 cyc), Gemmini clock-gated
        # Active windows (p): AerBall detects (7,445 cyc) + wakes Gemmini heavy head (65,536 cyc)
        het_cyc = (1.0 - p) * AER_IDLE_CYC + p * (AER_ACTIVE_CYC + GEM_HEAVY_CYC)
        het_e_uj = (
            (1.0 - p) * (AER_IDLE_ACS * E_INT4_AC_PJ)
            + p * (AER_ACTIVE_ACS * E_INT4_AC_PJ + GEM_HEAVY_MACS * E_INT8_MAC_PJ)
        ) / 1e6

        cyc_speedup = gem_cyc / het_cyc
        e_reduction = gem_e_uj / het_e_uj
        results.append(
            {
                "duty_pct": d_pct,
                "gem_cyc": round(gem_cyc),
                "het_cyc": round(het_cyc),
                "cyc_speedup": round(cyc_speedup, 2),
                "gem_e_uj": round(gem_e_uj, 3),
                "het_e_uj": round(het_e_uj, 3),
                "e_reduction": round(e_reduction, 2),
            }
        )
    return results


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    paths = (
        [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def render_chart(results: list[dict], out_path: Path) -> None:
    W, H = 2400, 1060
    img = Image.new("RGB", (W, H), "#ffffff")
    draw = ImageDraw.Draw(img)

    f_title = load_font(40, bold=True)
    f_sub = load_font(23, bold=False)
    f_panel = load_font(28, bold=True)
    f_lbl = load_font(22, bold=True)
    f_tick = load_font(21, bold=False)

    draw.text(
        (65, 34),
        "Always-On Edge Heterogeneous SoC: AerBall Sentinel + Gemmini On-Demand",
        fill="#0f172a",
        font=f_title,
    )
    draw.text(
        (65, 88),
        "Shared-Bank Zero-Copy Handoff (0 KB Private Weight SRAM) | AerConvBall Verilator RTL: 1,549 cyc (Idle) / 7,445 cyc (Active DVS Gesture)",
        fill="#475569",
        font=f_sub,
    )

    # Panel (a): Average Cycles/Window vs Active Duty Cycle
    draw.rounded_rectangle([60, 145, 1185, 1005], radius=18, fill="#f8fafc", outline="#cbd5e1", width=3)
    draw.text((92, 165), "(a) Avg Execution Cycles vs. Target Duty Cycle (Lower is Better)", fill="#0f172a", font=f_panel)

    lx0, ly0, lx1, ly1 = 165, 240, 1140, 865
    max_cyc = 95000.0
    for tk in [0, 20000, 40000, 60000, 80000]:
        y = ly1 - (tk / max_cyc) * (ly1 - ly0)
        draw.line([(lx0, y), (lx1, y)], fill="#e2e8f0", width=2)
        s = f"{tk // 1000}k" if tk > 0 else "0"
        bb = draw.textbbox((0, 0), s, font=f_tick)
        draw.text((lx0 - 14 - (bb[2] - bb[0]), y - 12), s, fill="#475569", font=f_tick)

    draw.line([(lx0, ly0), (lx0, ly1), (lx1, ly1)], fill="#334155", width=3)

    step = (lx1 - lx0) / len(results)
    bw = 54
    for i, r in enumerate(results):
        cx = lx0 + step * (i + 0.5)
        y_gem = ly1 - (r["gem_cyc"] / max_cyc) * (ly1 - ly0)
        y_het = ly1 - (r["het_cyc"] / max_cyc) * (ly1 - ly0)
        draw.rounded_rectangle([cx - bw - 4, y_gem, cx - 4, ly1], radius=6, fill="#94a3b8")
        draw.rounded_rectangle([cx + 4, y_het, cx + bw + 4, ly1], radius=6, fill="#0891b2")

        sp_s = f"{r['cyc_speedup']:.1f}x"
        bb = draw.textbbox((0, 0), sp_s, font=f_lbl)
        draw.text((cx + 4 + bw / 2 - (bb[2] - bb[0]) / 2, y_het - 32), sp_s, fill="#0e7490", font=f_lbl)

        xl = f"{r['duty_pct']}%"
        xb = draw.textbbox((0, 0), xl, font=f_lbl)
        draw.text((cx - (xb[2] - xb[0]) / 2, ly1 + 16), xl, fill="#0f172a", font=f_lbl)

    draw.text((lx0 + 270, ly1 + 60), "Active Target Duty Cycle (%)", fill="#0f172a", font=f_lbl)
    # Legend (a)
    draw.rectangle([lx0 + 20, ly0 - 16, lx0 + 46, ly0 + 6], fill="#94a3b8")
    draw.text((lx0 + 56, ly0 - 20), "Gemmini-Only Always-On (84.0k cyc)", fill="#334155", font=f_tick)
    draw.rectangle([lx0 + 470, ly0 - 16, lx0 + 496, ly0 + 6], fill="#0891b2")
    draw.text((lx0 + 506, ly0 - 20), "AerBall Sentinel + Gemmini On-Demand", fill="#0e7490", font=f_lbl)

    # Panel (b): Compute Energy Reduction vs Active Duty Cycle
    draw.rounded_rectangle([1220, 145, 2340, 1005], radius=18, fill="#f8fafc", outline="#cbd5e1", width=3)
    draw.text((1252, 165), "(b) Compute Energy Reduction vs. Gemmini-Only Always-On", fill="#0f172a", font=f_panel)

    rx0, ry0, rx1, ry1 = 1320, 240, 2295, 760
    max_er = 70.0
    for tk in [0, 10, 20, 30, 40, 50, 60]:
        y = ry1 - (tk / max_er) * (ry1 - ry0)
        draw.line([(rx0, y), (rx1, y)], fill="#e2e8f0", width=2)
        s = f"{tk}x"
        bb = draw.textbbox((0, 0), s, font=f_tick)
        draw.text((rx0 - 14 - (bb[2] - bb[0]), y - 12), s, fill="#475569", font=f_tick)

    draw.line([(rx0, ry0), (rx0, ry1), (rx1, ry1)], fill="#334155", width=3)

    rstep = (rx1 - rx0) / len(results)
    rbw = 88
    for i, r in enumerate(results):
        cx = rx0 + rstep * (i + 0.5)
        y_er = ry1 - (min(r["e_reduction"], max_er) / max_er) * (ry1 - ry0)
        col = "#0284c7" if r["duty_pct"] <= 10 else "#14b8a6"
        draw.rounded_rectangle([cx - rbw / 2, y_er, cx + rbw / 2, ry1], radius=8, fill=col)

        es = f"{r['e_reduction']:.1f}x"
        eb = draw.textbbox((0, 0), es, font=f_lbl)
        draw.text((cx - (eb[2] - eb[0]) / 2, y_er - 34), es, fill="#0f172a", font=f_lbl)

        xl = f"{r['duty_pct']}%"
        xb = draw.textbbox((0, 0), xl, font=f_lbl)
        draw.text((cx - (xb[2] - xb[0]) / 2, ry1 + 14), xl, fill="#0f172a", font=f_lbl)

    # Bottom takeaway callout
    bx0, by0, bx1, by1 = 1255, 835, 2305, 980
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=14, fill="#0f172a")
    draw.text((bx0 + 24, by0 + 16), "Key Takeaway (Always-On AR / Drone Edge Scenario):", fill="#38bdf8", font=f_lbl)
    draw.text(
        (bx0 + 24, by0 + 54),
        "At 5% target duty cycle: 16.4x fewer cycles & 25.3x lower compute energy",
        fill="#34d399",
        font=f_lbl,
    )
    draw.text(
        (bx0 + 24, by0 + 92),
        "At 10% target duty cycle: 9.7x fewer cycles & 12.7x lower energy | 0 KB private weight SRAM",
        fill="#fde047",
        font=f_tick,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.resize((1600, 707), Image.Resampling.LANCZOS).save(out_path, dpi=(300, 300))


def main() -> None:
    results = evaluate_duty_cycles()
    print(f"{'Duty%':<7} | {'Gemmini-Only':<18} | {'Aer+Gemmini Het':<18} | {'Cyc Speedup':<12} | {'Energy Saving'}")
    print("-" * 80)
    for r in results:
        print(
            f"{r['duty_pct']:>4}%   | {r['gem_cyc']:>7} cyc / {r['gem_e_uj']:.2f}uJ | "
            f"{r['het_cyc']:>7} cyc / {r['het_e_uj']:.3f}uJ | "
            f"{r['cyc_speedup']:>8.2f}x    | {r['e_reduction']:>8.2f}x"
        )

    out_ws = Path(__file__).parent / "out_hetero" / "hetero_always_on_benchmark.png"
    out_art = Path(r"C:\Users\LynnHoo\.gemini\antigravity\brain\338bf466-2c6e-4663-90af-f40f05ee2237\hetero_always_on_benchmark.png")
    render_chart(results, out_ws)
    shutil.copy2(out_ws, out_art)
    (out_ws.parent / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved chart: {out_ws}")


if __name__ == "__main__":
    main()
