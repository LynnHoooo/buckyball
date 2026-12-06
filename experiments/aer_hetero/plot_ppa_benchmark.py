#!/usr/bin/env python3
"""Render publication-grade Yosys PPA comparison figure (AerBall vs Gemmini 16x16)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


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


def main() -> None:
    # Real Yosys 0.67 synthesis results:
    # GE approximation from abc -g NAND: 1.0*NAND + 0.5*NOT + 5.0*DFF
    aer_ge = (17256 + 0.5 * 7072 + 5.0 * (104 + 150 + 93 + 1653 + 1 + 33 + 42)) / 1000.0  # 31.17 kGE
    gem_ge = (211456 + 0.5 * 104448 + 5.0 * (2048 + 7168)) / 1000.0  # 309.76 kGE

    ppa = {
        "AerBall_PR147": {
            "xilinx_lut": 4385,
            "xilinx_ff": 2079,
            "xilinx_dsp48": 0,
            "xilinx_bram": 0,
            "xilinx_ldce": 0,
            "xilinx_bufg": 1,
            "asic_nand": 17256,
            "asic_not": 7072,
            "asic_dff": 2076,
            "asic_kge": round(aer_ge, 1),
            "private_weight_sram_kb": 0.0,
        },
        "Gemmini16x16_BareMesh": {
            "xilinx_lut": 0,
            "xilinx_ff": 2048,
            "xilinx_dsp48": 256,
            "xilinx_bram": 0,
            "xilinx_ldce": 0,
            "xilinx_bufg": 1,
            "asic_nand": 211456,
            "asic_not": 104448,
            "asic_dff": 9216,
            "asic_kge": round(gem_ge, 1),
            "private_weight_sram_kb": 0.0,
        },
        "area_ratio_aer_vs_gemmini_pct": round(100.0 * aer_ge / gem_ge, 1),
    }

    W, H = 2400, 1040
    img = Image.new("RGB", (W, H), "#ffffff")
    draw = ImageDraw.Draw(img)

    f_title = load_font(40, bold=True)
    f_sub = load_font(23, bold=False)
    f_panel = load_font(28, bold=True)
    f_lbl = load_font(22, bold=True)
    f_tick = load_font(21, bold=False)
    f_big = load_font(34, bold=True)

    draw.text(
        (65, 34),
        "Yosys Real Synthesis PPA: Shared-Bank AerBall vs. Gemmini 16x16 Core",
        fill="#0f172a",
        font=f_title,
    )
    draw.text(
        (65, 88),
        "Synthesized with Yosys 0.67 (synth_xilinx + abc -g NAND) | Zero Latches (LDCE = 0, BUFG = 1) | 0 KB Private Weight SRAM",
        fill="#475569",
        font=f_sub,
    )

    # Panel (a): ASIC Gate Equivalent (kGE)
    draw.rounded_rectangle([60, 145, 1185, 985], radius=18, fill="#f8fafc", outline="#cbd5e1", width=3)
    draw.text((92, 165), "(a) ASIC Logic Area (NAND2 kGE, Lower is Better)", fill="#0f172a", font=f_panel)

    lx0, ly0, lx1, ly1 = 175, 250, 1135, 760
    max_ge = 360.0
    for tk in [0, 50, 100, 150, 200, 250, 300, 350]:
        y = ly1 - (tk / max_ge) * (ly1 - ly0)
        draw.line([(lx0, y), (lx1, y)], fill="#e2e8f0", width=2)
        s = f"{tk}"
        bb = draw.textbbox((0, 0), s, font=f_tick)
        draw.text((lx0 - 14 - (bb[2] - bb[0]), y - 12), s, fill="#475569", font=f_tick)

    draw.line([(lx0, ly0), (lx0, ly1), (lx1, ly1)], fill="#334155", width=3)

    bars = [
        ("AerBall (Shared-Bank)", aer_ge, "#0891b2", "31.2 kGE (10.1%)"),
        ("Gemmini 16x16 Bare Mesh", gem_ge, "#64748b", "309.8 kGE (100%)"),
    ]
    for i, (name, val, col, tag) in enumerate(bars):
        cx = lx0 + (lx1 - lx0) * (0.30 + i * 0.42)
        bw = 180
        by = ly1 - (val / max_ge) * (ly1 - ly0)
        draw.rounded_rectangle([cx - bw / 2, by, cx + bw / 2, ly1], radius=10, fill=col)
        tb = draw.textbbox((0, 0), tag, font=f_lbl)
        draw.text((cx - (tb[2] - tb[0]) / 2, by - 36), tag, fill=col if i == 0 else "#334155", font=f_lbl)
        nb = draw.textbbox((0, 0), name, font=f_lbl)
        draw.text((cx - (nb[2] - nb[0]) / 2, ly1 + 18), name, fill="#0f172a", font=f_lbl)

    # Callout box in Panel (a)
    draw.rounded_rectangle([95, 835, 1150, 955], radius=14, fill="#0f172a")
    draw.text((120, 852), "Low Area Tax in Buckyball Heterogeneous SoC:", fill="#38bdf8", font=f_lbl)
    draw.text(
        (120, 892),
        "AerBall adds only ~10.1% of Gemmini's bare 16x16 PE mesh (and < 7% of full Gemmini Ball)",
        fill="#34d399",
        font=f_lbl,
    )

    # Panel (b): Xilinx FPGA Resource Table & Highlights
    draw.rounded_rectangle([1220, 145, 2340, 985], radius=18, fill="#f8fafc", outline="#cbd5e1", width=3)
    draw.text((1252, 165), "(b) Xilinx FPGA Resources (Yosys synth_xilinx)", fill="#0f172a", font=f_panel)

    # 3 KPI Cards inside Panel (b)
    cards = [
        ("DSP48E1 Used", "0 vs. 256", "Zero multipliers", "#0891b2"),
        ("Private BRAM", "0 KB", "100% Shared-Bank", "#10b981"),
        ("Latch Hygiene", "LDCE = 0", "BUFG = 1 (Pure Sync)", "#2563eb"),
    ]
    for i, (lbl, val, sub, col) in enumerate(cards):
        x0 = 1255 + i * 355
        draw.rounded_rectangle([x0, 225, x0 + 335, 380], radius=14, fill="#ffffff", outline="#cbd5e1", width=2)
        draw.text((x0 + 20, 242), lbl, fill="#64748b", font=f_tick)
        draw.text((x0 + 20, 276), val, fill=col, font=f_big)
        draw.text((x0 + 20, 330), sub, fill="#334155", font=f_tick)

    # Clean resource comparison table
    tx0, ty0 = 1255, 420
    col_x = [tx0, tx0 + 340, tx0 + 680]
    headers = ["Resource Metric", "AerBall (PR #147)", "Gemmini 16x16 Mesh"]
    draw.rounded_rectangle([tx0, ty0, 2305, ty0 + 52], radius=8, fill="#0f172a")
    for hx, htxt in zip(col_x, headers):
        draw.text((hx + 18, ty0 + 13), htxt, fill="#f8fafc", font=f_lbl)

    rows = [
        ("Xilinx LUTs (LUT1-LUT6)", "4,385", "0 (DSP-mapped)"),
        ("Flip-Flops (FDRE + FDSE)", "2,079", "2,048"),
        ("DSP48E1 Multipliers", "0  (0%)", "256  (116% of Z7020!)"),
        ("Private Weight SRAM", "0 KB", "0 KB (Shared Bank)"),
        ("Latches (LDCE) / Clocks", "0 / 1 BUFG", "0 / 1 BUFG"),
        ("ASIC Logic Area (NAND2)", "31.2 kGE  (10.1%)", "309.8 kGE  (100%)"),
    ]
    for idx, (m, a, g) in enumerate(rows):
        ry = ty0 + 62 + idx * 62
        bg = "#ffffff" if idx % 2 == 0 else "#f1f5f9"
        draw.rectangle([tx0, ry, 2305, ry + 58], fill=bg, outline="#e2e8f0", width=1)
        draw.text((col_x[0] + 18, ry + 16), m, fill="#0f172a", font=f_tick)
        draw.text((col_x[1] + 18, ry + 16), a, fill="#0e7490", font=f_lbl)
        draw.text((col_x[2] + 18, ry + 16), g, fill="#475569", font=f_tick)

    draw.text(
        (1255, 868),
        "Note: Yosys also flagged that AerConvBall's 3 KB vmTile should use SyncReadMem (1x RAMB36)",
        fill="#475569",
        font=f_tick,
    )
    draw.text(
        (1255, 902),
        "instead of combinational Mem, keeping total AerConvBall logic near ~38 kGE + 1 BRAM.",
        fill="#475569",
        font=f_tick,
    )

    out_ws = Path(__file__).parent / "out_hetero" / "aerball_ppa_benchmark.png"
    out_art = Path(r"C:\Users\LynnHoo\.gemini\antigravity\brain\338bf466-2c6e-4663-90af-f40f05ee2237\aerball_ppa_benchmark.png")
    img.resize((1600, 693), Image.Resampling.LANCZOS).save(out_ws, dpi=(300, 300))
    shutil.copy2(out_ws, out_art)
    (out_ws.parent / "ppa_summary.json").write_text(json.dumps(ppa, indent=2) + "\n", encoding="utf-8")
    print(f"Saved PPA chart: {out_ws}")


if __name__ == "__main__":
    main()
