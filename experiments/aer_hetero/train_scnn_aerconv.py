#!/usr/bin/env python3
"""Train a 3-layer INT4 QAT Spiking-CNN (Conv1 -> Conv2 -> FC3) on MNIST
and export weights + 10 real test digits (0..9) for AerConvBall Verilator RTL.

Network topology (fits natively on AerConvBall 8x8 x 32ch vmTile):
  Input : 16x16 x 1ch (bilinear-resized MNIST, rate-coded over T=6 timesteps)
  Conv1 : 3x3, stride=2, pad=1, 1 -> 16ch  => 8x8 x 16ch (emits 16-bit AER)
  Conv2 : 3x3, stride=2, pad=1, 16 -> 32ch => 4x4 x 32ch (emits 16-bit AER)
  FC3   : 512 -> 10 classes                => 10 class spike counters
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms

from export_neuroball import SurrogateSpike


def fake_quant_int4(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    max_abs = w.detach().abs().max().clamp(min=1e-6)
    scale = 7.0 / max_abs
    q = torch.clamp(torch.round(w * scale), -8.0, 7.0) / scale
    return w + (q - w).detach(), scale


class SpikingCNN3L(nn.Module):
    """Hardware-aligned 3-layer Spiking CNN (bias-free, leak-toward-zero, INT4 QAT)."""

    def __init__(self, threshold: float = 1.0, leak: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.fc3 = nn.Linear(4 * 4 * 32, 10, bias=False)
        self.threshold = threshold
        self.leak = leak

    def forward(self, x_img: torch.Tensor, timesteps: int = 6) -> torch.Tensor:
        b = x_img.shape[0]
        dev = x_img.device
        w1, _ = fake_quant_int4(self.conv1.weight)
        w2, _ = fake_quant_int4(self.conv2.weight)
        w3, _ = fake_quant_int4(self.fc3.weight)

        acc = torch.zeros_like(x_img)
        v1 = torch.zeros(b, 16, 8, 8, device=dev)
        v2 = torch.zeros(b, 32, 4, 4, device=dev)
        v3 = torch.zeros(b, 10, device=dev)
        out_cnt = torch.zeros(b, 10, device=dev)

        for _ in range(timesteps):
            acc = acc + x_img
            s0 = (acc >= 1.0).float()
            acc = acc - s0

            v1 = v1 + F.conv2d(s0, w1, stride=2, padding=1)
            s1 = SurrogateSpike.apply(v1 - self.threshold)
            v1 = v1 * (1.0 - s1)

            v2 = v2 + F.conv2d(s1, w2, stride=2, padding=1)
            s2 = SurrogateSpike.apply(v2 - self.threshold)
            v2 = v2 * (1.0 - s2)

            # Flatten as [B, H=4, W=4, C=32] to match (oy*4 + ox)*32 + c
            s2_hwc = s2.permute(0, 2, 3, 1).reshape(b, -1)
            v3 = v3 + F.linear(s2_hwc, w3)
            s3 = SurrogateSpike.apply(v3 - self.threshold)
            v3 = v3 * (1.0 - s3)
            out_cnt = out_cnt + s3
        return out_cnt


def quantize_layer_int4(w_tensor: torch.Tensor, thresh_fp: float) -> Tuple[np.ndarray, int]:
    w = w_tensor.detach().cpu().numpy()
    scale = 7.0 / max(float(np.max(np.abs(w))), 1e-6)
    wq = np.clip(np.rint(w * scale), -8, 7).astype(np.int8)
    th_hw = max(1, min(4095, int(round(thresh_fp * scale))))
    return wq, th_hw


def pack_conv_weights(wq: np.ndarray) -> np.ndarray:
    """Pack [C_out, C_in, K, K] int4 weights into uint32 [C_in*K*K, 4] beats.

    Row index = c_in * (K*K) + ky * K + kx, 32 lanes per 128-bit beat.
    """
    c_out, c_in, kh, kw = wq.shape
    rows = np.zeros((c_in * kh * kw, 4), dtype=np.uint32)
    for ci in range(c_in):
        for ky in range(kh):
            for kx in range(kw):
                r = ci * (kh * kw) + ky * kw + kx
                for co in range(c_out):
                    nib = int(wq[co, ci, ky, kx]) & 0xF
                    rows[r, co // 8] |= np.uint32(nib << ((co % 8) * 4))
    return rows


def pack_fc_weights(wq: np.ndarray) -> np.ndarray:
    """Pack [C_out, N_in] int4 weights into uint32 [N_in, 4] beats."""
    c_out, n_in = wq.shape
    rows = np.zeros((n_in, 4), dtype=np.uint32)
    for pre in range(n_in):
        for co in range(c_out):
            nib = int(wq[co, pre]) & 0xF
            rows[pre, co // 8] |= np.uint32(nib << ((co % 8) * 4))
    return rows


def sim_3layer_hw(
    img16: np.ndarray,
    w1: np.ndarray,
    th1: int,
    w2: np.ndarray,
    th2: int,
    w3: np.ndarray,
    th3: int,
    timesteps: int = 6,
) -> Tuple[np.ndarray, List[List[int]], Tuple[int, int, int]]:
    """Bit-exact reference matching AerConvBall 3-layer chained execution."""
    acc = np.zeros((16, 16), dtype=np.float32)
    v1 = np.zeros((8, 8, 16), dtype=np.int32)
    v2 = np.zeros((4, 4, 32), dtype=np.int32)
    v3 = np.zeros(10, dtype=np.int32)
    counts = np.zeros(10, dtype=np.uint32)

    in_aer_per_t: List[List[int]] = []
    tot_s0, tot_s1, tot_s2 = 0, 0, 0

    for _ in range(timesteps):
        acc += img16
        fired = acc >= 1.0
        acc[fired] -= 1.0

        # Layer 0 -> 16-bit (x:4b, y:4b, c:7b) input AER
        evs0: List[int] = []
        ys, xs = np.nonzero(fired)
        for y, x in zip(ys, xs):
            evs0.append(((int(x) & 0xF) << 11) | ((int(y) & 0xF) << 7))
        in_aer_per_t.append(evs0)
        tot_s0 += len(evs0)

        # Conv1 scatter (3x3, s=2, p=1, 1->16ch)
        for ev in evs0:
            ex, ey, ec = (ev >> 11) & 0xF, (ev >> 7) & 0xF, ev & 0x7F
            for ky in range(3):
                for kx in range(3):
                    rx, ry = ex + 1 - kx, ey + 1 - ky
                    if (rx & 1) == 0 and (ry & 1) == 0:
                        ox, oy = rx >> 1, ry >> 1
                        if 0 <= ox < 8 and 0 <= oy < 8:
                            v1[oy, ox] = np.clip(v1[oy, ox] + w1[:, ec, ky, kx], -2048, 2047)
        evs1: List[int] = []
        for oy in range(8):
            for ox in range(8):
                for co in range(16):
                    if v1[oy, ox, co] >= th1:
                        v1[oy, ox, co] = 0
                        evs1.append((ox << 11) | (oy << 7) | co)
        tot_s1 += len(evs1)

        # Conv2 scatter (3x3, s=2, p=1, 16->32ch)
        for ev in evs1:
            ex, ey, ec = (ev >> 11) & 0xF, (ev >> 7) & 0xF, ev & 0x7F
            for ky in range(3):
                for kx in range(3):
                    rx, ry = ex + 1 - kx, ey + 1 - ky
                    if (rx & 1) == 0 and (ry & 1) == 0:
                        ox, oy = rx >> 1, ry >> 1
                        if 0 <= ox < 4 and 0 <= oy < 4:
                            v2[oy, ox] = np.clip(v2[oy, ox] + w2[:, ec, ky, kx], -2048, 2047)
        evs2: List[int] = []
        for oy in range(4):
            for ox in range(4):
                for co in range(32):
                    if v2[oy, ox, co] >= th2:
                        v2[oy, ox, co] = 0
                        evs2.append((oy * 4 + ox) * 32 + co)
        tot_s2 += len(evs2)

        # FC3 (512 -> 10)
        for pre in evs2:
            v3 = np.clip(v3 + w3[:, pre], -2048, 2047)
        for co in range(10):
            if v3[co] >= th3:
                v3[co] = 0
                counts[co] += 1

    return counts, in_aer_per_t, (tot_s0, tot_s1, tot_s2)


def main() -> None:
    torch.manual_seed(42)
    data_dir = Path(__file__).parent / "data"
    tfm = transforms.Compose([transforms.Resize((16, 16)), transforms.ToTensor()])
    train_ds = torchvision.datasets.MNIST(root=str(data_dir), train=True, download=False, transform=tfm)
    test_ds = torchvision.datasets.MNIST(root=str(data_dir), train=False, download=False, transform=tfm)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)

    model = SpikingCNN3L(threshold=1.0, leak=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(1, 5):
        model.train()
        for imgs, labels in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(imgs, timesteps=6), labels)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        ok, tot = 0, 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                ok += int((model(imgs, timesteps=6).argmax(1) == labels).sum().item())
                tot += labels.size(0)
        print(f"Epoch {ep}/4 | 3-Layer Spiking-CNN PyTorch QAT test acc: {100.0 * ok / tot:.2f}% ({ok}/{tot})")

    w1q, th1 = quantize_layer_int4(model.conv1.weight, model.threshold)
    w2q, th2 = quantize_layer_int4(model.conv2.weight, model.threshold)
    w3q, th3 = quantize_layer_int4(model.fc3.weight, model.threshold)

    eval_n = 200
    hw_ok = 0
    s0_sum = s1_sum = s2_sum = 0
    chosen = {}
    for idx in range(eval_n):
        img, label = test_ds[idx]
        img_np = img.numpy()[0]
        cnts, aer_t, (s0, s1, s2) = sim_3layer_hw(img_np, w1q, th1, w2q, th2, w3q, th3, timesteps=6)
        s0_sum += s0
        s1_sum += s1
        s2_sum += s2
        if int(np.argmax(cnts)) == int(label):
            hw_ok += 1
            if int(label) not in chosen:
                chosen[int(label)] = (int(label), aer_t, cnts)

    print(f"INT4 Hardware Golden Sim acc (first {eval_n} MNIST): {100.0 * hw_ok / eval_n:.2f}% ({hw_ok}/{eval_n})")
    print(
        f"Avg spikes/img over T=6: In={s0_sum/eval_n:.1f} (sp={100*(1 - s0_sum/(eval_n*6*256)):.1f}%), "
        f"Conv1_out={s1_sum/eval_n:.1f} (sp={100*(1 - s1_sum/(eval_n*6*1024)):.1f}%), "
        f"Conv2_out={s2_sum/eval_n:.1f} (sp={100*(1 - s2_sum/(eval_n*6*512)):.1f}%)"
    )

    # Export C++ header for VAerConvBall 3-layer end-to-end RTL verification
    w1_beats = pack_conv_weights(w1q)
    w2_beats = pack_conv_weights(w2q)
    w3_beats = pack_fc_weights(w3q)

    def fmt_beats(arr: np.ndarray, name: str) -> str:
        lines = [f"static const uint32_t {name}[{len(arr)}][4] = {{"]
        for r in arr:
            lines.append(f"  {{0x{r[0]:08x}u, 0x{r[1]:08x}u, 0x{r[2]:08x}u, 0x{r[3]:08x}u}},")
        lines.append("};")
        return "\n".join(lines)

    sample_lines = []
    all_ev_flat: List[int] = []
    for d in range(10):
        lbl, aer_t, cnts = chosen[d]
        t_offs = []
        t_lens = []
        for evs in aer_t:
            t_offs.append(len(all_ev_flat))
            t_lens.append(len(evs))
            all_ev_flat.extend(evs)
        cnt_s = ", ".join(str(int(c)) for c in cnts)
        off_s = ", ".join(str(x) for x in t_offs)
        len_s = ", ".join(str(x) for x in t_lens)
        sample_lines.append(f"  {{{lbl}, {{{off_s}}}, {{{len_s}}}, {{{cnt_s}}}}},")

    ev_chunks = []
    for i in range(0, len(all_ev_flat), 16):
        ev_chunks.append("  " + ", ".join(f"0x{v:04x}u" for v in all_ev_flat[i : i + 16]) + ",")

    out_path = Path(__file__).parent / "out_scnn" / "scnn_mnist_data.h"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"""// Auto-generated by train_scnn_aerconv.py (3-Layer Spiking-CNN on MNIST)
#pragma once
#include <stdint.h>

static const uint32_t SCNN_TH1 = {th1}u;
static const uint32_t SCNN_TH2 = {th2}u;
static const uint32_t SCNN_TH3 = {th3}u;
static const uint32_t SCNN_T   = 6u;

{fmt_beats(w1_beats, "scnn_w1_beats")}
{fmt_beats(w2_beats, "scnn_w2_beats")}
{fmt_beats(w3_beats, "scnn_w3_beats")}

static const uint16_t scnn_all_in_aer[{len(all_ev_flat)}] = {{
{chr(10).join(ev_chunks)}
}};

struct ScnnSample {{
  uint32_t label;
  uint32_t t_off[6];
  uint32_t t_len[6];
  uint32_t exp_counts[10];
}};

static const ScnnSample scnn_samples[10] = {{
{chr(10).join(sample_lines)}
}};
"""
    out_path.write_text(header, encoding="utf-8")
    print(f"Exported 3-layer Spiking-CNN header to {out_path}")


if __name__ == "__main__":
    main()
