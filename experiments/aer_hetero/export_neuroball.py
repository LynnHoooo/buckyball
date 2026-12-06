#!/usr/bin/env python3
"""PyTorch-to-NeuroBall INT4 quantization, 128-bit wMem packer, and 16-bit AER exporter.

Matches NeuroBall.scala (v2.1 parameterized laneWidth=32/64, maxTiles=1/2/4) and
emu/src/model.rs bit-for-bit:
  - Signed 4-bit weights in [-8, 7], packed 2 lanes/byte (low nibble = even lane)
  - 12-bit signed membrane potential with saturation [-2048, 2047]
  - Leak-toward-zero dynamics: v >= 0 ? max(v - leak, 0) : min(v + leak, 0)
  - 16-bit AER stream: bit[15]=1 -> 0x8000 leak/timestep marker, bit[11:0] -> pre_id
  - 128-bit (16-byte) Bank beat alignment for configs, weights, and AER streams
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


LEAK_MARKER_U16 = 0x8000
MAX_VM = 2047
MIN_VM = -2048
MAX_THRESH = 4095
MAX_LEAK = 127
MAX_WMEM_ROWS = 4096
EVENT_Q_DEPTH = 512


@dataclass
class NeuroBallConfig:
    """Hardware parameters matching neuro_params.proto / default.toml."""

    lane_width: int = 32
    max_tiles: int = 1

    def __post_init__(self) -> None:
        if self.lane_width not in (32, 64):
            raise ValueError(f"lane_width must be 32 or 64, got {self.lane_width}")
        if self.max_tiles < 1 or (self.max_tiles & (self.max_tiles - 1)) != 0:
            raise ValueError(f"max_tiles must be a power of 2, got {self.max_tiles}")

    @property
    def max_neurons(self) -> int:
        return self.lane_width * self.max_tiles

    @property
    def beats_per_weight_row(self) -> int:
        # 128-bit bank beat holds 32 int4 weights (16 bytes).
        return (self.lane_width * 4) // 128

    @property
    def bytes_per_weight_row(self) -> int:
        return self.beats_per_weight_row * 16


@dataclass
class QuantizedLayer:
    """Hardware-quantized representation of a single-pass NeuroBall SNN."""

    num_neurons: int
    num_hidden: int
    num_inputs: int
    thresholds: np.ndarray  # uint16 [num_neurons], range [1, 4095]
    leaks: np.ndarray  # uint8 [num_neurons], range [0, 127]
    # Full weight matrix [num_pre, num_neurons], int8 in [-8, 7]
    # Pre-synaptic index layout:
    #   [0 .. num_hidden - 1]         -> hidden neuron recurrent/feedforward fanout
    #   [num_neurons .. num_neurons + num_inputs - 1] -> external input fanout
    weights_int4: np.ndarray
    scale: float
    pre_input_offset: int


def _clamp(val: int, lo: int, hi: int) -> int:
    return lo if val < lo else (hi if val > hi else val)


def quantize_fc_snn(
    fc_in: nn.Linear,
    fc_out: Optional[nn.Linear] = None,
    threshold_fp: float = 1.0,
    leak_fp: float = 0.0,
    hw: NeuroBallConfig = NeuroBallConfig(),
    v2_direct_input_ids: bool = True,
) -> QuantizedLayer:
    """Quantize a 1-layer or 2-layer PyTorch FC SNN into NeuroBall INT4 format.

    Args:
        fc_in: Input linear layer of shape [H, N_in] (or [N_out, N_in] if fc_out is None).
        fc_out: Optional second linear layer of shape [N_out, H] for single-pass 2-layer replay.
        threshold_fp: Floating-point LIF firing threshold before quantization scaling.
        leak_fp: Floating-point subtractive leak per timestep (0.0 for IF neurons).
        hw: Target NeuroBall hardware configuration.
        v2_direct_input_ids: If True, external input `i` uses pre_id = num_neurons + i
            (compatible with both v1 and v2). If fc_out is None and True, input rows
            start at 0 to minimize wMem usage.
    """
    w1 = fc_in.weight.detach().cpu().numpy()  # [H_or_Out, N_in]
    if fc_out is not None:
        w2 = fc_out.weight.detach().cpu().numpy()  # [N_out, H]
        num_hidden, num_inputs = w1.shape
        num_outputs, h_check = w2.shape
        if h_check != num_hidden:
            raise ValueError(f"fc_out in_features ({h_check}) != fc_in out_features ({num_hidden})")
        num_neurons = num_hidden + num_outputs
        max_abs = float(max(np.max(np.abs(w1)), np.max(np.abs(w2)), 1e-8))
    else:
        num_hidden = 0
        num_outputs, num_inputs = w1.shape
        num_neurons = num_outputs
        w2 = None
        max_abs = float(max(np.max(np.abs(w1)), 1e-8))

    if num_neurons > hw.max_neurons:
        raise ValueError(
            f"Model requires {num_neurons} neurons, but NeuroBall max_neurons={hw.max_neurons} "
            f"(lane_width={hw.lane_width}, max_tiles={hw.max_tiles})."
        )

    # Symmetric INT4 quantization into [-7, 7] (preserving headroom inside [-8, 7]).
    scale = 7.0 / max_abs
    w1_q = np.clip(np.rint(w1 * scale), -8, 7).astype(np.int8)
    w2_q = np.clip(np.rint(w2 * scale), -8, 7).astype(np.int8) if w2 is not None else None

    thresh_hw = _clamp(int(round(threshold_fp * scale)), 1, MAX_THRESH)
    leak_hw = _clamp(int(round(leak_fp * scale)), 0, MAX_LEAK)

    # Compact pre-synaptic row layout:
    # - 1-layer v2 mode: pre_id 0..N_in-1 directly indexes wMem.
    # - 2-layer mode: pre_id 0..H-1 are hidden replay rows; H..H+N_in-1 are input rows.
    if fc_out is None and v2_direct_input_ids:
        pre_input_offset = 0
        total_pre = num_inputs
    else:
        pre_input_offset = num_hidden if v2_direct_input_ids else num_neurons
        total_pre = pre_input_offset + num_inputs

    num_tiles = (num_neurons + hw.lane_width - 1) // hw.lane_width
    if total_pre * num_tiles > MAX_WMEM_ROWS:
        raise ValueError(
            f"Weight rows ({total_pre} * {num_tiles} = {total_pre * num_tiles}) "
            f"exceed wMem depth ({MAX_WMEM_ROWS})."
        )

    weights_full = np.zeros((total_pre, num_neurons), dtype=np.int8)
    # External input -> first layer neurons
    if fc_out is None:
        # w1_q is [N_out, N_in] -> transpose to [N_in, N_out]
        weights_full[pre_input_offset : pre_input_offset + num_inputs, :num_outputs] = w1_q.T
    else:
        # External input -> hidden neurons [0 .. num_hidden - 1]
        weights_full[pre_input_offset : pre_input_offset + num_inputs, :num_hidden] = w1_q.T
        # Hidden neurons [0 .. num_hidden - 1] -> output neurons [num_hidden .. num_neurons - 1]
        weights_full[:num_hidden, num_hidden:num_neurons] = w2_q.T

    thresholds = np.full(num_neurons, thresh_hw, dtype=np.uint16)
    leaks = np.full(num_neurons, leak_hw, dtype=np.uint8)

    return QuantizedLayer(
        num_neurons=num_neurons,
        num_hidden=num_hidden,
        num_inputs=num_inputs,
        thresholds=thresholds,
        leaks=leaks,
        weights_int4=weights_full,
        scale=scale,
        pre_input_offset=pre_input_offset,
    )


def pack_config_beats(layer: QuantizedLayer) -> bytes:
    """Pack neuron threshold/leak configs into 128-bit (16-byte) Bank beats.

    Format per 32-bit word (matches NeuroBall.scala & emu/src/model.rs):
      bits[30:24] = leak (7-bit)
      bits[23:12] = threshold (12-bit)
      bits[11:0]  = reserved (0)
    """
    n = layer.num_neurons
    padded_words = ((n + 3) // 4) * 4
    words = np.zeros(padded_words, dtype=np.uint32)
    for i in range(n):
        words[i] = ((int(layer.leaks[i]) & 0x7F) << 24) | ((int(layer.thresholds[i]) & 0xFFF) << 12)
    return words.astype("<u4").tobytes()


def pack_weight_beats(layer: QuantizedLayer, hw: NeuroBallConfig) -> bytes:
    """Pack signed INT4 weights into 128-bit Bank beats for NeuroBall wMem.

    Row address: row_idx = pre_id * num_tiles + tile_idx.
    Within each row, lane `j` occupies nibble `j` (low nibble of byte j//2 if j even,
    high nibble if j odd) in two's complement 4-bit form.
    """
    num_pre, num_neurons = layer.weights_int4.shape
    num_tiles = (num_neurons + hw.lane_width - 1) // hw.lane_width
    row_bytes = hw.bytes_per_weight_row
    out = bytearray(num_pre * num_tiles * row_bytes)

    for pre in range(num_pre):
        for tile in range(num_tiles):
            row_idx = pre * num_tiles + tile
            base = row_idx * row_bytes
            for lane in range(hw.lane_width):
                neuron = tile * hw.lane_width + lane
                w = int(layer.weights_int4[pre, neuron]) if neuron < num_neurons else 0
                nib = w & 0xF
                byte_off = base + (lane // 2)
                if lane % 2 == 0:
                    out[byte_off] |= nib
                else:
                    out[byte_off] |= nib << 4
    return bytes(out)


def encode_rate_aer(
    x: np.ndarray,
    timesteps: int = 16,
    pre_input_offset: int = 0,
    deterministic: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Encode a normalized 1D/ND input array in [0, 1] into a 16-bit AER stream.

    Appends 0x8000 at the end of every timestep to trigger hardware LIF leak.
    """
    flat = np.asarray(x, dtype=np.float32).reshape(-1)
    flat = np.clip(flat, 0.0, 1.0)
    events: List[int] = []

    if deterministic:
        acc = np.zeros_like(flat)
        for _ in range(timesteps):
            acc += flat
            fired = np.flatnonzero(acc >= 1.0)
            acc[fired] -= 1.0
            for idx in fired:
                events.append((pre_input_offset + int(idx)) & 0x0FFF)
            events.append(LEAK_MARKER_U16)
    else:
        gen = rng if rng is not None else np.random.default_rng(0)
        for _ in range(timesteps):
            fired = np.flatnonzero(gen.random(flat.shape) < flat)
            for idx in fired:
                events.append((pre_input_offset + int(idx)) & 0x0FFF)
            events.append(LEAK_MARKER_U16)

    return np.asarray(events, dtype=np.uint16)


def encode_dvs_aer(
    timestamps: Sequence[float],
    xs: Sequence[int],
    ys: Sequence[int],
    polarities: Sequence[int],
    width: int,
    height: int,
    timesteps: int = 16,
    use_polarity: bool = False,
    pre_input_offset: int = 0,
) -> np.ndarray:
    """Encode raw DVS events (t, x, y, p) into a NeuroBall 16-bit AER stream."""
    ts = np.asarray(timestamps, dtype=np.float64)
    if ts.size == 0:
        return np.full(timesteps, LEAK_MARKER_U16, dtype=np.uint16)

    t_min, t_max = float(ts.min()), float(ts.max())
    span = max(t_max - t_min, 1e-9)
    bins = np.clip(((ts - t_min) / span * timesteps).astype(np.int64), 0, timesteps - 1)

    events: List[int] = []
    for t_bin in range(timesteps):
        idxs = np.flatnonzero(bins == t_bin)
        for k in idxs:
            x_i, y_i, p_i = int(xs[k]), int(ys[k]), int(polarities[k]) & 1
            if use_polarity:
                feat = (p_i * height + y_i) * width + x_i
            else:
                feat = y_i * width + x_i
            events.append((pre_input_offset + feat) & 0x0FFF)
        events.append(LEAK_MARKER_U16)
    return np.asarray(events, dtype=np.uint16)


def pack_aer_beats(aer_events: np.ndarray) -> bytes:
    """Pack uint16 AER events into 128-bit Bank beats (8 events per beat)."""
    ev = np.asarray(aer_events, dtype="<u2").reshape(-1)
    pad = (-len(ev)) % 8
    if pad:
        ev = np.concatenate([ev, np.zeros(pad, dtype="<u2")])
    return ev.tobytes()


class NeuroBallRefSim:
    """Bit-exact Python golden model of NeuroBall v2.1 RTL & emu/src/model.rs."""

    def __init__(self, layer: QuantizedLayer, hw: NeuroBallConfig) -> None:
        self.layer = layer
        self.hw = hw
        self.vm = np.zeros(layer.num_neurons, dtype=np.int32)
        self.counts = np.zeros(16, dtype=np.uint32)
        self.hidden_spikes = 0
        self.output_spikes = 0

    def reset(self) -> None:
        self.vm.fill(0)
        self.counts.fill(0)
        self.hidden_spikes = 0
        self.output_spikes = 0

    def _update(
        self,
        pre_id: Optional[int],
        emit: bool,
        queue: deque[int],
        out_aer: List[int],
    ) -> None:
        n = self.layer.num_neurons
        fires: List[int] = []
        for neuron in range(n):
            if pre_id is not None:
                v = _clamp(int(self.vm[neuron]) + int(self.layer.weights_int4[pre_id, neuron]), MIN_VM, MAX_VM)
            else:
                v0 = int(self.vm[neuron])
                lk = int(self.layer.leaks[neuron])
                v = max(v0 - lk, 0) if v0 >= 0 else min(v0 + lk, 0)
            if v >= 0 and v >= int(self.layer.thresholds[neuron]):
                self.vm[neuron] = 0
                fires.append(neuron)
            else:
                self.vm[neuron] = v

        for neuron in fires:
            if emit:
                out_aer.append(neuron & 0x0FFF)
                self.output_spikes += 1
            elif neuron < self.layer.num_hidden:
                if len(queue) >= EVENT_Q_DEPTH:
                    raise RuntimeError("NeuroBall replay queue overflow (> 512)")
                queue.append(neuron)
                self.hidden_spikes += 1
            else:
                cls = (neuron - self.layer.num_hidden) & 0xF
                self.counts[cls] += 1
                self.output_spikes += 1

    def run_aer(self, aer_events: np.ndarray, emit: bool = False) -> Tuple[np.ndarray, List[int]]:
        """Execute a 16-bit AER stream and return (class_counts[0:10], emitted_aer)."""
        queue: deque[int] = deque()
        out_aer: List[int] = []
        for raw in aer_events:
            ev = int(raw) & 0xFFFF
            if ev & LEAK_MARKER_U16:
                if emit:
                    out_aer.append(LEAK_MARKER_U16)
                self._update(None, emit, queue, out_aer)
            else:
                self._update(ev & 0x0FFF, emit, queue, out_aer)
            steps = 0
            while queue:
                steps += 1
                if steps > 1_000_000:
                    raise RuntimeError("Non-terminating recurrent spike loop")
                self._update(queue.popleft(), emit, queue, out_aer)
        return self.counts[:10].copy(), out_aer


def encode_rs2_load_v2(
    num_neurons: int,
    num_hidden: int,
    count: int,
    mode_weight: bool,
    start_row: int = 0,
    tile_offset: int = 0,
    bank_base_beat: int = 0,
) -> int:
    """Build v2 rs2 command word for NEURO_LOAD (funct=17)."""
    rs2 = 1 << 63
    rs2 |= num_neurons & 0x1FF
    rs2 |= (num_hidden & 0x1FF) << 9
    rs2 |= (count & 0xFF) << 18
    rs2 |= (tile_offset & 0x3) << 26
    if mode_weight:
        rs2 |= 1 << 32
    rs2 |= (start_row & 0xFFF) << 36
    rs2 |= (bank_base_beat & 0x7FFF) << 48
    return rs2


def encode_rs2_run_v2(
    num_events: int,
    in_base_beat: int,
    out_base_beat: int,
    emit_aer: bool = False,
) -> int:
    """Build v2 rs2 command word for NEURO_RUN (funct=55)."""
    rs2 = 1 << 63
    rs2 |= num_events & 0xFFFF
    rs2 |= (in_base_beat & 0xFFFF) << 16
    rs2 |= (out_base_beat & 0xFFFF) << 32
    if emit_aer:
        rs2 |= 1 << 48
    return rs2


def _format_u32_array(data: bytes, name: str, cols: int = 8) -> str:
    words = np.frombuffer(data, dtype="<u4")
    lines = [f"static const uint32_t {name}[{len(words)}] __attribute__((aligned(64))) = {{"]
    for i in range(0, len(words), cols):
        chunk = ", ".join(f"0x{int(w):08x}u" for w in words[i : i + cols])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def export_c_header(
    out_path: Path,
    layer: QuantizedLayer,
    hw: NeuroBallConfig,
    aer_events: np.ndarray,
    expected_counts: np.ndarray,
    expected_label: int,
) -> None:
    """Export a self-contained C header ready for Buckyball ctests."""
    cfg_bytes = pack_config_beats(layer)
    w_bytes = pack_weight_beats(layer, hw)
    aer_bytes = pack_aer_beats(aer_events)

    cfg_beats = len(cfg_bytes) // 16
    w_beats = len(w_bytes) // 16
    aer_beats = len(aer_bytes) // 16
    num_tiles = (layer.num_neurons + hw.lane_width - 1) // hw.lane_width
    total_w_rows = layer.weights_int4.shape[0] * num_tiles

    # Bank 0 contiguous layout: [cfg_beats | w_beats | aer_beats]
    cfg_base = 0
    w_base = cfg_beats
    aer_base = w_base + w_beats
    out_base = 0

    rs2_cfg = encode_rs2_load_v2(
        num_neurons=layer.num_neurons,
        num_hidden=layer.num_hidden,
        count=layer.num_neurons,
        mode_weight=False,
        bank_base_beat=cfg_base,
    )
    # Chunk weight loads into <= 255 rows per instruction (rs2[25:18] is 8-bit count).
    w_load_cmds: List[str] = []
    row_cursor = 0
    beat_cursor = w_base
    while row_cursor < total_w_rows:
        chunk_rows = min(255, total_w_rows - row_cursor)
        cmd = encode_rs2_load_v2(
            num_neurons=layer.num_neurons,
            num_hidden=layer.num_hidden,
            count=chunk_rows,
            mode_weight=True,
            start_row=row_cursor,
            bank_base_beat=beat_cursor,
        )
        w_load_cmds.append(f"0x{cmd:016x}ull")
        row_cursor += chunk_rows
        beat_cursor += chunk_rows * hw.beats_per_weight_row

    rs2_run = encode_rs2_run_v2(
        num_events=len(aer_events),
        in_base_beat=aer_base,
        out_base_beat=out_base,
        emit_aer=False,
    )

    header = f"""// Auto-generated by export_neuroball.py
// Target: NeuroBall v2.1 (laneWidth={hw.lane_width}, maxTiles={hw.max_tiles})
#ifndef NEURO_MODEL_DATA_H
#define NEURO_MODEL_DATA_H

#include <stdint.h>

#define NEURO_NUM_NEURONS      {layer.num_neurons}u
#define NEURO_NUM_HIDDEN       {layer.num_hidden}u
#define NEURO_NUM_INPUTS       {layer.num_inputs}u
#define NEURO_CFG_BEATS        {cfg_beats}u
#define NEURO_WEIGHT_BEATS     {w_beats}u
#define NEURO_AER_BEATS        {aer_beats}u
#define NEURO_TOTAL_IN_BEATS   {cfg_beats + w_beats + aer_beats}u
#define NEURO_NUM_AER_EVENTS   {len(aer_events)}u
#define NEURO_EXPECTED_LABEL   {expected_label}u

#define NEURO_RS2_LOAD_CFG     0x{rs2_cfg:016x}ull
#define NEURO_RS2_RUN_V2       0x{rs2_run:016x}ull
#define NEURO_NUM_WLOAD_CMDS   {len(w_load_cmds)}u

static const uint64_t neuro_wload_rs2[{len(w_load_cmds)}] = {{
    {", ".join(w_load_cmds)}
}};

static const uint32_t neuro_expected_counts[10] = {{
    {", ".join(f"{int(c)}u" for c in expected_counts[:10])}
}};

{_format_u32_array(cfg_bytes, "neuro_cfg_beats")}

{_format_u32_array(w_bytes, "neuro_weight_beats")}

{_format_u32_array(aer_bytes, "neuro_aer_beats")}

#endif // NEURO_MODEL_DATA_H
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header, encoding="utf-8")


# ---------------------------------------------------------------------------
# Built-in PyTorch SNN demo (trains a 2-layer LIF SNN, quantizes & verifies)
# ---------------------------------------------------------------------------
class SurrogateSpike(torch.autograd.Function):
    """Fast-sigmoid surrogate gradient for PyTorch SNN training."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return (x >= 0.0).float()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        sg = 1.0 / (1.0 + 4.0 * x.abs()).pow(2)
        return grad_out * sg


class SimpleTwoLayerSNN(nn.Module):
    """Hardware-aligned 2-layer subtractive-leak LIF SNN (bias-free)."""

    def __init__(
        self,
        n_in: int,
        n_hidden: int,
        n_out: int,
        threshold: float = 1.0,
        leak: float = 0.05,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_in, n_hidden, bias=False)
        self.fc2 = nn.Linear(n_hidden, n_out, bias=False)
        self.threshold = threshold
        self.leak = leak

    @staticmethod
    def _leak_to_zero(v: torch.Tensor, leak: float) -> torch.Tensor:
        pos = torch.clamp(v - leak, min=0.0)
        neg = torch.clamp(v + leak, max=0.0)
        return torch.where(v >= 0.0, pos, neg)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: [T, B, N_in] binary spikes
        t_steps, batch, _ = x_seq.shape
        v1 = torch.zeros(batch, self.fc1.out_features, device=x_seq.device)
        v2 = torch.zeros(batch, self.fc2.out_features, device=x_seq.device)
        out_counts = torch.zeros(batch, self.fc2.out_features, device=x_seq.device)

        for t in range(t_steps):
            v1 = v1 + self.fc1(x_seq[t])
            s1 = SurrogateSpike.apply(v1 - self.threshold)
            v1 = v1 * (1.0 - s1)

            v2 = v2 + self.fc2(s1)
            s2 = SurrogateSpike.apply(v2 - self.threshold)
            v2 = v2 * (1.0 - s2)
            out_counts = out_counts + s2

            v1 = self._leak_to_zero(v1, self.leak)
            v2 = self._leak_to_zero(v2, self.leak)
        return out_counts


def _make_synthetic_digits(n_samples: int = 400, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 4-class 8x8 synthetic pattern dataset (64 inputs, no external download)."""
    rng = np.random.default_rng(seed)
    prototypes = np.zeros((4, 8, 8), dtype=np.float32)
    prototypes[0, 1:7, 3:5] = 0.9  # vertical bar
    prototypes[1, 3:5, 1:7] = 0.9  # horizontal bar
    for i in range(8):
        prototypes[2, i, i] = 0.9  # main diagonal
        prototypes[3, i, 7 - i] = 0.9  # anti-diagonal

    xs = np.zeros((n_samples, 64), dtype=np.float32)
    ys = np.zeros(n_samples, dtype=np.int64)
    for idx in range(n_samples):
        cls = idx % 4
        noisy = prototypes[cls] + rng.normal(0.0, 0.15, size=(8, 8))
        xs[idx] = np.clip(noisy.reshape(-1), 0.0, 1.0)
        ys[idx] = cls
    return xs, ys


def run_demo(args: argparse.Namespace) -> None:
    torch.manual_seed(0)
    hw = NeuroBallConfig(lane_width=args.lane_width, max_tiles=args.max_tiles)

    n_in = 64
    n_out = 4
    n_hidden = min(20, hw.max_neurons - n_out)
    timesteps = args.timesteps

    xs, ys = _make_synthetic_digits(n_samples=320, seed=42)
    x_train, y_train = xs[:240], ys[:240]
    x_test, y_test = xs[240:], ys[240:]

    # Deterministic rate-coded spike trains [T, N, 64]
    def to_spike_seq(arr: np.ndarray) -> torch.Tensor:
        seq = np.zeros((timesteps, len(arr), n_in), dtype=np.float32)
        acc = np.zeros_like(arr)
        for t in range(timesteps):
            acc += arr
            fired = acc >= 1.0
            acc[fired] -= 1.0
            seq[t] = fired.astype(np.float32)
        return torch.from_numpy(seq)

    train_seq = to_spike_seq(x_train)
    test_seq = to_spike_seq(x_test)
    y_train_t = torch.from_numpy(y_train)
    y_test_t = torch.from_numpy(y_test)

    model = SimpleTwoLayerSNN(n_in=n_in, n_hidden=n_hidden, n_out=n_out, threshold=1.0, leak=0.05)
    opt = torch.optim.Adam(model.parameters(), lr=2e-2)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(args.epochs):
        opt.zero_grad()
        logits = model(train_seq)
        loss = loss_fn(logits, y_train_t)
        loss.backward()
        opt.step()

    with torch.no_grad():
        fp_preds = model(test_seq).argmax(dim=1).numpy()
    fp_acc = float((fp_preds == y_test).mean())

    # Quantize to NeuroBall INT4 and run bit-exact hardware golden simulator
    qlayer = quantize_fc_snn(
        fc_in=model.fc1,
        fc_out=model.fc2,
        threshold_fp=model.threshold,
        leak_fp=model.leak,
        hw=hw,
        v2_direct_input_ids=True,
    )
    sim = NeuroBallRefSim(qlayer, hw)

    hw_preds = []
    first_aer = None
    first_counts = None
    for i in range(len(x_test)):
        aer = encode_rate_aer(
            x_test[i],
            timesteps=timesteps,
            pre_input_offset=qlayer.pre_input_offset,
            deterministic=True,
        )
        sim.reset()
        counts, _ = sim.run_aer(aer, emit=False)
        pred = int(np.argmax(counts[:n_out]))
        hw_preds.append(pred)
        if i == 0:
            first_aer = aer
            first_counts = counts

    hw_acc = float((np.asarray(hw_preds) == y_test).mean())

    out_dir = Path(args.out_dir)
    header_path = out_dir / "neuro_model_data.h"
    export_c_header(
        out_path=header_path,
        layer=qlayer,
        hw=hw,
        aer_events=first_aer,
        expected_counts=first_counts,
        expected_label=int(y_test[0]),
    )
    # Also dump raw binary files for host/Verilator loading
    (out_dir / "cfg_beats.bin").write_bytes(pack_config_beats(qlayer))
    (out_dir / "weight_beats.bin").write_bytes(pack_weight_beats(qlayer, hw))
    (out_dir / "aer_beats.bin").write_bytes(pack_aer_beats(first_aer))

    print(f"Target HW          : laneWidth={hw.lane_width}, maxTiles={hw.max_tiles}, maxNeurons={hw.max_neurons}")
    print(f"Network topology   : {n_in} -> {n_hidden} (hidden) -> {n_out} (output), T={timesteps}")
    print(f"Quantization scale : {qlayer.scale:.4f} (thresh_hw={qlayer.thresholds[0]}, leak_hw={qlayer.leaks[0]})")
    print(f"PyTorch FP32 acc   : {fp_acc * 100:.1f}% ({int(fp_acc * len(y_test))}/{len(y_test)})")
    print(f"NeuroBall INT4 acc : {hw_acc * 100:.1f}% ({int(hw_acc * len(y_test))}/{len(y_test)})")
    print(f"Sample[0] AER len  : {len(first_aer)} events ({len(pack_aer_beats(first_aer)) // 16} x 128-bit beats)")
    print(f"Sample[0] counts   : {first_counts[:n_out].tolist()} (label={int(y_test[0])}, pred={hw_preds[0]})")
    print(f"Exported C header  : {header_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PyTorch-to-NeuroBall INT4 & AER exporter")
    parser.add_argument("--demo", action="store_true", help="Train a demo SNN, quantize, verify, and export")
    parser.add_argument("--lane-width", type=int, default=32, choices=[32, 64])
    parser.add_argument("--max-tiles", type=int, default=1, choices=[1, 2, 4])
    parser.add_argument("--timesteps", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--out-dir", type=str, default="out_neuroball")
    args = parser.parse_args()

    if args.demo:
        run_demo(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
