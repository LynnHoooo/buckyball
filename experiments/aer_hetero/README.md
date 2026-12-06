# Always-On Heterogeneous Edge SoC Experiments (`AerBall` + `Gemmini`)

This experimental branch (`exp/aer-hetero`) evaluates **Scenario 1: Always-On Event-Driven Coprocessor + On-Demand Dense NPU** on Buckyball's shared-Bank SoC architecture (0 KB private weight SRAM).

## Key Results (Verilator RTL + NeuroBench Metrics)

1. **3-Layer Spiking-CNN on MNIST (`Conv1(1->16, 3x3, s=2) -> Conv2(16->32, 3x3, s=2) -> FC3(512->10)`, T=6)**:
   - PyTorch INT4 QAT accuracy: **95.75%** (10,000 test images); Hardware golden sim: **97.00%** (first 200 images).
   - Verilator RTL (`AerConvBall`, 2D Event Conv AGU + 3 KB `vmTile`): **10/10 Bit-Exact** across digits `0..9`, avg **8,219 cycles/image** (~82 us @ 100 MHz).
2. **11-Class DVS Dynamic Gesture Recognition (`Conv1(2->16) -> Conv2(16->32) -> FC3(512->11)`, T=12, 2-ch ON/OFF)**:
   - PyTorch INT4 QAT accuracy: **92.42%** -> Hardware INT4 accuracy: **92.42%** (0.00% quantization drop).
   - Input sparsity **97.78%**, Conv1 output **96.84%**, Conv2 output **93.48%**.
   - Verilator RTL: **11/11 Bit-Exact**, demonstrating **8.7x content-adaptive compute scaling** (`1,549` cycles on idle background vs. `13,431` cycles on heavy motion; avg **7,445 cycles/gesture**).
3. **Always-On Heterogeneous Duty-Cycle Benchmark (`AerBall` Sentinel + `Gemmini` On-Demand)**:
   - At **5% target duty cycle**: **16.4x** cycle speedup and **25.3x** compute energy reduction vs. Gemmini-Only Always-On.
   - At **10% target duty cycle**: **9.7x** cycle speedup and **12.7x** compute energy reduction, with **0 KB** private weight SRAM.

![Always-On Heterogeneous Benchmark](./hetero_always_on_benchmark.png)

## Files
- `AerConvBall.scala`: Shared-Bank `AerBall` extended with 2D Event Conv AGU (`convMode=1`, `3x3`/`1x1`, `stride=1/2`, `pad=0/1`, 3 KB `vmTile`).
- `export_neuroball.py`: PyTorch INT4 quantizer, 128-bit Bank packer, and 16-bit AER encoder.
- `train_scnn_aerconv.py`: 3-layer INT4 QAT Spiking-CNN trainer & exporter for MNIST.
- `train_dvs_gesture_aerconv.py`: 11-class 2-ch ON/OFF DVS gesture trainer & exporter.
- `run_hetero_always_on_bench.py`: Duty-cycle heterogeneous SoC benchmark & figure generator.
- `results.json`, `hetero_always_on_benchmark.png`, `neuroball_pipeline_benchmark.png`: Measured results and figures.
