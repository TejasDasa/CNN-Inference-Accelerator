# INT8 CNN Inference Accelerator

A complete INT8 CNN inference accelerator targeting the **Digilent Cora Z7 SoC** (Zynq-7000).

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Cora Z7 SoC                              │
│                                                                  │
│  ┌───────────────┐  AXI4-Lite CSR  ┌──────────────────────────┐│
│  │  ARM Cortex   │ ──────────────► │  axi_lite_slave (CSRs)   ││
│  │  A9 (PS)      │                 └────────────┬─────────────┘│
│  │               │                              │               │
│  │  arm_driver.py│                 ┌────────────▼─────────────┐│
│  │               │ ◄─── IRQ ──────│     dma_controller        ││
│  │               │                │  (Load IFM/WGT/BIAS,      ││
│  └───────┬───────┘                │   Store OFM)              ││
│          │                        └───┬──────────┬────────────┘│
│          │                            │          │              │
│    AXI4 HP0              ┌────────────▼──┐  ┌───▼────────────┐ │
│    (DDR access) ◄────────│  axi4_master  │  │  conv_engine   │ │
│          │               └───────────────┘  │  + relu_requant│ │
│          │                                  └───────┬────────┘ │
│   ┌──────▼────────────────────────────────────────┐│           │
│   │         BRAM (IFM 16KB, WGT 32KB,             ││           │
│   │               OFM 16KB, BIAS 1KB)             ◄┘           │
│   └────────────────────────────────────────────────┘           │
└─────────────────────────────────────────────────────────────────┘
```

## Data Flow

1. **ARM** quantizes FP32 model weights offline → INT8 binary files
2. ARM writes **layer config** to CSRs (dimensions, scale factors)
3. ARM writes **DMA addresses** (DDR src/dst for IFM, weights, OFM)
4. ARM sets `CTRL[0]=1` → **DMA controller** loads IFM + WGT + BIAS into BRAMs
5. **Conv engine** computes direct INT8 convolution with ReLU/requant
6. DMA controller writes OFM back to DDR
7. ARM receives **IRQ**, reads OFM from DDR

## File Structure

```
rtl/
├── mac_unit.v          — Signed 8×8 MAC with 32-bit accumulator
├── pe_array.v          — N parallel MAC units
├── conv_engine.v       — Direct convolution FSM (output-stationary)
├── relu_requant.v      — ReLU + arithmetic-shift requantization INT32→UINT8
├── pool_unit.v         — 2×2 max pooling
├── weight_bram.v       — 32 KB dual-port BRAM (weights)
├── feature_bram.v      — 16 KB dual-port BRAM (IFM / OFM)
├── bias_bram.v         — 1 KB BRAM (INT32 biases)
├── axi_lite_slave.v    — AXI4-Lite CSR slave (PS config interface)
├── axi4_master.v       — AXI4 burst master (PL→DDR via HP port)
├── dma_controller.v    — DMA FSM orchestrating load/compute/store
└── cnn_accelerator_top.v — Top module wiring everything together

tb/
├── tb_mac_unit.v       — MAC unit testbench
└── tb_conv_engine.v    — Conv engine 1×1 smoke test

scripts/
├── quantize_weights.py — PyTorch FP32→INT8 quantization + export
└── arm_driver.py       — ARM userspace driver (/dev/mem mmap)

constraints/
└── cora_z7.xdc         — Timing + bitstream constraints
```

## Quantization Scheme

| Parameter       | Weights            | Activations         | Bias       |
|-----------------|--------------------|---------------------|------------|
| Scheme          | Symmetric per-tensor | Asymmetric per-tensor | INT32     |
| Formula         | `q = round(w/S_w)` | `q = round(x/S_x)+zp` | `b_int = round(b/(S_w·S_x))` |
| Range           | [-127, 127]        | [0, 255]            | [-2³¹, 2³¹] |
| Requant (output)| -                  | `>> rshift` + clip  | -          |

The right-shift `rshift` approximates `M = (S_w · S_x) / S_y` as a power-of-two.

## Vivado Project Setup

1. Create new project for `xc7z007sclg400-1` (Z7-07S) or `xc7z010clg400-1` (Z7-10)
2. Add all `rtl/*.v` as design sources
3. Add `constraints/cora_z7.xdc`
4. Add Zynq PS IP block; configure:
   - Enable `M_AXI_GP0` (32-bit, for CSR AXI-Lite)
   - Enable `S_AXI_HP0` (64-bit, for DMA)
   - FCLK_CLK0 = 100 MHz
5. Connect PS to `cnn_accelerator_top`:
   - `M_AXI_GP0` → `s_axi_*` ports
   - `S_AXI_HP0` ← `m_axi_*` ports
   - `FCLK_CLK0` → `clk`
   - `FCLK_RESET0_N` → `rst_n`
   - `irq_done` → PS `IRQ_F2P[0]`
6. Run synthesis → implementation → generate bitstream
7. Export hardware (`.xsa`), create PetaLinux project

## Resource Estimates (Cora Z7-07S)

| Resource | Used (est.) | Available |
|----------|-------------|-----------|
| LUTs     | ~3,500      | 13,300    |
| FFs      | ~2,000      | 17,600    |
| BRAM36   | ~14         | 50        |
| DSP48    | ~8          | 66        |

## Running Simulation (Icarus Verilog)

```bash
# MAC unit test
iverilog -o sim_mac tb/tb_mac_unit.v rtl/mac_unit.v && vvp sim_mac

# Convolution engine test
iverilog -o sim_conv tb/tb_conv_engine.v rtl/conv_engine.v rtl/mac_unit.v rtl/relu_requant.v && vvp sim_conv
```

## Running Inference on ARM

```bash
# 1. Quantize weights (on host PC)
python3 scripts/quantize_weights.py --demo --out_dir quant_weights/

# 2. Copy files to Zynq SD card / NFS
scp -r quant_weights/ root@cora-z7:/home/root/
scp scripts/arm_driver.py root@cora-z7:/home/root/

# 3. On ARM (as root):
python3 arm_driver.py \
    --manifest quant_weights/network_manifest.json \
    --input input_image.npy \
    --output prediction.npy
```

## Performance

For a 32×32×3 input, single conv layer (64 filters, 3×3, same padding):
- Operations: 32×32×64×3×3×3 = ~1.77M MACs
- At 100 MHz, 1 MAC/cycle: ~17.7 ms
- With N_PE=8 parallelism: ~2.2 ms

Throughput scales linearly with `N_PE` (up to BRAM port bandwidth limit).

## Extending to More Layer Types

- **Depthwise conv**: set `c_in=1`, `c_out=1` per filter group
- **Fully connected**: reshape to `1×1×N_in` IFM, `N_out×N_in×1×1` weights
- **BatchNorm** (folded): absorbed into bias and scale during quantization
- **Skip connections (ResNet)**: requires OFM BRAM double-buffering + adder stage
