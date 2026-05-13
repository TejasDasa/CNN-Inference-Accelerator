"""
arm_driver.py — ARM PS Userspace Driver for CNN Accelerator
============================================================
Runs on the Zynq ARM core (Linux).  Uses /dev/mem + mmap to:
  1. Map the AXI-Lite CSR region (PL device @ base address)
  2. Allocate physically contiguous CMA buffers (via /dev/mem + reserved region
     or /dev/dma-buf) for IFM/OFM/weights
  3. Write layer configuration to CSRs
  4. Trigger compute, poll status
  5. Read back OFM from CMA buffer

Requirements on the Zynq Linux:
  - Device tree entry for the accelerator (see dtsi snippet at bottom)
  - CMA reserved memory region in device tree or uio driver
  - Run as root (or with appropriate mmap permissions)

Hardware addresses (set by Vivado address editor):
  PL AXI-Lite base: 0x43C00000 (default GP0 slave space)
  CMA region base:  0x1E000000 (512 MB - 32 MB; configure in device tree)

Usage on ARM:
  python3 arm_driver.py --manifest quant_weights/network_manifest.json \
                        --input input.npy --output output.npy

Device tree node to add in pl.dtsi:
  cnn_accel: cnn_accel@43c00000 {
      compatible = "xlnx,cnn-accel-1.0";
      reg = <0x43c00000 0x10000>;
      interrupt-parent = <&intc>;
      interrupts = <0 29 4>;
      clocks = <&clkc 15>;
  };
"""

import os
import sys
import mmap
import struct
import ctypes
import time
import argparse
import json
import numpy as np

# ---------------------------------------------------------------------------
# CSR register offsets (bytes)
# ---------------------------------------------------------------------------
REG_CTRL         = 0x000
REG_STATUS       = 0x004
REG_LAYER_TYPE   = 0x008
REG_IFM_H        = 0x00C
REG_IFM_W        = 0x010
REG_C_IN         = 0x014
REG_OFM_H        = 0x018
REG_OFM_W        = 0x01C
REG_C_OUT        = 0x020
REG_KERN_SZ      = 0x024   # [11:8]=kern_h [3:0]=kern_w
REG_STRIDE       = 0x028
REG_PADDING      = 0x02C
REG_RSHIFT       = 0x040
REG_OUT_ZP       = 0x044
REG_RELU_EN      = 0x048
REG_POOL_SIZE    = 0x04C
REG_POOL_STRIDE  = 0x050
REG_DMA_IFM_SRC  = 0x054
REG_DMA_WGT_SRC  = 0x058
REG_DMA_BIAS_SRC = 0x05C
REG_DMA_OFM_DST  = 0x060
REG_DMA_IFM_LEN  = 0x064
REG_DMA_WGT_LEN  = 0x068
REG_DMA_BIAS_LEN = 0x06C
REG_DMA_OFM_LEN  = 0x070

STATUS_DONE  = (1 << 0)
STATUS_BUSY  = (1 << 1)
STATUS_ERROR = (1 << 2)

CTRL_START = (1 << 0)
CTRL_RESET = (1 << 1)

LAYER_TYPE_CONV = 0
LAYER_TYPE_POOL = 1
LAYER_TYPE_FC   = 2


# ---------------------------------------------------------------------------
# Low-level register access via /dev/mem
# ---------------------------------------------------------------------------

class RegMap:
    """Memory-mapped register interface."""

    def __init__(self, base_addr: int, size: int = 0x10000):
        self.base_addr = base_addr
        self.size      = size
        self._fd   = open("/dev/mem", "r+b")
        self._mmap = mmap.mmap(self._fd.fileno(), size,
                               mmap.MAP_SHARED,
                               mmap.PROT_READ | mmap.PROT_WRITE,
                               offset=base_addr)

    def write32(self, offset: int, value: int):
        self._mmap.seek(offset)
        self._mmap.write(struct.pack("<I", value & 0xFFFFFFFF))

    def read32(self, offset: int) -> int:
        self._mmap.seek(offset)
        return struct.unpack("<I", self._mmap.read(4))[0]

    def close(self):
        self._mmap.close()
        self._fd.close()


# ---------------------------------------------------------------------------
# CMA / physically contiguous memory management
# ---------------------------------------------------------------------------

class CMABuffer:
    """
    Simple CMA buffer wrapper.
    Uses a pre-reserved DDR region mapped via /dev/mem.
    In production, use a proper UIO driver or DMA engine.
    """

    def __init__(self, phys_base: int, total_size: int = 32 * 1024 * 1024):
        self.phys_base = phys_base
        self.total     = total_size
        self._offset   = 0

        self._fd   = open("/dev/mem", "r+b")
        self._mmap = mmap.mmap(self._fd.fileno(), total_size,
                               mmap.MAP_SHARED,
                               mmap.PROT_READ | mmap.PROT_WRITE,
                               offset=phys_base)

    def alloc(self, nbytes: int, align: int = 64) -> tuple:
        """Returns (phys_addr, virtual view into mmap)."""
        # Align up
        off = (self._offset + align - 1) & ~(align - 1)
        if off + nbytes > self.total:
            raise MemoryError("CMA region exhausted")
        phys  = self.phys_base + off
        view  = memoryview(self._mmap)[off: off + nbytes]
        self._offset = off + nbytes
        return phys, view

    def reset(self):
        """Free all allocations (simple bump allocator reset)."""
        self._offset = 0

    def write_bytes(self, view, data: bytes):
        view[:len(data)] = data

    def read_bytes(self, view, nbytes: int) -> bytes:
        return bytes(view[:nbytes])

    def close(self):
        self._mmap.close()
        self._fd.close()


# ---------------------------------------------------------------------------
# Accelerator driver class
# ---------------------------------------------------------------------------

class CNNAccelerator:

    PL_BASE  = 0x43C00000   # AXI-Lite CSR base (Vivado address map)
    CMA_BASE = 0x1E000000   # Reserved DDR CMA region
    CMA_SIZE = 32 * 1024 * 1024  # 32 MB CMA region

    def __init__(self, pl_base: int = PL_BASE, cma_base: int = CMA_BASE):
        self.regs = RegMap(pl_base)
        self.cma  = CMABuffer(cma_base, self.CMA_SIZE)
        self._reset()
        print(f"[ACCEL] Initialized. PL@0x{pl_base:08X} CMA@0x{cma_base:08X}")

    def _reset(self):
        self.regs.write32(REG_CTRL, CTRL_RESET)
        time.sleep(0.001)
        self.regs.write32(REG_CTRL, 0)

    def _write_layer_config(self, meta: dict):
        """Write layer configuration CSRs from metadata dict."""
        layer_type = LAYER_TYPE_CONV if meta["type"] in ("conv2d",) else \
                     LAYER_TYPE_FC   if meta["type"] == "fc" else LAYER_TYPE_POOL
        self.regs.write32(REG_LAYER_TYPE, layer_type)
        self.regs.write32(REG_RSHIFT,     meta["rshift"])
        self.regs.write32(REG_OUT_ZP,     meta.get("out_zp", 0) & 0xFF)
        self.regs.write32(REG_RELU_EN,    1)  # ReLU on by default

        shape = meta["shape"]  # [C_out, C_in, KH, KW]
        c_out, c_in, kh, kw = shape[0], shape[1], shape[2] if len(shape)>2 else 1, \
                               shape[3] if len(shape)>3 else 1
        stride  = meta.get("stride",  [1, 1])[0]
        padding = meta.get("padding", [0, 0])[0]

        self.regs.write32(REG_C_IN,    c_in)
        self.regs.write32(REG_C_OUT,   c_out)
        self.regs.write32(REG_KERN_SZ, (kh << 8) | kw)
        self.regs.write32(REG_STRIDE,  stride)
        self.regs.write32(REG_PADDING, padding)

    def run_layer(self, meta: dict, ifm: np.ndarray) -> np.ndarray:
        """
        Run a single CNN layer on the accelerator.
        ifm: numpy array [H, W, C_in] uint8
        Returns OFM numpy array [H_out, W_out, C_out] uint8
        """
        self.cma.reset()

        h_in, w_in, c_in = ifm.shape
        shape = meta["shape"]
        c_out = shape[0]
        c_in_w = shape[1]
        kh = shape[2] if len(shape) > 2 else 1
        kw = shape[3] if len(shape) > 3 else 1
        stride  = meta.get("stride",  [1, 1])[0]
        padding = meta.get("padding", [0, 0])[0]

        h_out = (h_in - kh + 2 * padding) // stride + 1
        w_out = (w_in - kw + 2 * padding) // stride + 1

        assert c_in == c_in_w, f"IFM channels {c_in} != weight channels {c_in_w}"

        # Load binary weight and bias files
        wgt_data  = np.fromfile(meta["wgt_file"],  dtype=np.int8)
        bias_data = np.fromfile(meta["bias_file"], dtype=np.int32)

        # Align sizes to 8 bytes for AXI4 burst
        def align8(n): return (n + 7) & ~7

        ifm_bytes  = ifm.tobytes()
        wgt_bytes  = wgt_data.tobytes()
        bias_bytes = bias_data.tobytes()
        ofm_size   = h_out * w_out * c_out

        ifm_len  = align8(len(ifm_bytes))
        wgt_len  = align8(len(wgt_bytes))
        bias_len = align8(len(bias_bytes))
        ofm_len  = align8(ofm_size)

        # Allocate CMA regions
        ifm_phys,  ifm_view  = self.cma.alloc(ifm_len)
        wgt_phys,  wgt_view  = self.cma.alloc(wgt_len)
        bias_phys, bias_view = self.cma.alloc(bias_len)
        ofm_phys,  ofm_view  = self.cma.alloc(ofm_len)

        # Copy data into CMA
        self.cma.write_bytes(ifm_view,  ifm_bytes)
        self.cma.write_bytes(wgt_view,  wgt_bytes)
        self.cma.write_bytes(bias_view, bias_bytes)

        # Configure CSRs
        self._write_layer_config(meta)
        self.regs.write32(REG_IFM_H, h_in)
        self.regs.write32(REG_IFM_W, w_in)
        self.regs.write32(REG_OFM_H, h_out)
        self.regs.write32(REG_OFM_W, w_out)

        self.regs.write32(REG_DMA_IFM_SRC,  ifm_phys)
        self.regs.write32(REG_DMA_WGT_SRC,  wgt_phys)
        self.regs.write32(REG_DMA_BIAS_SRC, bias_phys)
        self.regs.write32(REG_DMA_OFM_DST,  ofm_phys)
        self.regs.write32(REG_DMA_IFM_LEN,  ifm_len)
        self.regs.write32(REG_DMA_WGT_LEN,  wgt_len)
        self.regs.write32(REG_DMA_BIAS_LEN, bias_len)
        self.regs.write32(REG_DMA_OFM_LEN,  ofm_len)

        # Start and wait
        t0 = time.perf_counter()
        self.regs.write32(REG_CTRL, CTRL_START)
        self._poll_done(timeout=10.0)
        elapsed = time.perf_counter() - t0
        print(f"  [{meta['name']}] done in {elapsed*1000:.1f} ms")

        # Read back OFM
        raw = self.cma.read_bytes(ofm_view, ofm_size)
        ofm = np.frombuffer(raw, dtype=np.uint8).reshape(h_out, w_out, c_out)
        return ofm

    def _poll_done(self, timeout: float = 5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            status = self.regs.read32(REG_STATUS)
            if status & STATUS_ERROR:
                raise RuntimeError(f"Accelerator reported error (STATUS=0x{status:08X})")
            if status & STATUS_DONE:
                return
            time.sleep(0.0001)
        raise TimeoutError("Accelerator did not complete within timeout")

    def close(self):
        self.regs.close()
        self.cma.close()


# ---------------------------------------------------------------------------
# Full-network inference helper
# ---------------------------------------------------------------------------

def run_inference(manifest_path: str, input_arr: np.ndarray,
                  pl_base: int = CNNAccelerator.PL_BASE,
                  cma_base: int = CNNAccelerator.CMA_BASE) -> np.ndarray:
    """
    Run full network inference using the manifest produced by quantize_weights.py.
    input_arr: uint8 numpy array [H, W, C]
    Returns final output as uint8 array.
    """
    with open(manifest_path) as f:
        layers = json.load(f)

    accel = CNNAccelerator(pl_base, cma_base)
    x = input_arr.astype(np.uint8)

    for layer in layers:
        print(f"Running layer: {layer['name']} ({layer['type']})")
        x = accel.run_layer(layer, x)

    accel.close()
    return x


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ARM driver for CNN accelerator")
    parser.add_argument("--manifest",  required=True, help="network_manifest.json")
    parser.add_argument("--input",     required=True, help="Input .npy [H,W,C] uint8")
    parser.add_argument("--output",    default="output.npy", help="Output .npy")
    parser.add_argument("--pl_base",   default=0x43C00000, type=lambda x: int(x,0))
    parser.add_argument("--cma_base",  default=0x1E000000, type=lambda x: int(x,0))
    args = parser.parse_args()

    inp = np.load(args.input)
    if inp.dtype != np.uint8:
        print("[WARN] Converting input to uint8")
        inp = inp.astype(np.uint8)

    print(f"Input shape: {inp.shape}")
    out = run_inference(args.manifest, inp, args.pl_base, args.cma_base)
    np.save(args.output, out)
    print(f"Output shape: {out.shape} -> saved to {args.output}")


if __name__ == "__main__":
    main()
