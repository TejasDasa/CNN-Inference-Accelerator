"""
quantize_weights.py — FP32 -> INT8 Symmetric Quantization
==========================================================
Converts trained PyTorch model weights to INT8 binary files
ready for loading onto the FPGA accelerator.

Quantization scheme: symmetric per-tensor (weights), asymmetric per-tensor (activations)
  scale    = max(|W|) / 127
  INT8_val = clip(round(FP32_val / scale), -127, 127)

Bias is kept as INT32, pre-scaled:
  bias_int32 = round(bias_fp32 / (scale_w * scale_x))

Output files (in out_dir/):
  <layer>_weights.bin  — INT8, packed row-major [C_out, C_in, KH, KW]
  <layer>_bias.bin     — INT32 little-endian, [C_out]
  <layer>_meta.json    — scale factors, shapes, rshift value

Usage:
  python quantize_weights.py --model model.pth --out_dir quant_weights/ [--calib_data calib.npy]
"""

import argparse
import os
import json
import struct
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[WARN] PyTorch not found. Using numpy-only mode.")


# ---------------------------------------------------------------------------
# Core quantization functions
# ---------------------------------------------------------------------------

def compute_scale_symmetric(tensor: np.ndarray, bits: int = 8) -> float:
    """Symmetric per-tensor scale: scale = max(|x|) / (2^(bits-1) - 1)"""
    max_val = np.max(np.abs(tensor))
    if max_val == 0:
        return 1.0
    return float(max_val) / (2 ** (bits - 1) - 1)


def quantize_symmetric(tensor: np.ndarray, scale: float, bits: int = 8) -> np.ndarray:
    """Quantize to signed INT8 using symmetric scheme."""
    q_max = 2 ** (bits - 1) - 1   # 127
    q_min = -(2 ** (bits - 1))    # -128
    q = np.round(tensor / scale).astype(np.int32)
    return np.clip(q, q_min, q_max).astype(np.int8)


def compute_scale_asymmetric(tensor: np.ndarray, bits: int = 8):
    """Asymmetric per-tensor scale for activations.
    Returns (scale, zero_point) where:
      q = clip(round(x/scale) + zp, 0, 255)
      x = scale * (q - zp)
    """
    x_min = float(np.min(tensor))
    x_max = float(np.max(tensor))
    q_min = 0
    q_max = 2 ** bits - 1  # 255
    scale = (x_max - x_min) / (q_max - q_min) if x_max != x_min else 1.0
    zero_point = int(np.clip(np.round(q_min - x_min / scale), q_min, q_max))
    return scale, zero_point


def quantize_bias(bias_fp: np.ndarray, scale_w: float, scale_x: float) -> np.ndarray:
    """Quantize bias to INT32 using combined input/weight scale."""
    scale_b = scale_w * scale_x
    return np.round(bias_fp / scale_b).astype(np.int32)


def compute_requant_shift(scale_w: float, scale_x: float, scale_y: float) -> int:
    """
    Compute the right-shift for requantisation.
    The accumulated INT32 value is: acc = sum(q_x * q_w) (+ bias)
    We need: q_y = round(acc * M) where M = (scale_x * scale_w) / scale_y
    We approximate M as M = m0 / 2^n where n = rshift.
    For simplicity we pick n such that m0 ~ 1, i.e. n = floor(-log2(M)).
    """
    M = (scale_w * scale_x) / scale_y
    if M <= 0:
        return 0
    rshift = int(np.floor(-np.log2(M)))
    rshift = max(0, min(31, rshift))
    return rshift


# ---------------------------------------------------------------------------
# Layer extraction from PyTorch
# ---------------------------------------------------------------------------

def extract_conv_layer(module, name: str, scale_x: float, scale_y: float, out_dir: str):
    """Extract, quantize, and export one Conv2d layer."""
    w = module.weight.detach().cpu().numpy()   # [C_out, C_in, KH, KW]
    b = module.bias.detach().cpu().numpy() if module.bias is not None else np.zeros(w.shape[0])

    scale_w = compute_scale_symmetric(w)
    w_int8  = quantize_symmetric(w, scale_w)
    b_int32 = quantize_bias(b, scale_w, scale_x)
    rshift  = compute_requant_shift(scale_w, scale_x, scale_y)

    c_out, c_in, kh, kw = w.shape

    # Write weight binary [C_out, C_in, KH, KW] row-major
    wgt_path = os.path.join(out_dir, f"{name}_weights.bin")
    w_int8.astype(np.int8).tofile(wgt_path)

    # Write bias binary [C_out] little-endian int32
    bias_path = os.path.join(out_dir, f"{name}_bias.bin")
    b_int32.astype(np.int32).tofile(bias_path)

    meta = {
        "name":      name,
        "type":      "conv2d",
        "shape":     [c_out, c_in, kh, kw],
        "scale_w":   float(scale_w),
        "scale_x":   float(scale_x),
        "scale_y":   float(scale_y),
        "rshift":    int(rshift),
        "wgt_file":  wgt_path,
        "bias_file": bias_path,
        "stride":    list(module.stride),
        "padding":   list(module.padding),
    }

    meta_path = os.path.join(out_dir, f"{name}_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  [{name}] conv {c_out}x{c_in}x{kh}x{kw}  "
          f"scale_w={scale_w:.6f} scale_x={scale_x:.6f} rshift={rshift}")
    return meta


def extract_fc_layer(module, name: str, scale_x: float, scale_y: float, out_dir: str):
    """Extract, quantize, and export one Linear layer (treated as 1x1 conv)."""
    w = module.weight.detach().cpu().numpy()   # [out, in]
    b = module.bias.detach().cpu().numpy() if module.bias is not None else np.zeros(w.shape[0])

    # Reshape to [C_out, C_in, 1, 1] to match conv format
    w4d = w[:, :, np.newaxis, np.newaxis]
    scale_w = compute_scale_symmetric(w4d)
    w_int8  = quantize_symmetric(w4d, scale_w)
    b_int32 = quantize_bias(b, scale_w, scale_x)
    rshift  = compute_requant_shift(scale_w, scale_x, scale_y)

    c_out = w.shape[0]

    wgt_path  = os.path.join(out_dir, f"{name}_weights.bin")
    bias_path = os.path.join(out_dir, f"{name}_bias.bin")
    w_int8.astype(np.int8).tofile(wgt_path)
    b_int32.astype(np.int32).tofile(bias_path)

    meta = {
        "name":      name,
        "type":      "fc",
        "shape":     list(w.shape),
        "scale_w":   float(scale_w),
        "scale_x":   float(scale_x),
        "scale_y":   float(scale_y),
        "rshift":    int(rshift),
        "wgt_file":  wgt_path,
        "bias_file": bias_path,
    }
    meta_path = os.path.join(out_dir, f"{name}_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  [{name}] fc {w.shape[0]}x{w.shape[1]}  "
          f"scale_w={scale_w:.6f} scale_x={scale_x:.6f} rshift={rshift}")
    return meta


# ---------------------------------------------------------------------------
# Demo: simple CNN for MNIST/CIFAR-10
# ---------------------------------------------------------------------------

def create_demo_model():
    """
    Returns a toy CNN (LeNet-style) for demonstration purposes.
    Replace with your trained model.
    Architecture:
      conv1: 1->6,  5x5
      conv2: 6->16, 5x5
      fc1:  256->120
      fc2:  120->84
      fc3:   84->10
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to create/load a model.")

    class LeNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 6, 5, padding=2)
            self.conv2 = nn.Conv2d(6, 16, 5)
            self.fc1   = nn.Linear(16*5*5, 120)
            self.fc2   = nn.Linear(120, 84)
            self.fc3   = nn.Linear(84, 10)
        def forward(self, x):
            import torch.nn.functional as F
            x = F.relu(self.conv1(x)); x = F.max_pool2d(x, 2)
            x = F.relu(self.conv2(x)); x = F.max_pool2d(x, 2)
            x = x.view(-1, 16*5*5)
            x = F.relu(self.fc1(x)); x = F.relu(self.fc2(x))
            return self.fc3(x)

    model = LeNet()
    # Initialise with random weights (replace with trained weights in practice)
    for p in model.parameters():
        nn.init.uniform_(p, -0.5, 0.5)
    return model


# ---------------------------------------------------------------------------
# Calibration-based activation scale estimation
# ---------------------------------------------------------------------------

def estimate_activation_scales(model, calib_data: np.ndarray, device="cpu"):
    """
    Run calibration data through the model and record per-layer activation
    ranges to determine scale_x and scale_y for each layer.
    Returns dict: {layer_name: (scale_x, scale_y)}
    """
    if not HAS_TORCH:
        return {}

    model.eval()
    hooks   = {}
    ranges  = {}
    handles = []

    def make_hook(name):
        def hook(m, inp, out):
            x_np = inp[0].detach().cpu().numpy()
            y_np = out.detach().cpu().numpy()
            if name not in ranges:
                ranges[name] = {"x_max": 0, "y_max": 0}
            ranges[name]["x_max"] = max(ranges[name]["x_max"], float(np.max(np.abs(x_np))))
            ranges[name]["y_max"] = max(ranges[name]["y_max"], float(np.max(np.abs(y_np))))
        return hook

    import torch
    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            handles.append(m.register_forward_hook(make_hook(name)))

    t = torch.from_numpy(calib_data).float()
    with torch.no_grad():
        model(t)

    for h in handles:
        h.remove()

    scales = {}
    for name, r in ranges.items():
        scale_x = r["x_max"] / 127.0 if r["x_max"] > 0 else 1.0
        scale_y = r["y_max"] / 127.0 if r["y_max"] > 0 else 1.0
        scales[name] = (scale_x, scale_y)
    return scales


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Quantize CNN weights to INT8")
    parser.add_argument("--model",      default=None,          help="Path to .pth model file (state_dict)")
    parser.add_argument("--out_dir",    default="quant_weights", help="Output directory")
    parser.add_argument("--calib_data", default=None,          help="Path to calibration data .npy [N,C,H,W]")
    parser.add_argument("--demo",       action="store_true",   help="Quantize demo LeNet model")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.demo or args.model is None:
        print("[INFO] Creating demo LeNet model...")
        if not HAS_TORCH:
            print("[ERROR] PyTorch required for demo mode.")
            return
        model = create_demo_model()
    else:
        import torch
        model = create_demo_model()  # define architecture first
        state = torch.load(args.model, map_location="cpu")
        model.load_state_dict(state)
        print(f"[INFO] Loaded model from {args.model}")

    # Estimate activation scales
    if args.calib_data is not None:
        calib = np.load(args.calib_data)
        print(f"[INFO] Calibrating with {calib.shape[0]} samples...")
        scales = estimate_activation_scales(model, calib)
    else:
        print("[WARN] No calibration data. Using scale_x=1.0 for all layers (suboptimal).")
        scales = {}

    print("[INFO] Quantizing layers...")
    all_meta = []
    for name, m in model.named_modules():
        scale_x, scale_y = scales.get(name, (1.0 / 127.0, 1.0 / 127.0))
        if isinstance(m, __import__("torch").nn.Conv2d):
            meta = extract_conv_layer(m, name, scale_x, scale_y, args.out_dir)
            all_meta.append(meta)
        elif isinstance(m, __import__("torch").nn.Linear):
            meta = extract_fc_layer(m, name, scale_x, scale_y, args.out_dir)
            all_meta.append(meta)

    # Write network manifest
    manifest_path = os.path.join(args.out_dir, "network_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(all_meta, f, indent=2)
    print(f"[INFO] Manifest written to {manifest_path}")
    print(f"[INFO] Quantized {len(all_meta)} layers -> {args.out_dir}/")


if __name__ == "__main__":
    main()
