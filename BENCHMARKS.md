# Hardware & Performance Benchmarks

[← Back to README](./README.md)

This document tracks inference latency across precision formats and hardware backends for `yolo26n.onnx`, along with a root-cause analysis of an unexpected **INT8 quantization slowdown** observed on Intel x86 CPU hardware.

---

## 1. Benchmark Methodology

To ensure apples-to-apples comparisons across devices and avoid webcam I/O noise:
* **Input:** Fixed static image resized to `[640x640]`, batch size `1`.
* **Warm-up:** `10` untimed inference passes prior to measurement to exclude CUDA/ORT initialization and memory allocation overhead.
* **Scope:** Latency numbers below isolate pure model inference (`session.run()`). OpenCV capture, NumPy preprocessing (`BGR→RGB`, normalization, transpose), and HUD rendering take `<5 ms` combined.
* **Provider Verification:** Every run asserts `session.get_providers()` to guarantee the target accelerator is active (preventing ONNX Runtime from silently falling back to `CPUExecutionProvider`).

---

## 2. Test Environments

| Environment | Hardware | Runtime / Provider | Model File |
| :--- | :--- | :--- | :--- |
| **Local Edge (Laptop)** | Intel Core Ultra 7 (`[155U]`) | `onnxruntime` (`CPUExecutionProvider`) | `yolo26n.onnx` (9.48 MB) / `yolo26n_int8.onnx` (2.77 MB) |
| **Cloud GPU** | NVIDIA T4 (Google Colab) | `onnxruntime-gpu` (`CUDAExecutionProvider`) | `yolo26n.onnx` (9.48 MB) |

---

## 3. Results

| Hardware | Provider | Precision | Model Size | Avg Latency | Theoretical FPS | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| Laptop CPU (Core Ultra 7) | `CPUExecutionProvider` | **FP32** | 9.48 MB | **~20.0 ms** | ~50.0 FPS | Default production config |
| Laptop CPU (Core Ultra 7) | `CPUExecutionProvider` | INT8 | 2.77 MB | ~200.0 ms | ~5.0 FPS | **10x regression** |
| Colab NVIDIA T4 | `CUDAExecutionProvider` | **FP32** | 9.48 MB | **11.98 ms** | ~83.47 FPS | 1.9x faster than laptop CPU FP32 |
| Colab NVIDIA T4 | `CUDAExecutionProvider` | FP16 | — | *Not measured yet* | — | Expected speedup via T4 Tensor Cores |
| Laptop iGPU / NPU | `OpenVINOExecutionProvider` | FP16 / INT8 | — | *Not measured yet* | — | Target backend for Intel hardware |

---

## 4. Likely Causes of the INT8 Slowdown (20 ms → ~200 ms)

Quantizing `yolo26n` to INT8 reduced model size by **71%** (9.48 MB → 2.77 MB), but CPU latency rose from **~20 ms to ~200 ms** (~10x slower).

The likely cause is quantization overhead in ONNX Runtime's CPU backend. This has not yet been confirmed by profiling.

### Engineering Decision & Next Steps
* **Immediate Fix:** Reverted `main.py` to **FP32** (`yolo26n.onnx`), restoring real-time **~20 ms** CPU inference.
* **Planned Optimization:**
  1. Profile the INT8 graph using `ort.SessionOptions().enable_profiling = True` to isolate the exact top-latency nodes.
  2. Test **static calibration quantization** (`quantize_static`) with `QUInt8` activations + `QInt8` weights (`U8S8`) while excluding the detection head.
  3. Benchmark **Intel OpenVINO** (with NNCF INT8 quantization) to evaluate fused CPU execution alongside the Core Ultra 7's integrated GPU and NPU.
