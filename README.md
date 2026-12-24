# OBJECT DETECTION (ONNX Runtime)

[**Performance**](#performance-snapshot) | [**Benchmarks**](./BENCHMARKS.md) | [**Architecture**](#pipeline-architecture) | [**Browser Demo**](#browser-deployment-nextjs--webgpu) | [**Quickstart**](#quickstart) | [**Gallery**](#detection-gallery)

A lightweight, local real-time object detection pipeline built with **OpenCV**, **NumPy**, and **ONNX Runtime**. Designed to decouple inference from heavy training frameworks (PyTorch) and systematically benchmark edge CPU vs. cloud GPU execution on `yolo26n`.

---

## Performance Snapshot

*Pure inference latency (`session.run()`), averaged over 100 warmed-up runs on a static `[640x640]` input. Preprocessing and HUD rendering add `<5 ms`.*

| Hardware | Execution Provider | Precision | Model Size | Avg Latency | Throughput |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Intel Core Ultra 7 (Laptop CPU)** | `CPUExecutionProvider` | **FP32** | 9.48 MB | **~20.0 ms** | ~50.0 FPS |
| **Intel Core Ultra 7 (Laptop CPU)** | `CPUExecutionProvider` | INT8 | 2.77 MB | ~200.0 ms | ~5.0 FPS |
| **NVIDIA T4 (Google Colab GPU)** | `CUDAExecutionProvider` | **FP32** | 9.48 MB | **11.98 ms** | ~83.47 FPS |
| **Intel Core Ultra 7 (iGPU / NPU)** | `OpenVINOExecutionProvider` | FP16 / INT8 | — | *In progress* | — |

> **Why is INT8 ~8.7x slower than FP32 on CPU?** While INT8 cut model size by **71%** (9.48 MB → 2.77 MB), un-fused quantized ops and dynamic activation overhead caused severe x86 kernel fallback. The production pipeline currently defaults to **FP32** for real-time CPU performance. See the full root-cause analysis and methodology in **[Benchmarks.md](./Benchmarks.md)**.

---

## Pipeline Architecture

```text
Webcam Frame (OpenCV BGR)
   │
   ▼  (<5 ms total pre/post-processing)
NumPy Preprocessing (BGR → RGB, normalize [0,1], HWC → CHW, batch dim)
   │
   ▼
ONNX Runtime InferenceSession (yolo26n.onnx, FP32)
   │
   ▼
Direct Output Parsing (end-to-end exported 3D detection tensor — no manual NMS)
   │
   ▼
OpenCV HUD Overlay (bounding boxes, COCO labels, confidence scores, live latency)
```

### Engineering Highlights
* **Decoupled Deployment:** Runs inference directly via `onnxruntime`, removing PyTorch and Ultralytics runtime dependencies from the inference loop.
* **Graph-Integrated Post-Processing:** Consumes pre-filtered 3D bounding box tensors directly from the exported ONNX graph, avoiding Python-side Non-Maximum Suppression (NMS) overhead.
* **Verified Hardware Execution:** Explicitly checks `session.get_providers()` at initialization to prevent silent CPU fallbacks during GPU benchmarking.
* **Live Telemetry:** Renders per-frame inference latency (ms) and class confidence scores directly onto the video stream.

---

## Browser Deployment (Next.js + WebGPU)

To make the same `yolo26n.onnx` (FP32, `640×640`) model accessible with zero local setup or Python backend, I also built and deployed a **100% client-side web app** using **Next.js** and **ONNX Runtime Web**, hosted on Vercel.

* **Live Demo:** [yolo26-webgpu-bench.vercel.app](https://yolo26-webgpu-bench.vercel.app)
* **Source Repository:** [jatinbalajisailada/yolo26-webgpu-bench](https://github.com/jatinbalajisailada/yolo26-webgpu-bench)
* **Key Details:** Runs letterboxing (`OffscreenCanvas`), `[1, 3, 640, 640]` tensor packing, and NMS-free `[1, 300, 6]` inference inside a background **Web Worker** using zero-copy `ImageBitmap` transfers. Supports live toggling between **GPU (WebGPU)** (~100 ms on Intel Core Ultra 7 iGPU) and **CPU (WASM)** (~500 ms)—a **~5× speedup** in the browser—with automatic fallback to WASM on devices without WebGPU.

---

## Quickstart

### Prerequisites
* Python 3.9+
* Webcam (for live demo)

### Installation
```bash
git clone [https://github.com/jatinbalajisailada/object-detection.git](https://github.com/jatinbalajisailada/object-detection.git)
cd object-detection
```
Install dependencies (CPU)
```bash
pip install opencv-python numpy onnxruntime
```
Optional: For NVIDIA GPU execution
```bash
pip uninstall -y onnxruntime && pip install onnxruntime-gpu
```

### Run Live Inference
```bash
python main.py
```

---

## Tech Stack
* **Inference Engine:** ONNX Runtime (`CPUExecutionProvider` / `CUDAExecutionProvider`)
* **Preprocessing & Tensor Ops:** NumPy
* **Video I/O & Visualization:** OpenCV (`cv2`)
* **Model:** `yolo26n` exported to ONNX (FP32)

---

## Detection Gallery

| IDE & Live Pipeline | Cloud GPU Inference (Colab T4) |
| :---: | :---: |
| ![IDE View](screenshots/ide.jpeg) | ![GPU Inference](screenshots/gpu-inference.jpg) |

| Quantization Regression (PATCHED) | CPU Latency |
| :---: | :---: |
| ![CPU Latency HUD](screenshots/latency.jpeg) | ![Single Object Detection](screenshots/single_object.jpeg) |

| Multi-Object Detection | Object Detection (Bowl) |
| :---: | :---: |
| ![Multiple Objects](screenshots/multiple.jpeg) | ![Bowl Detection](screenshots/bowl.jpeg) |
