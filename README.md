# Real-Time Object Detection (ONNX Runtime)

[**Overview**](#overview) | [**Benchmarks**](./Benchmarks.md) | [**Architecture**](#pipeline-architecture) | [**Quickstart**](#quickstart) | [**Gallery**](#detection-gallery)

A lightweight, local real-time object detection pipeline built with **OpenCV**, **NumPy**, and **ONNX Runtime**. Designed to decouple inference from heavy training frameworks (PyTorch) and systematically benchmark edge CPU vs. cloud GPU execution on `yolo26n`.

---

## Performance Snapshot

*Pure inference latency (`session.run()`), averaged over 100 warmed-up runs on a static `[640x640]` input. Preprocessing and HUD rendering add `<5 ms`.*

| Hardware | Execution Provider | Precision | Model Size | Avg Latency | Throughput |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Intel Core Ultra 7 (Laptop CPU)** | `CPUExecutionProvider` | **FP32** | 9.48 MB | **20.0 ms** | ~50.0 FPS |
| **Intel Core Ultra 7 (Laptop CPU)** | `CPUExecutionProvider` | INT8 | 2.77 MB | ~200.0 ms | ~5.0 FPS |
| **NVIDIA T4 (Google Colab GPU)** | `CUDAExecutionProvider` | **FP32** | 9.48 MB | **12.2 ms** | ~82.0 FPS |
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
