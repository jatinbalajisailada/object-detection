## 📊 Hardware & Performance Benchmarks

This engine is specifically engineered to be highly portable, testing the limits of what is possible on standard, low-power edge hardware without requiring dedicated cloud GPU clusters.

**Current CPU-Only Benchmarks:**
* **Hardware:** Standard Laptop CPU (Power-saving microarchitecture, no dedicated GPU utilization).
* **Model Pipeline:** YOLO INT8 Quantized. (9.48 MB to 2.77 MB)
* **Average Latency:** ~170ms – ~300ms (~3.33 to ~5.882 FPS).

**Architecture Notes:**
The current latency is a direct reflection of physical hardware constraints, not software bloat. The surrounding Python/NumPy pipeline (BGR to RGB conversion, array scaling, matrix formatting, and OpenCV HUD rendering) executes in under **5 milliseconds**. 

The remaining latency is entirely bottlenecked by the physical CPU vectorization limits during the `Session.Run()` matrix multiplication phase. Power-saving CPUs lack the advanced hardware vectorization cores (like AVX-512 VNNI) required for high-speed integer math. 

**Scaling to Real-Time (30+ FPS):**
Because the pipeline is fully optimized, the architecture is built to scale instantly. To achieve sub-30ms latency on capable hardware, the ONNX Runtime execution provider simply needs to be shifted from `CPUExecutionProvider` to a hardware-accelerated pipeline like `DmlExecutionProvider` (DirectML) or `CUDAExecutionProvider`, seamlessly offloading the tensor math to dedicated graphics cores.