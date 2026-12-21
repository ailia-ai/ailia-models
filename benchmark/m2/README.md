# Apple M2 inference benchmarks

Mean inference latency in milliseconds for one image on an Apple M2 running macOS. Lower is better. Each result excludes the first inference and averages the next 10 calls on the same session.

| Model | Input (H × W) | ailia SDK CPU | ailia SDK CPU (Apple Accelerate) | ailia SDK GPU (MPS) |
| --- | --- | ---: | ---: | ---: |
| [YOLOX-S](../../object_detection/yolox/) | 640 × 640 | 82.0 | 77.6 | 14.3 |
| [Detic SwinB LVIS](../../object_detection/detic/) | 600 × 800 | 1,683.9 | 976.0 | — |

Detic does not produce correct results on MPS, so no value is shown. On `desk.jpg`, the CPU and Apple Accelerate runs returned 27 detections and the MPS run returned 2. See [Detic on MPS](#detic-on-mps).

## Test setup

- MacBook Air (M2, 2022, `Mac14,2`) with 24 GB memory, macOS 27.2.1.
- [ailia-models at 1ebf26df](https://github.com/ailia-ai/ailia-models/tree/1ebf26dfc4c0c2642db92c0e9518b7b860a4667a), Python 3.12.13.
- ailia Python 1.7.0.0 with the bundled native library (`1.7.0.2835`). Environment 0 uses CPU, environment 1 uses Apple Accelerate and environment 2 uses MPS.

```
Environment(id=0, type='CPU', name='CPU', backend='NONE', props=[])
Environment(id=1, type='BLAS', name='CPU-AppleAccelerate', backend='NONE', props=[])
Environment(id=2, type='GPU', name='MPSDNN-Apple M2', backend='MPS', props=['FP16'])
```

## Measurement procedure

1. Use the ONNX weights and sample preprocessing from ailia-models.
   - YOLOX-S uses `yolox_s.opt.onnx` and [input.jpg](../../object_detection/yolox/input.jpg). Apply `yolox_utils.preproc` and add a batch dimension.
   - Detic uses `Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx` and [desk.jpg](../../object_detection/detic/desk.jpg). Apply `detic.preprocess` and pass the original image size `[960, 1280]` as the INT64 input `im_hw`.
2. Create a session for each model and environment. For Detic, use the same memory mode as `detic.py`. Time each synchronous call with `time.perf_counter_ns()`. Use `Net.run` for YOLOX-S and `Net.predict` for Detic.
3. Exclude session creation, image preprocessing, application postprocessing and rendering. Operations inside the ONNX graph, including Detic mask generation, count toward latency. The sample CLI timer for Detic also includes preprocessing, so its results can differ from this table.

## Per-run times (ms)

| Model | Environment | Times |
| --- | --- | --- |
| YOLOX-S | CPU | 94.7, 79.9, 80.5, 80.3, 80.5, 78.0, 83.2, 80.4, 81.8, 81.2 |
| YOLOX-S | CPU (Apple Accelerate) | 76.8, 78.9, 78.8, 78.7, 77.8, 76.8, 76.8, 76.8, 77.3, 77.4 |
| YOLOX-S | GPU (MPS) | 15.0, 14.3, 14.4, 14.1, 14.4, 14.1, 14.0, 14.1, 14.1, 14.3 |
| Detic | CPU | 1587.1, 1497.2, 1989.0, 1766.2, 2004.7, 1567.2, 1563.5, 1610.7, 1641.6, 1612.0 |
| Detic | CPU (Apple Accelerate) | 922.8, 1024.3, 986.7, 987.2, 991.0, 1057.3, 923.5, 1051.0, 907.0, 909.0 |
| Detic | GPU (MPS) | 1471.6, 1440.3, 1415.6, 1457.8, 1488.7, 1411.8, 1404.2, 1410.1, 1401.5, 1472.9 |

The MacBook Air has no fan, and the Detic CPU times vary from run to run.

## Detic on MPS

On MPS, Detic runs but detects far fewer objects in `desk.jpg` than on the CPU. YOLOX-S gives the same detections in all three environments.

| Model | CPU | CPU (Apple Accelerate) | GPU (MPS) |
| --- | ---: | ---: | ---: |
| Swin-B LVIS (default) | 27 | 27 | 2 |
| R50 LVIS (`-m R50_640_4x`) | 20 | — | 1 |

The Swin-B counts are the detections returned by `Net.predict` in the runs above. The R50 counts are the length of the list written by `detic.py -w json`. Using the CPU memory mode (`reuse_interstage=True`) on MPS also returns 2 detections for Swin-B.
