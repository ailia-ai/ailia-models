# Qualcomm QCS9100 inference benchmarks

The test board was an Advantech AIR055 A1. Linux reports QCS9075 (SoC ID 676). Qualcomm AI Runtime (QAIRT) reports QNN SoC model 77, the QCS9100 target, with Hexagon v73 and 8 MB of VTCM.

The table shows mean inference latency in milliseconds per image. We excluded one warm-up call per session and timed the next 10 calls. Each backend ran three sessions for YOLOX-S and one for Detic. Speedup is CPU latency divided by QNN latency, using unrounded means.

| Model | Input (H × W) | ailia SDK CPU | ailia SDK + QNN HTP | Speedup |
| --- | --- | ---: | ---: | ---: |
| [YOLOX-S](../../object_detection/yolox/) | 640 × 640 | 115.0 | 14.6 | 7.87× |
| [Detic SwinB LVIS](../../object_detection/detic/) | 600 × 800 | 2,584.5 | 1,567.6 | 1.65× |

The first QNN call averaged **0.83 s for YOLOX-S** and took **620.1 s for Detic**. The SDK built the HTP graphs on the device from the original ONNX models. Detic spent 617.1 s finalizing its largest graph. These times are excluded from the averages.

The SDK execution summaries showed one executed QNN segment for YOLOX-S (all 123 layers) and three for Detic (1,252 layers). The QNN column includes the remaining CPU work in Detic.

## Test setup

- Ubuntu 24.04.3 LTS (ARM64), Linux `6.8.0-1057-qcom`, 8 Cortex-A78C cores, Python 3.12.3 and NumPy 1.26.4.
- ailia SDK 1.7.0.0 (revision `1b28596427` on `master`) and ailia Python 1.7.0.0. The ARM64 Linux Release build used Clang 14, QAIRT 2.47 headers, `BUILD_QNN=ON`, `BUILD_NEURON_ADAPTER=ON` and `BUILD_BLAS=OFF`.
- QAIRT 2.40.0.251030 (Ubuntu package `libqnn1`), Hexagon HTP with FP16 computation. Environment 0 selected CPU and environment 1 selected `QNN-HTP_QTI_AISW`. Both used automatic thread selection. QNN used the default power settings.
- [ailia-models at 41ba936f](https://github.com/ailia-ai/ailia-models/tree/41ba936f38212b26353022c5fd74e8ed9356115d). Both backends received identical input arrays prepared with the [Genio 520 benchmark procedure](../genio520/#measurement-procedure).

For on-device compilation, place `libQnnHtp.so`, `libQnnHtpPrepare.so`, `libQnnHtpV73Stub.so` and `libQnnSystem.so` next to `libailia.so`. Include that directory in `LD_LIBRARY_PATH` and the directory containing `libQnnHtpV73Skel.so` in `ADSP_LIBRARY_PATH`. After inference, check the `SegmentList` in `Net.get_summary()` for segments marked `executed`. Selecting the QNN environment alone does not guarantee HTP execution.

## Measurement procedure

1. For YOLOX-S (`yolox_s.opt.onnx`), apply `yolox_utils.preproc` to [input.jpg](../../object_detection/yolox/input.jpg) and add a batch dimension. For Detic (`Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx`), apply `detic.preprocess` to [desk.jpg](../../object_detection/detic/desk.jpg) with a detection width of 800. Pass the original image size `[960, 1280]` as the INT64 input `im_hw`.
2. Create a fresh `ailia.Net` for each model and backend. Use the default memory mode for YOLOX-S. For Detic, use `ailia.get_memory_mode(reduce_constant=True, ignore_input_with_initializer=True, reuse_interstage=True)` on both backends.
3. Time synchronous calls with `time.perf_counter_ns()`, using `Net.run` for YOLOX-S and `Net.predict` for Detic. Count all operations in the ONNX graph, including Detic mask generation. Exclude session creation, input preprocessing, application postprocessing and rendering.

## Output checks

We paired CPU and QNN detections one-to-one in descending order of box IoU, with a minimum IoU of 0.5, then compared class labels. These checks cover only the two sample images.

- **YOLOX-S** returned 20 detections on CPU and 19 on QNN with the sample score threshold of 0.4 and NMS threshold of 0.45. All 19 matched pairs agreed on class, with mean box IoU 0.991. One person scored 0.408 on CPU and 0.397 on QNN, crossing the score threshold.
- **Detic** returned 27 detections on each backend. All 27 pairs agreed on class, with mean box IoU 0.990 and mean mask IoU 0.987.
