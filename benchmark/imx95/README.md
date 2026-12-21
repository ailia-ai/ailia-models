# NXP i.MX95 inference benchmarks

Mean inference latency in milliseconds per image on an FRDM i.MX 95. Lower is faster. Each result excludes the first inference and averages the next 10 calls on the same session.

| Model | Input (H × W) | ailia SDK CPU | ailia SDK Neutron | NXP ORT CPU | NXP ORT Neutron EP |
| --- | --- | ---: | ---: | ---: | ---: |
| [YOLOX-S](../../object_detection/yolox/) | 640 × 640 | 897.0 | 896.3 | 1,114.4 | 1,117.1 |
| [Detic SwinB LVIS](../../object_detection/detic/) | 600 × 800 | 26,428.1 | 27,186.2 | 18,876.8 | 18,895.7 |

The Neutron columns show the requested backend. Both default models use floating-point operators. Neither runtime triggered Neutron mailbox interrupts on these models. Separate ORT profiles attributed all kernel events to the CPU. All four backends returned 20 detections for YOLOX-S and 27 for Detic.

## Quantized models

| Model | Input (H × W) | ailia SDK CPU | ailia SDK Neutron | NXP ORT CPU | NXP ORT Neutron EP |
| --- | --- | ---: | ---: | ---: | ---: |
| YOLOX-S INT8 | 320 × 320 | 428.2 | 108.1 | 798.2 | 807.1 |
| YOLOX-S INT8 | 640 × 640 | 1,390.1 | 357.1 | 2,651.0 | 2,650.9 |
| Detic SwinB LVIS INT8 | 600 × 800 | 11,936.5 | 8,259.3 | 11,627.7 | 9,855.0 |

- Both YOLOX-S INT8 models use MinMax calibration on all 5,000 COCO val2017 images at their respective resolutions. For 320 × 320, use the [bundled model](https://github.com/ailia-ai/ailia-sdk-nxp-demo/blob/6c05c41fff3f434c52ece5b0ee359d2cd54d5098/models/yolox_s_320_int8.onnx). For 640 × 640, run the [same converter](https://github.com/ailia-ai/ailia-sdk-nxp-demo/blob/6c05c41fff3f434c52ece5b0ee359d2cd54d5098/scripts/calibrate_yolox.py) with `size = 640` and the output box count set to `8400` instead of `2100`. All 83 convolutions use `ConvInteger`.
- Detic uses the [i.MX95 converter and calibration ranges](https://github.com/ailia-ai/ailia-sdk-nxp-demo/tree/5a949bc54852faf7b6af4c1d4c534b0a4f3bc4b6/calibration/detic). It keeps the original input size and uses dynamic activation quantization for fixed-weight matrix products. The converter calibrates 25 convolutions on all 5,000 COCO val2017 images and splits the three largest ROI projections into four parts.

At 640 × 640, ailia Neutron ran INT8 YOLOX-S **2.51× faster** than FP32 (896.3 → 357.1 ms). All four backends returned 21 detections for INT8 versus 20 for FP32 on the sample image. At 320 × 320, all four returned seven detections for INT8.

Both INT8 YOLOX-S resolutions triggered Neutron mailbox interrupts with ailia. NXP ORT profiles assigned some operations to the Neutron EP at both resolutions, but mailbox interrupt counts did not increase.

For quantized Detic, both Neutron backends triggered mailbox interrupts. All four backends returned 27 detections on every timed run. Compared with the original FP32 model on NXP ORT CPU, ailia Neutron labeled one monitor as a TV. The 26 class-matched detections with box IoU ≥ 0.5 had a mean mask IoU of 98.64%.

## Test setup

- FRDM i.MX 95, six Cortex-A55 cores, 8 GB RAM, NXP i.MX Distro 6.18-wrynose, Linux 6.18.20.
- [ailia-models at 1ebf26df](https://github.com/ailia-ai/ailia-models/tree/1ebf26dfc4c0c2642db92c0e9518b7b860a4667a), Python 3.14.4.
- [ailia SDK 1.7 for NXP](https://github.com/ailia-ai/ailia-sdk-nxp-demo/tree/6c05c41fff3f434c52ece5b0ee359d2cd54d5098/sdk) (`c8e3d217e`). CPU uses `env_id=0` and Neutron uses `env_id=3`.
- NXP ONNX Runtime 1.24.3 from the BSP. CPU uses `CPUExecutionProvider`. Neutron uses `NeutronExecutionProvider` with CPU fallback and `NEUTRON_CMA_512SLOTS=1`.

## Measurement procedure

1. Prepare inputs once using the sample preprocessing from ailia-models.
   - YOLOX-S uses `yolox_s.opt.onnx` and [input.jpg](../../object_detection/yolox/input.jpg). Apply `yolox_utils.preproc` at the listed resolution and add a batch dimension.
   - Detic uses `Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx` and [desk.jpg](../../object_detection/detic/desk.jpg). Apply `detic.preprocess` and pass the original image size `[960, 1280]` as the INT64 input `im_hw`.
2. Use a separate session per model and backend with six CPU threads and profiling disabled. For the default Detic model, use the memory settings from `detic.py`. For quantized Detic, use ailia memory mode 11 on both backends. Set ORT intra-op threads to six and inter-op threads to one.
3. Time synchronous calls with `time.perf_counter_ns()`. Use ailia `Net.run` for YOLOX-S and quantized Detic, and `Net.predict` for the default Detic model. Use ORT `InferenceSession.run` for all models.
4. Exclude session creation, image preprocessing, application postprocessing and rendering. Operations inside the ONNX graph, including Detic mask generation, count toward latency.

## Per-run times (ms)

| Model | Environment | Times |
| --- | --- | --- |
| YOLOX-S | ailia SDK CPU | 901.5, 901.9, 893.2, 895.3, 908.1, 896.4, 893.9, 893.1, 892.4, 893.8 |
| YOLOX-S | ailia SDK Neutron | 899.6, 896.9, 892.9, 893.9, 893.1, 899.6, 899.2, 897.8, 894.9, 895.3 |
| YOLOX-S | NXP ORT CPU | 1126.1, 1117.3, 1112.0, 1111.5, 1113.0, 1111.5, 1113.5, 1112.3, 1116.2, 1110.7 |
| YOLOX-S | NXP ORT Neutron EP | 1152.5, 1118.3, 1111.1, 1110.7, 1111.2, 1121.6, 1111.3, 1109.7, 1110.2, 1114.3 |
| Detic SwinB LVIS | ailia SDK CPU | 26494.3, 26470.7, 26432.6, 26388.0, 26388.3, 26408.2, 26435.6, 26412.2, 26418.3, 26432.8 |
| Detic SwinB LVIS | ailia SDK Neutron | 27284.8, 27284.0, 27231.8, 27158.5, 27215.4, 27094.0, 27203.3, 27130.5, 27164.8, 27094.9 |
| Detic SwinB LVIS | NXP ORT CPU | 18911.9, 18844.5, 18846.2, 18884.4, 18838.6, 18917.1, 18829.7, 18917.1, 18905.1, 18873.2 |
| Detic SwinB LVIS | NXP ORT Neutron EP | 18892.5, 18907.3, 18895.3, 18892.2, 18935.3, 18857.0, 18862.2, 18862.2, 18901.3, 18952.0 |
| YOLOX-S INT8 (320 × 320) | ailia SDK CPU | 433.8, 424.6, 440.0, 423.6, 425.1, 426.0, 429.4, 423.9, 430.3, 425.5 |
| YOLOX-S INT8 (320 × 320) | ailia SDK Neutron | 108.6, 107.4, 108.3, 109.2, 108.6, 107.1, 106.8, 107.5, 108.0, 109.4 |
| YOLOX-S INT8 (320 × 320) | NXP ORT CPU | 836.0, 795.3, 794.3, 793.5, 793.7, 794.0, 793.6, 793.4, 795.5, 792.7 |
| YOLOX-S INT8 (320 × 320) | NXP ORT Neutron EP | 807.3, 806.3, 807.2, 806.2, 806.1, 810.0, 808.3, 806.6, 806.8, 806.7 |
| YOLOX-S INT8 (640 × 640) | ailia SDK CPU | 1426.4, 1396.1, 1372.8, 1390.0, 1389.7, 1375.2, 1373.7, 1377.4, 1389.2, 1410.6 |
| YOLOX-S INT8 (640 × 640) | ailia SDK Neutron | 357.1, 356.1, 359.1, 358.3, 356.8, 354.8, 359.1, 357.3, 356.1, 356.5 |
| YOLOX-S INT8 (640 × 640) | NXP ORT CPU | 2659.3, 2648.2, 2648.3, 2647.9, 2652.6, 2649.3, 2650.2, 2650.4, 2652.7, 2650.7 |
| YOLOX-S INT8 (640 × 640) | NXP ORT Neutron EP | 2658.8, 2667.7, 2672.7, 2652.7, 2647.6, 2672.8, 2639.8, 2632.4, 2632.0, 2632.8 |
| Detic SwinB LVIS INT8 | ailia SDK CPU | 11983.7, 11941.4, 11960.0, 11882.3, 11951.2, 11970.7, 11948.2, 11912.8, 11889.2, 11925.3 |
| Detic SwinB LVIS INT8 | ailia SDK Neutron | 8308.8, 8284.4, 8283.7, 8224.8, 8291.4, 8224.8, 8267.2, 8229.0, 8277.4, 8201.4 |
| Detic SwinB LVIS INT8 | NXP ORT CPU | 11703.8, 11630.6, 11636.4, 11616.1, 11608.8, 11657.3, 11610.3, 11602.0, 11605.8, 11606.3 |
| Detic SwinB LVIS INT8 | NXP ORT Neutron EP | 9936.1, 9872.0, 9842.3, 9836.7, 9844.6, 9855.6, 9825.6, 9856.1, 9835.4, 9845.4 |
