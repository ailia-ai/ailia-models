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
| Detic SwinB LVIS INT8 MatMul | 600 × 800 | 12,687.2 | 11,004.4 | 13,098.4 | — |

- YOLOX-S uses the [COCO-calibrated INT8 model](https://github.com/ailia-ai/ailia-sdk-nxp-demo/blob/6c05c41fff3f434c52ece5b0ee359d2cd54d5098/models/yolox_s_320_int8.onnx). Its 320 × 320 input has one quarter of the pixels of the default model. The change in latency reflects both resolution and quantization.
- Detic keeps the original resolution. ONNX Runtime 1.23.2 `quantize_dynamic` with `op_types_to_quantize=["MatMul"]`, `weight_type=QuantType.QInt8` and `per_channel=True` produced 114 `MatMulInteger` nodes. The all-zero weight zero points were stored as INT8 scalars for ailia compatibility.

Both quantized models triggered Neutron mailbox interrupts with ailia Neutron. For YOLOX-S, the NXP ORT profile assigned some operations to the Neutron EP, but the mailbox interrupt count did not change. All backends returned seven detections for YOLOX-S at 320 × 320.

For quantized Detic, ailia Neutron returned 26 detections and both CPU backends returned 27. Detection counts alone do not establish accuracy. NXP ORT with the Neutron EP failed on the first inference at `Reshape_2413` (input shape `[1, 49, 384]`, requested shape `[638, 49, 3, 4, 32]`), so no time is reported.

## Test setup

- FRDM i.MX 95, six Cortex-A55 cores, 8 GB RAM, NXP i.MX Distro 6.18-wrynose, Linux 6.18.20.
- [ailia-models at 1ebf26df](https://github.com/ailia-ai/ailia-models/tree/1ebf26dfc4c0c2642db92c0e9518b7b860a4667a), Python 3.14.4.
- [ailia SDK 1.7 for NXP](https://github.com/ailia-ai/ailia-sdk-nxp-demo/tree/6c05c41fff3f434c52ece5b0ee359d2cd54d5098/sdk) (`c8e3d217e`). CPU uses `env_id=0` and Neutron uses `env_id=3`.
- NXP ONNX Runtime 1.24.3 from the BSP. CPU uses `CPUExecutionProvider`. Neutron uses `NeutronExecutionProvider` with CPU fallback and `NEUTRON_CMA_512SLOTS=1`.

## Measurement procedure

1. Prepare inputs once using the sample preprocessing from ailia-models.
   - YOLOX-S uses `yolox_s.opt.onnx` and [input.jpg](../../object_detection/yolox/input.jpg). Apply `yolox_utils.preproc` at the listed resolution and add a batch dimension.
   - Detic uses `Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx` and [desk.jpg](../../object_detection/detic/desk.jpg). Apply `detic.preprocess` and pass the original image size `[960, 1280]` as the INT64 input `im_hw`.
2. Use a separate session per model and backend with six CPU threads and profiling disabled. For Detic, use the memory settings from `detic.py`. Set ORT intra-op threads to six and inter-op threads to one.
3. Time synchronous calls with `time.perf_counter_ns()`. Use ailia `Net.run` for YOLOX-S, `Net.predict` for Detic and ORT `InferenceSession.run` for both models.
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
| YOLOX-S INT8 | ailia SDK CPU | 433.8, 424.6, 440.0, 423.6, 425.1, 426.0, 429.4, 423.9, 430.3, 425.5 |
| YOLOX-S INT8 | ailia SDK Neutron | 108.6, 107.4, 108.3, 109.2, 108.6, 107.1, 106.8, 107.5, 108.0, 109.4 |
| YOLOX-S INT8 | NXP ORT CPU | 836.0, 795.3, 794.3, 793.5, 793.7, 794.0, 793.6, 793.4, 795.5, 792.7 |
| YOLOX-S INT8 | NXP ORT Neutron EP | 807.3, 806.3, 807.2, 806.2, 806.1, 810.0, 808.3, 806.6, 806.8, 806.7 |
| Detic SwinB LVIS INT8 MatMul | ailia SDK CPU | 12837.0, 12612.7, 12631.7, 12608.5, 12632.8, 12646.6, 12824.9, 12687.0, 12708.4, 12682.2 |
| Detic SwinB LVIS INT8 MatMul | ailia SDK Neutron | 10833.6, 11045.4, 11156.0, 11059.3, 11076.5, 10897.3, 11014.0, 11006.7, 11040.3, 10914.8 |
| Detic SwinB LVIS INT8 MatMul | NXP ORT CPU | 13071.3, 13018.0, 13210.9, 13095.7, 13088.2, 13032.0, 13115.7, 13116.1, 13129.5, 13106.2 |
