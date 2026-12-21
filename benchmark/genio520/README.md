# MediaTek Genio 520 inference benchmarks

Mean inference latency in milliseconds for one image on a Genio 520 running Debian 13 (ARM64). Lower is better. Each result excludes the first inference and averages the next 10 calls on the same session.

| Model | Input (H × W) | ONNX Runtime CPU | ONNX Runtime + NeuroPilot | ailia SDK CPU | ailia SDK + Neuron |
| --- | --- | ---: | ---: | ---: | ---: |
| [YOLOX-S](../../object_detection/yolox/) | 640 × 640 | 638.7 | 22.2 | 450.9 | 27.5 |
| [Detic SwinB LVIS](../../object_detection/detic/) | 600 × 800 | 10,666.3 | 10,972.3 | 7,872.7 | 1,921.8 |

The accelerator columns include any operations that run on the CPU. A separate ONNX Runtime profiling run confirmed that YOLOX-S ran one fused partition on NeuroPilot and two operations on the CPU.

Detic ran three NeuroPilot partitions. With its default dynamic input shape, all operations ran on the CPU. We fixed the input dimensions for the accelerated session and kept `Gather`, `Pow` and `Resize` on the CPU. Allowing NeuroPilot to handle `Resize` reduced the detection count from 27 to 13 on `desk.jpg`. The table uses the configuration that returned 27 detections. All 27 detections matched the ONNX Runtime CPU classes after one-to-one matching by descending box IoU (minimum 0.5). Mean IoU was 0.991 for boxes and 0.994 for masks. These figures measure agreement on one image.

See also the [ailia SDK CPU and QNN results on the QCS9100 target](../qcs9100/) for the same two models.

## Test setup

- [ailia-models at 1ebf26df](https://github.com/ailia-ai/ailia-models/tree/1ebf26dfc4c0c2642db92c0e9518b7b860a4667a), Python 3.13.5, Neuron Adapter 8.2.16.
- [ONNX Runtime 1.32.0](https://pypi.org/project/onnxruntime/1.32.0/) from PyPI, with default threading and graph optimizations. The CPU run uses `CPUExecutionProvider`. The accelerated run loads [MediaTek's NeuroPilot plugin](https://gitlab.com/mediatek/aiot/rity/onnxruntime-prebuilt/-/tree/93f375c3b8febaf019aa3d3993d9ed678fdb9e41/ort_w_ep) from the v1.26.0 distribution and sets `NEURON_FLAG_USE_FP16=1`.
- ailia Python 1.7.0.0 with a Genio 520 development build of the native library (revision `7277d62459`). Environment 0 uses CPU and environment 3 uses MediaTek-Neuron.

## Measurement procedure

1. Use the same ONNX weights and sample preprocessing in both runtimes.
   - YOLOX-S uses `yolox_s.opt.onnx` and [input.jpg](../../object_detection/yolox/input.jpg). Apply `yolox_utils.preproc` and add a batch dimension.
   - Detic uses `Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx` and [desk.jpg](../../object_detection/detic/desk.jpg). Apply `detic.preprocess` and pass the original image size `[960, 1280]` as the INT64 input `im_hw`.
2. Create a session for each model and backend. Time each synchronous call with `time.perf_counter_ns()`. Use `InferenceSession.run` for ONNX Runtime, `Net.run` for ailia YOLOX-S and `Net.predict` for ailia Detic.
3. Exclude session creation, image preprocessing, application postprocessing and rendering. Operations inside the ONNX graph, including Detic mask generation, count toward latency. The sample CLI timer for Detic also includes preprocessing, so its results can differ from this table.

## ONNX Runtime configuration

Use the same PyPI runtime for both columns. For the CPU baseline, pass `providers=["CPUExecutionProvider"]` to `InferenceSession`. For NeuroPilot, put the plugin and its dependencies on the library search path and set `NEURON_EP_LIB` to the full path of `libonnxruntime_providers_neuropilot.so`. The following function creates the accelerated session for each original ONNX file.

```python
import os
import onnxruntime as ort

ort.register_execution_provider_library("neuropilot", os.environ["NEURON_EP_LIB"])
devices = [d for d in ort.get_ep_devices() if d.ep_name == "NeuroPilotExecutionProvider"]
if not devices:
    raise RuntimeError("NeuroPilot execution provider unavailable")


def create_session(model_path, *, detic=False):
    options = ort.SessionOptions()
    flags = {"NEURON_FLAG_USE_FP16": "1"}
    if detic:
        options.add_free_dimension_override_by_name("h", 600)
        options.add_free_dimension_override_by_name("w", 800)
        flags["NEURON_FLAG_FORCE_SKIP_OPS_STRING"] = "Gather,Pow,Resize"
        flags["NEURON_FLAG_MIN_GROUP_SIZE"] = "20"
    options.add_provider_for_devices(devices, flags)
    return ort.InferenceSession(model_path, sess_options=options)
```

To verify placement, enable `options.enable_profiling` in a separate session, run one inference and inspect the `provider` fields in the JSON file returned by `session.end_profiling()`. A registered provider alone does not establish that any nodes ran on it.
