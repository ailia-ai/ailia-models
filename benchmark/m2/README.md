# Apple M2 benchmark

Inference time per image for YOLOX-S and Detic with ailia SDK on Apple M2.

## Results

| Environment | env_id | YOLOX-S (ms) | Detic (ms) |
| --- | ---: | ---: | ---: |
| CPU | 0 | 78.8 | 1,552.9 |
| CPU (Apple Accelerate) | 1 | 79.2 | 949.6 |
| GPU (MPS) | 2 | 15.3 | — |

- Lower is faster.
- YOLOX-S (`yolox_s`, 640×640) covers inference only (`detector.run`).
- Detic uses the default Swin-B LVIS model (`Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx`) and the time includes pre- and post-processing (`predict`).
- Values are the average of 20 runs for YOLOX-S and 10 runs for Detic, excluding the first run.
- Detic does not produce correct results on MPS, so no value is shown. See [Detic on MPS](#detic-on-mps).

## Environment

- MacBook Air (M2, 2022, `Mac14,2`), 24 GB memory
- macOS 27.2.1
- Python 3.12.13
- ailia SDK 1.7.0 (pip `ailia==1.7.0.0`, library `1.7.0.2835`)
- ailia-models `1ebf26df`

```
Environment(id=0, type='CPU', name='CPU', backend='NONE', props=[])
Environment(id=1, type='BLAS', name='CPU-AppleAccelerate', backend='NONE', props=[])
Environment(id=2, type='GPU', name='MPSDNN-Apple M2', backend='MPS', props=['FP16'])
```

## Commands

```sh
cd object_detection/yolox
python3 yolox.py -b -bc 21 -e 0
python3 yolox.py -b -bc 21 -e 1
python3 yolox.py -b -bc 21 -e 2

cd ../detic
python3 detic.py -b -bc 11 -e 0
python3 detic.py -b -bc 11 -e 1
python3 detic.py -b -bc 11 -e 2
```

## Per-run times (ms)

The first value of each row is the excluded first run.

| Model | Environment | Times |
| --- | --- | --- |
| YOLOX-S | CPU | 120, 84, 79, 80, 79, 79, 79, 78, 79, 78, 78, 78, 78, 78, 78, 79, 78, 78, 79, 79, 78 |
| YOLOX-S | CPU (Apple Accelerate) | 111, 82, 85, 79, 80, 79, 80, 79, 79, 79, 78, 79, 78, 78, 79, 78, 78, 78, 79, 78, 78 |
| YOLOX-S | GPU (MPS) | 740, 21, 18, 16, 15, 15, 14, 15, 15, 16, 15, 16, 15, 15, 15, 14, 14, 14, 15, 14, 14 |
| Detic | CPU | 1624, 1530, 1458, 1791, 1731, 1523, 1495, 1534, 1497, 1482, 1488 |
| Detic | CPU (Apple Accelerate) | 1068, 974, 952, 948, 955, 951, 941, 949, 938, 945, 943 |
| Detic | GPU (MPS) | 2036, 1456, 1427, 1475, 1427, 1434, 1432, 1438, 1426, 1423, 1427 |

## Detic on MPS

On MPS, Detic runs but detects far fewer objects in `desk.jpg` than on the CPU.
YOLOX-S gives the same detections on all three environments.

| Model | CPU | CPU (Apple Accelerate) | GPU (MPS) |
| --- | ---: | ---: | ---: |
| Swin-B LVIS (default) | 27 | 27 | 2 |
| R50 LVIS (`-m R50_640_4x`) | 20 | — | 1 |

The number of detections is the length of the list written by `-w json`.
Using the CPU memory mode (`reuse_interstage=True`) on MPS gives the same 2 detections.
