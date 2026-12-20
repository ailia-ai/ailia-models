# openpilot driving_supercombo

The driving model of openpilot. From the video of a forward-facing camera, it predicts the lane lines, the road edges, the path to drive, the lead vehicle and the speed of the own vehicle.

## Input

A video of a forward-facing camera mounted behind the windshield (20 fps).

The sample video `demo.mp4` is 20 seconds cut out from the road camera video of a driving segment used for the tests of openpilot (`fcamera.hevc`, 1928x1208, 60 seconds), and compressed.

No other sensor data (vehicle speed, steering angle, IMU, GPS, radar) is used.

## Output

A video with the following predictions drawn on the input.

- lane lines (white)
- road edges (red)
- planned path (green)
- lead vehicle

```
frame 300  14.0 ms | lane probs 0.92 0.99 0.91 0.85 | lead prob 1.00  dist 58.5 m | v_ego 118.8 km/h | action lat accel 0.09  accel 0.04 | calib rpy +0.01 +2.73 -1.03 deg  height 1.29 m
```

- `lane probs`: existence probability of the 4 lane lines (outer left, left, right, outer right)
- `lead prob`, `dist`: probability that there is a lead vehicle, and the distance to it
- `v_ego`: speed of the own vehicle estimated from the video
- `action`: desired lateral acceleration and acceleration [m/s^2]
- `calib rpy`, `height`: mounting angles (roll, pitch, yaw) and height of the camera estimated while driving

## Usage

Automatically downloads the onnx and prototxt files on the first run.
It is necessary to be connected to the Internet while downloading.

For the sample video,
```bash
$ python3 driving_supercombo.py
```

If you want to specify the input video, put the video path after the `--input` option.
```bash
$ python3 driving_supercombo.py --input VIDEO_PATH
```

You can use `--savepath` option to change the name of the output file to save.
```bash
$ python3 driving_supercombo.py --input VIDEO_PATH --savepath SAVE_VIDEO_PATH
```

The original video `fcamera.hevc` can be given as it is.
```bash
$ curl -LO https://commadataci.blob.core.windows.net/openpilotci/8494c69d3c710e81/000001d4--2648a9a404/4/fcamera.hevc
$ python3 driving_supercombo.py --input fcamera.hevc
```

By adding the `--model_type` option, you can specify model type which is selected from "standard", "big". (default is standard)
```bash
$ python3 driving_supercombo.py --model_type big
```

### Camera

The focal length is known for the resolutions of the comma devices (1928x1208, 1344x760, 1164x874).
For other cameras, specify the focal length in pixels with `--focal`, or the horizontal field of view in degrees with `--hfov`. If none is given, a horizontal field of view of 60 degrees is assumed.
```bash
$ python3 driving_supercombo.py --input VIDEO_PATH --hfov 100
```

For a right-hand drive vehicle (left-hand traffic), add the `--rhd` option.
```bash
$ python3 driving_supercombo.py --input VIDEO_PATH --hfov 100 --rhd
```

### Calibration

The mounting angles and the height of the camera are estimated while driving, from the motion of the camera predicted by the model.
Only frames driving straight faster than about 24 km/h are used. The first correction is applied after 100 such frames, and the status becomes `calibrated` after 500 more.

The estimation starts from zero angles and a height of 1.22 m. At the end of a run, the estimated values are reported in the form of options.
The sample video is too short to reach `calibrated`. The following is the report for `fcamera.hevc`:
```
calibration (calibrated): --roll -0.000062 --pitch 0.048281 --yaw -0.019842 --height 1.3172 --valid_blocks 8
```

Pass them to the next run with the same camera to start from the calibrated state.
```bash
$ python3 driving_supercombo.py --input fcamera.hevc --roll -0.000062 --pitch 0.048281 --yaw -0.019842 --height 1.3172 --valid_blocks 8
```

## Reference

- [openpilot](https://github.com/commaai/openpilot)

## Framework

Pytorch

## Model Format

ONNX opset=20

## Netron

[driving_supercombo.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/driving_supercombo/driving_supercombo.onnx.prototxt)  
[big_driving_supercombo.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/driving_supercombo/big_driving_supercombo.onnx.prototxt)
