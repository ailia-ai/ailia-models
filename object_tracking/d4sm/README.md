# D4SM: Distractor-aware Memory for multi-object tracking with SAM 2

## Input

![Input](input.jpg)

- A video file
- The bounding boxes (or the masks) of the objects in the first frame

The sample video is the same as the one used in [FootAndBall](../../object_detection/footandball/),
which was created from the video in [ISSIA-CNR Soccer dataset](https://drive.google.com/file/d/1Pj6syLRShNQWQaunJmAZttUw2jDh8L_f/view).

## Output

A video file with the segmented objects across all frames.

- d4sm.py

![Output](output.png)

- tracking_demo.py

![Output](output_tracking.png)

## Usage

Automatically downloads the onnx and prototxt files on the first run.
It is necessary to be connected to the Internet while downloading.

### d4sm.py

Tracks the objects given in the first frame.

For the sample video,
```bash
$ python3 d4sm.py
```

If you want to specify the video, put the file path after the `--video` option.  
You can use `--savepath` option to specify the name of the output file to save.
```bash
$ python3 d4sm.py --video VIDEO_PATH --savepath SAVE_FILE_PATH
```

To provide bounding box information for the first frame,
specify a .txt file using the `--txt_path` option.
```bash
$ python3 d4sm.py --txt_path TXT_PATH
```
Note: The .txt file should contain the bounding boxes in x,y,w,h format (top-left coordinates, width, and height), one object per line.

To initialize the objects with masks instead of bounding boxes,
specify the mask images of the first frame using the `--mask_path` option (one object per file).
```bash
$ python3 d4sm.py --mask_path MASK_PATH1 MASK_PATH2 ...
```

### tracking_demo.py

Tracks every person in the video.
The persons are detected by YOLOX, and a person who appears in the middle of the video is added as a new object.
While the mask of a person is lost, the box predicted from the motion is drawn with a dashed line.

For the sample video,
```bash
$ python3 tracking_demo.py
```

If you want to specify the video, put the file path after the `--video` option.  
You can use `--savepath` option to specify the name of the output file to save.
```bash
$ python3 tracking_demo.py --video VIDEO_PATH --savepath SAVE_FILE_PATH
```

A new person is added when it is detected `--birth_confirmations` times within 6 frames (2 to 5, default is 3).  
A duplicate track contained in another one for `--duplicate_merge_seconds` seconds is merged (default is 2.0).
By adding the `--no_merge_duplicates` option, the duplicate tracks are only hidden in each frame without merging.
```bash
$ python3 tracking_demo.py --birth_confirmations 3 --duplicate_merge_seconds 2.0
```

### Model type

By adding the `--model_type` option, you can specify model type which is selected from "large", "base_plus", "small", "tiny". (default is large)
```bash
$ python3 d4sm.py --model_type large
```

## Reference

- [D4SM](https://github.com/alanlukezic/d4sm)
- [DAM4SAM](https://github.com/jovanavidenovic/DAM4SAM)

## Framework

Pytorch

## Model Format

ONNX opset=17

## Netron

[image_encoder_large.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/image_encoder_large.onnx.prototxt)  
[sam_heads_large.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/sam_heads_large.onnx.prototxt)  
[memory_encoder_large.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/memory_encoder_large.onnx.prototxt)  
[memory_attention_large.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/memory_attention_large.onnx.prototxt)  
[image_encoder_base_plus.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/image_encoder_base_plus.onnx.prototxt)  
[sam_heads_base_plus.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/sam_heads_base_plus.onnx.prototxt)  
[memory_encoder_base_plus.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/memory_encoder_base_plus.onnx.prototxt)  
[memory_attention_base_plus.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/memory_attention_base_plus.onnx.prototxt)  
[image_encoder_small.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/image_encoder_small.onnx.prototxt)  
[sam_heads_small.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/sam_heads_small.onnx.prototxt)  
[memory_encoder_small.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/memory_encoder_small.onnx.prototxt)  
[memory_attention_small.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/memory_attention_small.onnx.prototxt)  
[image_encoder_tiny.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/image_encoder_tiny.onnx.prototxt)  
[sam_heads_tiny.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/sam_heads_tiny.onnx.prototxt)  
[memory_encoder_tiny.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/memory_encoder_tiny.onnx.prototxt)  
[memory_attention_tiny.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/d4sm/memory_attention_tiny.onnx.prototxt)  
[yolox_x.opt.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/yolox/yolox_x.opt.onnx.prototxt)
