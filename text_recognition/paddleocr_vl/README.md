# PaddleOCR-VL

PaddleOCR-VL-1.8 is a compact vision-language model (0.9B) for document parsing.
It recognizes text, tables, formulas, charts and seals in an image, and can also locate text lines.

## Input

![Input](demo.png)

(Image from https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/paddle_general_ocr_001.png)

## Output

- Recognized text (`--task ocr`)

  ```
  绿洲仕格维花园公寓
  楼栋 A 座
  访客登记
  2026-09-07
  ```

- Text with its location (`--task spotting`)

  Each line is followed by the four corners (x, y) of the text, normalized to 0-1000.

  ```
  绿洲仕格维花园公寓<|LOC_83|><|LOC_104|><|LOC_479|><|LOC_104|><|LOC_479|><|LOC_167|><|LOC_83|><|LOC_167|>
  楼栋A座<|LOC_83|><|LOC_205|><|LOC_230|><|LOC_205|><|LOC_230|><|LOC_253|><|LOC_83|><|LOC_253|>
  访客登记<|LOC_85|><|LOC_306|><|LOC_222|><|LOC_306|><|LOC_222|><|LOC_352|><|LOC_85|><|LOC_352|>
  2026-09-07<|LOC_83|><|LOC_409|><|LOC_260|><|LOC_409|><|LOC_260|><|LOC_450|><|LOC_83|><|LOC_450|>
  ```

  ![Output](output.png)

## Usage

Automatically downloads the onnx and prototxt files on the first run.
It is necessary to be connected to the Internet while downloading.

For the sample image,
```bash
$ python3 paddleocr_vl.py
```

If you want to specify the input image, put the image path after the `--input` option.
```bash
$ python3 paddleocr_vl.py --input IMAGE_PATH
```

Use the `--task` option to select what to recognize. The default is `ocr`.
```bash
$ python3 paddleocr_vl.py --input IMAGE_PATH --task table
```

| Task | Target | Output |
|:---|:---|:---|
| `ocr` | Text | Text |
| `table` | Table | Cells separated by tokens such as `<fcel>` (cell) and `<nl>` (end of row) |
| `formula` | Formula | LaTeX |
| `chart` | Chart | Table of the plotted values |
| `spotting` | Text lines and their locations | Text with coordinates, and an image with the boxes drawn |
| `seal` | Seal | Text |

The input image is recognized as a single element. For a page that mixes text, tables and figures, crop each region beforehand.

With `--task spotting`, you can use the `--savepath` option to change the name of the output file to save.
```bash
$ python3 paddleocr_vl.py --input IMAGE_PATH --task spotting --savepath SAVE_IMAGE_PATH
```

If the output is cut off, increase the maximum number of generated tokens with the `--max_new_tokens` option. The default is 512.
```bash
$ python3 paddleocr_vl.py --input IMAGE_PATH --max_new_tokens 1024
```

## Reference

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [Hugging Face - PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8)

## Framework

Pytorch

## Model Format

ONNX opset=17

## Netron

[paddleocr-vl-1.8_vision_encoder.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/paddleocr_vl/paddleocr-vl-1.8_vision_encoder.onnx.prototxt)  
[paddleocr-vl-1.8_language_model.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/paddleocr_vl/paddleocr-vl-1.8_language_model.onnx.prototxt)  
