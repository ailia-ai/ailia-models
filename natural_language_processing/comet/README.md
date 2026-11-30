# COMET

## Input

Triplets of a source sentence (`src`), a machine translation (`mt`) and a reference translation (`ref`) (`data.json`)
```json
[
    {
        "src": "The fire could be controlled.",
        "mt": "火災は制御することができた。",
        "ref": "火災を抑えることができた。"
    },
    {
        "src": "Schools and kindergartens were opened.",
        "mt": "学校や幼稚園が開校された。",
        "ref": "学校と幼稚園が開かれた。"
    }
]
```

## Output

The translation quality score of each triplet and their average (system score).
The score ranges from 0 to 1, where 1 means a perfect translation.
```
[1] (0.951275)
- src: The fire could be controlled.
- mt : 火災は制御することができた。
- ref: 火災を抑えることができた。

[2] (0.975013)
- src: Schools and kindergartens were opened.
- mt : 学校や幼稚園が開校された。
- ref: 学校と幼稚園が開かれた。

system score: 0.963144
```

## Usage

Automatically downloads the onnx and prototxt files on the first run.
It is necessary to be connected to the Internet while downloading.

For the sample data,
```bash
$ python3 comet.py
```

If you want to specify the input data, put the JSON file path after the `-i` option.
The file is a list of objects with the `src`, `mt` and `ref` keys.
```bash
$ python3 comet.py -i FILE_PATH
```

If you want to evaluate a single translation, use the `--src`, `--mt` and `--ref` options.
```bash
$ python3 comet.py --src "Dem Feuer konnte Einhalt geboten werden" --mt "The fire could be stopped" --ref "They were able to control the fire."
```

## Reference

- [COMET](https://github.com/Unbabel/COMET)
- [Hugging Face - Unbabel/wmt22-comet-da](https://huggingface.co/Unbabel/wmt22-comet-da)

## Framework

Pytorch

## Model Format

ONNX opset=17

## Netron

[wmt22-comet-da.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/comet/wmt22-comet-da.onnx.prototxt)
