# NemotronLabs RE-USE

## Input

Audio file (`mic_test2.wav`)

- Degraded speech (noise, reverberation, bandwidth limitation, etc.)

Input audio is enhanced at its own sampling rate (8, 16, 22.05, 24, 32, 44.1 and 48 kHz are supported).

(Audio from [nvidia/NVIDIA-NemotronLabs-RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE))

## Output

Audio file (`output.wav`)

- Enhanced speech at the same sampling rate as the input

## Requirements

This model requires additional module.
```
pip3 install librosa
```

## Usage
Automatically downloads the onnx and prototxt files on the first run.
It is necessary to be connected to the Internet while downloading.

For the sample wav,
```bash
$ python3 nemotronlabs-re-use.py
```

If you want to specify the input audio, put the file path after the `--input` option.  
You can use `--savepath` option to change the name of the output file to save.
```bash
$ python3 nemotronlabs-re-use.py --input WAV_PATH --savepath SAVE_PATH
```

By default, the whole input is enhanced at once.
For long audio, you can use `--chunk` option to enhance the input chunk by chunk (chunk length in seconds).
The chunks overlap by the ratio given with `--hop_portion` (default 0.5).
```bash
$ python3 nemotronlabs-re-use.py --input WAV_PATH --chunk 5
```

You can use `--bwe` option to resample the input to the specified sampling rate before enhancement (bandwidth extension).
```bash
$ python3 nemotronlabs-re-use.py --input WAV_PATH --bwe 48000
```

## Reference

- [nvidia/NVIDIA-NemotronLabs-RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE)

## Framework

Pytorch

## Model Format

ONNX opset=17

## Netron

[nemotronlabs_re_use.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/nemotronlabs-re-use/nemotronlabs_re_use.onnx.prototxt)
