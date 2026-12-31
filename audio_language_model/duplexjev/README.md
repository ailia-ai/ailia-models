# DuplexJev

## Input

- Audio file

  demo.wav ("Could you turn the air conditioning down a little and, um —")

  (Audio from https://github.com/adventists-ai/duplexjev/blob/main/docs/audio/ex3.wav)

- Multiple-choice questions about the audio

  10 default questions such as turn state, emotion and gender

## Output

The answer to each question and its confidence. `turn` tells whether the user has finished speaking, and can be used for turn detection.

```
question  confidence  answer
turn      0.9862      not finished, still talking
reply     0.9850      keep listening
barge_in  0.5518      no
intent    0.9907      making a request
emotion   0.9696      neutral
gender    0.6743      male
language  0.9926      English
human     0.8129      no
sound     0.5531      breathing
style     0.9853      a normal speaking voice
```

## Requirements

This model requires additional module.

```
pip3 install soundfile
```

## Usage
Automatically downloads the onnx and prototxt files on the first run.
It is necessary to be connected to the Internet while downloading.

For the sample wav,
```bash
$ python3 duplexjev.py
```

If you want to specify the audio, put the file path after the `--input` option.
```bash
$ python3 duplexjev.py --input AUDIO_FILE
```

The questions are asked in English by default. For Chinese speech, use the `--lang` option to ask in Chinese.
```bash
$ python3 duplexjev.py --input AUDIO_FILE --lang zh
```

Use the `--assistant_said` option to give what the assistant said just before the user spoke. It is not a question to the model, but context that helps turn detection. The model still answers the same questions about the audio.
```bash
$ python3 duplexjev.py --assistant_said "Hi, how can I help you?"
```

The default questions are in `questions_en.json` and `questions_zh.json`. If you want to ask your own questions, put a JSON file in the same format after the `--questions` option.
```bash
$ python3 duplexjev.py --input AUDIO_FILE --questions questions.json
```

Each question has 2 to 26 options.
```json
[
  {
    "id": "topic",
    "text": "What does the user want?",
    "options": ["climate", "media", "navigation", "phone", "chit-chat"]
  }
]
```

Use the `--probs` option to print the probabilities of all options for every question. `*` marks the answer.
```bash
$ python3 duplexjev.py --probs
```

```
turn
  0.0100  finished, the assistant can reply
* 0.9862  not finished, still talking
  0.0010  just a backchannel, not taking the turn
  0.0029  hesitating or asking to wait
reply
  0.0136  reply now
* 0.9850  keep listening
  0.0014  give a short acknowledgement
...
```

## License

The model weights are licensed under [CC BY-NC 4.0](https://huggingface.co/adventists-ai/DuplexJev-4B-Para#license) and are for non-commercial use only. See [LICENSE](LICENSE).

The original code is licensed under Apache-2.0. See [LICENSE_CODE](LICENSE_CODE).

## Reference

- [DuplexJev](https://github.com/adventists-ai/duplexjev)
- [Hugging Face - adventists-ai/DuplexJev-4B-Para](https://huggingface.co/adventists-ai/DuplexJev-4B-Para)

## Framework

Pytorch

## Model Format

ONNX opset=17

## Netron

[duplexjev-4b-para_audio_encoder.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/duplexjev/duplexjev-4b-para_audio_encoder.onnx.prototxt)  
[duplexjev-4b-para_language_model.onnx.prototxt](https://netron.app/?url=https://storage.googleapis.com/ailia-models/duplexjev/duplexjev-4b-para_language_model.onnx.prototxt)
