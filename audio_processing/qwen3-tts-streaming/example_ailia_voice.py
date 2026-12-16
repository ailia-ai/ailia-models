# pip3 install ailia_voice
# Qwen3-TTS requires ailia AI Voice 1.6.0 or later, ailia SDK 1.7.0 or later and ailia Tokenizer 1.7.0 or later.
# pip3 install -U ailia ailia_tokenizer

import ailia_voice

import os, sys, platform
if (platform.system(), platform.machine().lower()) in {('Windows', 'arm64'), ('Windows', 'aarch64')}:
	sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'util', 'woa'))
	import woa_librosa

import librosa
import numpy
import soundfile

import urllib.request

streaming = False # True: 少しずつ届くテキストを、届いた分から音声にする

# Load reference audio
ref_text = "かしこまりました。"
ref_file_path = "reference.wav"
if not os.path.exists(ref_file_path):
	urllib.request.urlretrieve(
		"https://raw.githubusercontent.com/ailia-ai/ailia-models/master/audio_processing/qwen3-tts-streaming/reference.wav",
		"reference.wav"
	)
audio_waveform, sampling_rate = librosa.load(ref_file_path, mono=True)

# Initialize (models are downloaded to ./models/qwen3-tts-streaming/ on first run)
voice = ailia_voice.Qwen3TTS()
voice.initialize_model(model_path = "./models/")
#voice.initialize_model(model_path = "./models/", coreml = True) # macOS 15 以降で Neural Engine を使用 (初回は Core ML のコンパイルに 1 分程度かかります)

# Qwen3-TTS does not use G2P, so the reference text and the input text are given as they are
voice.set_reference_audio(ref_text, audio_waveform, sampling_rate)

text = "こんにちは。今日はいい天気ですね。"
language = "ja" # "auto", "zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"

if not streaming:
	# Infer
	buf, sampling_rate = voice.synthesize_voice(text, language)
	#buf, sampling_rate = voice.synthesize_voice("Hello world.", "en")
else:
	# Streaming: push the text as it arrives (for example, an LLM output), and compute the audio each time
	chunks = []
	voice.streaming_start(language)
	for delta in ["こんにちは。", "今日は", "いい天気", "ですね。"]:
		voice.streaming_push_text(delta)
		while True:
			pcm, sampling_rate, more = voice.streaming_compute() # up to 0.64 s of audio per call
			chunks.append(pcm) # play pcm here for real-time output
			if not more:
				break
	voice.streaming_flush() # once, at the end of the text
	while True:
		pcm, sampling_rate, more = voice.streaming_compute()
		chunks.append(pcm)
		if not more:
			break
	voice.streaming_end()
	buf = numpy.concatenate(chunks)

# Save result
soundfile.write("output.wav", buf, sampling_rate)
