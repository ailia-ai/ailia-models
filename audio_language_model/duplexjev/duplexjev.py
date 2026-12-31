import hashlib
import json
import random
import sys
import time
from logging import getLogger
from math import gcd

import ailia
import ailia.audio
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# Disable TF32 so that MatMul on CUDA is computed in full FP32 precision.
# import os
# os.environ["NVIDIA_TF32_OVERRIDE"] = "0"


# import original modules
sys.path.append("../../util")
from arg_utils import get_base_parser, update_parser  # noqa
from math_utils import softmax  # noqa
from model_utils import check_and_download_file, check_and_download_models  # noqa

logger = getLogger(__name__)

# ======================
# Parameters
# ======================

WEIGHT_ENC_PATH = "duplexjev-4b-para_audio_encoder.onnx"
MODEL_ENC_PATH = "duplexjev-4b-para_audio_encoder.onnx.prototxt"
WEIGHT_LM_PATH = "duplexjev-4b-para_language_model.onnx"
MODEL_LM_PATH = "duplexjev-4b-para_language_model.onnx.prototxt"
PB_LM_PATH = "duplexjev-4b-para_language_model_weights.pb"
EMBED_PATH = "duplexjev-4b-para_embed_tokens.npy"
REMOTE_PATH = "https://storage.googleapis.com/ailia-models/duplexjev/"

AUDIO_PATH = "demo.wav"
QUESTIONS_PATHS = {"en": "questions_en.json", "zh": "questions_zh.json"}

TOKENIZER_PATH = "./tokenizer/"

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 128
MAX_FRAMES = 3000
SAMPLES_PER_TOKEN = HOP_LENGTH * 16

NUM_LAYERS = 36
NUM_KV_HEADS = 8
HEAD_DIM = 128

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MAX_ASSISTANT_CHARS = 300

PROMPTS = {
    "en": {
        "assistant": 'The assistant had just said: "{}"',
        "user": "The user said: ",
        "question": "Question: {}",
        "options": "Options:",
        "instruction": "Answer with only the letter of the correct option.",
    },
    "zh": {
        "assistant": "助手刚才说的是：“{}”",
        "user": "用户说：",
        "question": "问题：{}",
        "options": "选项：",
        "instruction": "请只回答正确选项的字母。",
    },
}
CHAT_START = "<|im_start|>user\n"
CHAT_END = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

COPY_BLOB_DATA = True

# ======================
# Argument Parser Config
# ======================

parser = get_base_parser("DuplexJev", AUDIO_PATH, None, input_ftype="audio")
parser.add_argument(
    "--lang",
    default="en",
    choices=PROMPTS,
    help="language of the questions. Ask in the language of the audio",
)
parser.add_argument(
    "--assistant_said",
    default=None,
    help="what the assistant said just before the user, as context for turn detection",
)
parser.add_argument(
    "--questions",
    metavar="JSON",
    default=None,
    help='JSON file with a list of {"id", "text", "options"} to ask instead of the default questions',
)
parser.add_argument(
    "--probs",
    action="store_true",
    help="print the probabilities of all options for every question",
)
parser.add_argument(
    "--disable_ailia_tokenizer",
    action="store_true",
    help="use transformers tokenizer instead of ailia tokenizer",
)
parser.add_argument(
    "--onnx",
    action="store_true",
    help="execute onnxruntime version.",
)
args = update_parser(parser)


# ======================
# Secondary Functions
# ======================


def load_audio(path):
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        g = gcd(sample_rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, sample_rate // g)
    return audio.astype(np.float32)


def preprocess(audio):
    """
    Returns
      input_features : [1, 128, frames]
    """
    # The end is padded with silence so that the last audio token is complete.
    audio = np.pad(audio, (0, -len(audio) % SAMPLES_PER_TOKEN))

    mel = ailia.audio.mel_spectrogram(
        audio,
        sample_rate=SAMPLE_RATE,
        fft_n=N_FFT,
        hop_n=HOP_LENGTH,
        win_n=N_FFT,
        win_type="hann",
        center_mode=1,
        power=2.0,
        f_max=SAMPLE_RATE / 2,
        mel_n=N_MELS,
    )
    log_mel = np.log10(np.maximum(mel[:, :-1], 1e-10))
    log_mel = np.maximum(log_mel, log_mel.max() - 8.0)
    return ((log_mel + 4.0) / 4.0)[None].astype(np.float32)


def option_order(question):
    """
    The options are shuffled so that no option is tied to a fixed letter. The order
    is seeded by the question itself, so the same question gives the same prompt.
    """
    key = "\x1f".join([question["id"], "\x1e".join(question["options"]), "0"])
    digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
    order = list(range(len(question["options"])))
    random.Random(int.from_bytes(digest, "big")).shuffle(order)
    return order


def format_question(question, order, lang):
    prompt = PROMPTS[lang]
    lines = [prompt["question"].format(question["text"]), "", prompt["options"]]
    lines += [f"{LETTERS[i]}. {question['options'][j]}" for i, j in enumerate(order)]
    lines += ["", prompt["instruction"]]
    return "\n".join(lines)


def causal_mask(length):
    return np.triu(
        np.full((length, length), np.finfo(np.float32).min, dtype=np.float32), 1
    )


def print_answers(answers):
    rows = [("question", "answer", "confidence")]
    for question, probs in answers:
        best = int(np.argmax(probs))
        rows.append((question["id"], question["options"][best], f"{probs[best]:.4f}"))
    width = max(len(row[0]) for row in rows)
    for name, answer, confidence in rows:
        print(f"{name:{width}}  {confidence:10}  {answer}")


def print_probs(answers):
    for question, probs in answers:
        best = int(np.argmax(probs))
        print(question["id"])
        for i, (option, prob) in enumerate(zip(question["options"], probs)):
            print(f"{'*' if i == best else ' '} {prob:.4f}  {option}")


# ======================
# Main functions
# ======================


def encode_audio(models, input_features):
    """The encoder takes up to 30 seconds, so longer audio is encoded in pieces."""
    net = models["audio_encoder"]
    embeds = []
    for start in range(0, input_features.shape[2], MAX_FRAMES):
        chunk = input_features[:, :, start : start + MAX_FRAMES]
        if not args.onnx:
            output = net.predict([chunk])
        else:
            output = net.run(None, {"input_features": chunk})
        audio_embeds = output[0]
        embeds.append(audio_embeds[0])
    return np.concatenate(embeds)


def kv_names(prefix):
    return [
        f"{prefix}.{i}.{kind}" for i in range(NUM_LAYERS) for kind in ("key", "value")
    ]


def forward(models, inputs_embeds, attention_mask, position_ids, logits_index, past):
    """past is None when the KV cache of the previous call is kept inside the ailia network."""
    net = models["language_model"]
    past_names, present_names = kv_names("past_key_values"), kv_names("present")
    feed = {
        "inputs_embeds": inputs_embeds[None],
        "attention_mask": attention_mask[None, None],
        "position_ids": np.array(position_ids, dtype=np.int64)[None],
        "logits_index": np.array(logits_index, dtype=np.int64),
    }

    if args.onnx:
        logits, *present = net.run(None, {**feed, **dict(zip(past_names, past))})
        return logits[0], present

    if past is not None:
        logits, *present = net.predict([*feed.values(), *past])
        return logits[0], None if COPY_BLOB_DATA else present

    present_shapes = [
        net.get_blob_shape(net.find_blob_index_by_name(name)) for name in present_names
    ]
    for name, data in feed.items():
        net.set_input_blob_data(data, net.find_blob_index_by_name(name))
    for past_name, present_name, shape in zip(
        past_names, present_names, present_shapes
    ):
        net.set_input_blob_shape(shape, net.find_blob_index_by_name(past_name))
        net.copy_blob_data(past_name, present_name)
    net.update()
    logits = net.get_blob_data(net.find_blob_index_by_name("logits"))
    return logits[0], None


def predict(models, audio, questions):
    """
    The answer to a question is the probability of each option letter as the next
    token, so nothing is generated. The audio is processed once and all questions
    are then answered together in a second pass.

    Returns
      answers : list of (question, probabilities in the order of its options)
    """
    tokenizer = models["tokenizer"]
    embed_tokens = models["embed_tokens"]

    def encode(text):
        return list(tokenizer.encode(text, add_special_tokens=False))

    start = time.perf_counter()
    audio_embeds = encode_audio(models, preprocess(audio))
    if args.benchmark:
        logger.info(
            f"\taudio encoder time {(time.perf_counter() - start) * 1000:.0f} ms"
        )

    # First pass: chat header, context and audio
    prompt = PROMPTS[args.lang]
    header = CHAT_START
    if args.assistant_said:
        said = " ".join(args.assistant_said.split())[-MAX_ASSISTANT_CHARS:]
        header += prompt["assistant"].format(said) + "\n\n"
    inputs_embeds = np.concatenate(
        [
            embed_tokens[encode(header + prompt["user"])],
            audio_embeds,
            embed_tokens[encode("\n\n")],
        ]
    )
    prefix_len = len(inputs_embeds)
    past = [
        np.zeros((1, NUM_KV_HEADS, 0, HEAD_DIM), dtype=np.float32)
        for _ in range(NUM_LAYERS * 2)
    ]
    start = time.perf_counter()
    _, past = forward(
        models,
        inputs_embeds,
        causal_mask(prefix_len),
        range(prefix_len),
        [prefix_len - 1],
        past,
    )
    if args.benchmark:
        logger.info(f"\tprefix time {(time.perf_counter() - start) * 1000:.0f} ms")

    # Second pass: all questions in one row. Each question sees the first pass and
    # itself but not the other questions, and its positions restart after the prefix.
    orders = [option_order(question) for question in questions]
    question_ids = [
        encode(format_question(question, order, args.lang) + CHAT_END)
        for question, order in zip(questions, orders)
    ]
    ends = np.cumsum([len(ids) for ids in question_ids])
    attention_mask = np.full(
        (ends[-1], prefix_len + ends[-1]), np.finfo(np.float32).min, dtype=np.float32
    )
    attention_mask[:, :prefix_len] = 0
    position_ids = []
    for ids, end in zip(question_ids, ends):
        begin = end - len(ids)
        attention_mask[begin:end, prefix_len + begin : prefix_len + end] = causal_mask(
            len(ids)
        )
        position_ids.extend(range(prefix_len, prefix_len + len(ids)))

    start = time.perf_counter()
    logits, _ = forward(
        models,
        embed_tokens[np.concatenate(question_ids)],
        attention_mask,
        position_ids,
        ends - 1,
        past,
    )
    if args.benchmark:
        logger.info(f"\tquestions time {(time.perf_counter() - start) * 1000:.0f} ms")

    letter_ids = [encode(letter)[0] for letter in LETTERS]
    answers = []
    for question, order, question_logits in zip(questions, orders, logits):
        probs = np.zeros(len(order))
        probs[order] = softmax(question_logits[letter_ids[: len(order)]])
        answers.append((question, probs))
    return answers


def recognize_from_audio(models):
    with open(args.questions or QUESTIONS_PATHS[args.lang], encoding="utf-8") as f:
        questions = json.load(f)

    for audio_path in args.input:
        logger.info(audio_path)
        audio = load_audio(audio_path)

        logger.info("Start inference...")
        if args.benchmark:
            logger.info("BENCHMARK mode")
            total_time_estimation = 0
            for i in range(args.benchmark_count):
                start = int(round(time.time() * 1000))
                answers = predict(models, audio, questions)
                end = int(round(time.time() * 1000))
                estimation_time = end - start
                logger.info(f"\tailia processing estimation time {estimation_time} ms")
                if i != 0:
                    total_time_estimation += estimation_time
            logger.info(
                f"\taverage time estimation {total_time_estimation / (args.benchmark_count - 1)} ms"
            )
        else:
            answers = predict(models, audio, questions)

        if args.probs:
            print_probs(answers)
        else:
            print_answers(answers)

    logger.info("Script finished successfully.")


def main():
    check_and_download_models(WEIGHT_ENC_PATH, MODEL_ENC_PATH, REMOTE_PATH)
    check_and_download_models(WEIGHT_LM_PATH, MODEL_LM_PATH, REMOTE_PATH)
    check_and_download_file(PB_LM_PATH, REMOTE_PATH)
    check_and_download_file(EMBED_PATH, REMOTE_PATH)

    if not args.onnx:
        memory_mode = ailia.get_memory_mode(
            reduce_constant=True,
            ignore_input_with_initializer=True,
            reduce_interstage=True,
            reuse_interstage=False,
        )
        audio_encoder = ailia.Net(
            MODEL_ENC_PATH,
            WEIGHT_ENC_PATH,
            env_id=args.env_id,
            memory_mode=memory_mode,
        )
        language_model = ailia.Net(
            MODEL_LM_PATH, WEIGHT_LM_PATH, env_id=args.env_id, memory_mode=memory_mode
        )
    else:
        import onnxruntime

        cuda = 0 < ailia.get_gpu_environment_id()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if cuda
            else ["CPUExecutionProvider"]
        )
        audio_encoder = onnxruntime.InferenceSession(
            WEIGHT_ENC_PATH, providers=providers
        )
        language_model = onnxruntime.InferenceSession(
            WEIGHT_LM_PATH, providers=providers
        )

    if args.disable_ailia_tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    else:
        from ailia_tokenizer import Qwen2Tokenizer

        tokenizer = Qwen2Tokenizer.from_pretrained(TOKENIZER_PATH)

    models = {
        "audio_encoder": audio_encoder,
        "language_model": language_model,
        "embed_tokens": np.load(EMBED_PATH, mmap_mode="r"),
        "tokenizer": tokenizer,
    }

    recognize_from_audio(models)


if __name__ == "__main__":
    main()
