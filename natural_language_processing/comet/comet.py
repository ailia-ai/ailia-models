import json
import sys
import time
from logging import getLogger

import ailia
import numpy as np

# import original modules
sys.path.append("../../util")
from arg_utils import get_base_parser, update_parser  # noqa
from model_utils import check_and_download_file, check_and_download_models  # noqa

logger = getLogger(__name__)

# ======================
# Parameters
# ======================

WEIGHT_PATH = "wmt22-comet-da.onnx"
MODEL_PATH = "wmt22-comet-da.onnx.prototxt"
DATA_PATH = "wmt22-comet-da_weights.pb"
REMOTE_PATH = "https://storage.googleapis.com/ailia-models/comet/"

INPUT_PATH = "data.json"

# Each sentence is truncated to 510 tokens including <s> and </s>, 2 fewer than
# the 512 positions XLM-R can take.
MAX_LENGTH = 510
BATCH_SIZE = 16

# ======================
# Argument Parser Config
# ======================

parser = get_base_parser("COMET", INPUT_PATH, None, fp16_support=False)
parser.add_argument("--src", default=None, help="Source sentence.")
parser.add_argument("--mt", default=None, help="Translation to be evaluated.")
parser.add_argument("--ref", default=None, help="Reference translation.")
parser.add_argument(
    "--disable_ailia_tokenizer", action="store_true", help="disable ailia tokenizer."
)
parser.add_argument("--onnx", action="store_true", help="execute onnxruntime version.")
args = update_parser(parser, check_input_type=False)


# ======================
# Secondary Functions
# ======================


def load_data():
    if args.src is not None or args.mt is not None or args.ref is not None:
        return [{"src": args.src, "mt": args.mt, "ref": args.ref}]

    with open(args.input[0], encoding="utf-8") as f:
        return json.load(f)


def tokenize(tokenizer, texts):
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="np",
    )
    input_ids = encoded["input_ids"].astype(np.int64)
    attention_mask = encoded["attention_mask"].astype(np.int64)
    return input_ids, attention_mask


# ======================
# Main functions
# ======================


def predict(models, data):
    tokenizer = models["tokenizer"]
    net = models["net"]

    scores = []
    for i in range(0, len(data), BATCH_SIZE):
        batch = data[i : i + BATCH_SIZE]
        src_input_ids, src_attention_mask = tokenize(
            tokenizer, [str(x["src"]) for x in batch]
        )
        mt_input_ids, mt_attention_mask = tokenize(
            tokenizer, [str(x["mt"]) for x in batch]
        )
        ref_input_ids, ref_attention_mask = tokenize(
            tokenizer, [str(x["ref"]) for x in batch]
        )

        # feedforward
        if not args.onnx:
            output = net.predict(
                [
                    src_input_ids,
                    src_attention_mask,
                    mt_input_ids,
                    mt_attention_mask,
                    ref_input_ids,
                    ref_attention_mask,
                ]
            )
        else:
            output = net.run(
                None,
                {
                    "src_input_ids": src_input_ids,
                    "src_attention_mask": src_attention_mask,
                    "mt_input_ids": mt_input_ids,
                    "mt_attention_mask": mt_attention_mask,
                    "ref_input_ids": ref_input_ids,
                    "ref_attention_mask": ref_attention_mask,
                },
            )
        (score,) = output
        scores.append(score)

    scores = np.concatenate(scores)
    return scores


def recognize_from_text(models):
    data = load_data()

    # inference
    logger.info("Start inference...")
    if args.benchmark:
        logger.info("BENCHMARK mode")
        total_time = 0
        for i in range(args.benchmark_count):
            start = int(round(time.time() * 1000))
            scores = predict(models, data)
            end = int(round(time.time() * 1000))
            logger.info(f"\tailia processing time {end - start} ms")
            if i != 0:
                total_time += end - start
        logger.info(f"average time {total_time / (args.benchmark_count - 1)} ms\n")
    else:
        scores = predict(models, data)

    logger.info(
        "\n".join(
            f"\n[{i + 1}] ({score:.6f})\n- src: {x['src']}\n- mt : {x['mt']}\n- ref: {x['ref']}"
            for i, (x, score) in enumerate(zip(data, scores))
        )
    )
    logger.info(f"system score: {np.mean(scores):.6f}")

    logger.info("Script finished successfully.")


def main():
    # model files check and download
    check_and_download_models(WEIGHT_PATH, MODEL_PATH, REMOTE_PATH)
    check_and_download_file(DATA_PATH, REMOTE_PATH)

    env_id = args.env_id

    # initialize
    if not args.onnx:
        net = ailia.Net(MODEL_PATH, WEIGHT_PATH, env_id=env_id)
    else:
        import onnxruntime

        cuda = 0 < ailia.get_gpu_environment_id()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if cuda
            else ["CPUExecutionProvider"]
        )
        net = onnxruntime.InferenceSession(WEIGHT_PATH, providers=providers)

    if args.disable_ailia_tokenizer:
        from transformers import XLMRobertaTokenizerFast

        tokenizer = XLMRobertaTokenizerFast.from_pretrained("./tokenizer")
    else:
        from ailia_tokenizer import XLMRobertaTokenizer

        tokenizer = XLMRobertaTokenizer.from_pretrained("./tokenizer")

    models = {
        "net": net,
        "tokenizer": tokenizer,
    }

    recognize_from_text(models)


if __name__ == "__main__":
    main()
