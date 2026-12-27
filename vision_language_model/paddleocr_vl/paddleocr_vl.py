import json
import math
import re
import sys
import time
from logging import getLogger

import ailia
import numpy as np
from PIL import Image, ImageDraw

# import original modules
sys.path.append("../../util")
from arg_utils import get_base_parser, get_savepath, update_parser  # noqa
from model_utils import check_and_download_file, check_and_download_models  # noqa
from resize_utils import tv_resize  # noqa

logger = getLogger(__name__)

# ======================
# Parameters
# ======================

WEIGHT_VIS_PATH = "paddleocr-vl-1.8_vision_encoder.onnx"
MODEL_VIS_PATH = "paddleocr-vl-1.8_vision_encoder.onnx.prototxt"
WEIGHT_LM_PATH = "paddleocr-vl-1.8_language_model.onnx"
MODEL_LM_PATH = "paddleocr-vl-1.8_language_model.onnx.prototxt"
EMBED_PATH = "paddleocr-vl-1.8_embed_tokens.npy"
REMOTE_PATH = "https://storage.googleapis.com/ailia-models/paddleocr_vl/"

IMAGE_PATH = "demo.png"
SAVE_IMAGE_PATH = "output.png"

TOKENIZER_PATH = "./tokenizer/"

PROMPTS = {
    "ocr": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
    "spotting": "Spotting:",
    "seal": "Seal Recognition:",
}

NUM_LAYERS = 18
NUM_KV_HEADS = 2
HEAD_DIM = 128

PATCH_SIZE = 14
MERGE_SIZE = 2
MIN_PIXELS = 112896
MAX_PIXELS = 1280 * 28 * 28
SPOTTING_MAX_PIXELS = 2048 * 28 * 28
SPOTTING_UPSCALE_THRESHOLD = 1500

BOS_TOKEN = "<|begin_of_sentence|>"
IMAGE_START_TOKEN = "<|IMAGE_START|>"
IMAGE_TOKEN = "<|IMAGE_PLACEHOLDER|>"
IMAGE_END_TOKEN = "<|IMAGE_END|>"
BOS_TOKEN_ID = 100273
IMAGE_START_TOKEN_ID = 101305
IMAGE_TOKEN_ID = 100295
IMAGE_END_TOKEN_ID = 101306
EOS_TOKEN_ID = 2

COPY_BLOB_DATA = True

# ======================
# Argument Parser Config
# ======================

parser = get_base_parser("PaddleOCR-VL", IMAGE_PATH, SAVE_IMAGE_PATH)
parser.add_argument(
    "--task",
    default="ocr",
    choices=PROMPTS,
    help="recognition task",
)
parser.add_argument(
    "--max_new_tokens",
    type=int,
    default=512,
    help="maximum number of tokens to generate",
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
# Tokenizer
# ======================


class OcrTokenizer:
    """Adds the special tokens that tokenizer.model does not contain to LlamaTokenizer.

    Image markers, table cells (<fcel> ...) and coordinates (<|LOC_n|>) are
    defined only in added_tokens.json, with IDs following the base vocabulary.
    """

    def __init__(self, path):
        from ailia_tokenizer import LlamaTokenizer

        self.tokenizer = LlamaTokenizer.from_pretrained(path)
        with open(path + "added_tokens.json", encoding="utf-8") as f:
            self.added_tokens = {i: token for token, i in json.load(f).items()}

    def encode_prompt(self, prompt, num_image_tokens):
        def encode(text):
            return list(self.tokenizer.encode(text, add_special_tokens=False))

        return (
            [BOS_TOKEN_ID]
            + encode("User: ")
            + [IMAGE_START_TOKEN_ID]
            + [IMAGE_TOKEN_ID] * num_image_tokens
            + [IMAGE_END_TOKEN_ID]
            + encode(f"{prompt}\nAssistant:\n")
        )

    def decode(self, ids):
        data = b""
        for i in ids:
            token = self.added_tokens.get(i)
            if token is None:
                token = self.tokenizer.convert_ids_to_tokens(i)
            # Characters outside the vocabulary are split into UTF-8 byte
            # tokens such as <0xE9>, so join the bytes before decoding.
            byte = re.fullmatch(r"<0x([0-9A-F]{2})>", token)
            if byte:
                data += bytes([int(byte[1], 16)])
            else:
                data += token.replace("\u2581", " ").encode("utf-8")
        return data.decode("utf-8", errors="replace")


class TransformersTokenizer:
    def __init__(self, path):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path)

    def encode_prompt(self, prompt, num_image_tokens):
        text = (
            f"{BOS_TOKEN}User: {IMAGE_START_TOKEN}{IMAGE_TOKEN * num_image_tokens}"
            f"{IMAGE_END_TOKEN}{prompt}\nAssistant:\n"
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tokenizer.decode(ids)


# ======================
# Secondary Functions
# ======================


def smart_resize(height, width, factor, min_pixels, max_pixels):
    """Size that is a multiple of factor, within the pixel limits, keeping the aspect ratio."""
    if height < factor:
        width = round((width * factor) / height)
        height = factor
    if width < factor:
        height = round((height * factor) / width)
        width = factor

    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")

    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def preprocess(img, task):
    """
    Returns
      pixel_values   : [num_patches, 3, 14, 14]
      image_grid_thw : [1, 3]
    """
    max_pixels = MAX_PIXELS
    if task == "spotting":
        max_pixels = SPOTTING_MAX_PIXELS
        if max(img.size) < SPOTTING_UPSCALE_THRESHOLD:
            img = img.resize((img.width * 2, img.height * 2), Image.Resampling.LANCZOS)

    height, width = smart_resize(
        img.height, img.width, PATCH_SIZE * MERGE_SIZE, MIN_PIXELS, max_pixels
    )
    img = tv_resize(np.array(img), (height, width), interpolation="bicubic")
    img = (img.astype(np.float32) - 127.5) / 127.5

    grid_h, grid_w = height // PATCH_SIZE, width // PATCH_SIZE
    patches = img.reshape(grid_h, PATCH_SIZE, grid_w, PATCH_SIZE, 3)
    patches = patches.transpose(0, 2, 4, 1, 3)
    pixel_values = patches.reshape(-1, 3, PATCH_SIZE, PATCH_SIZE)

    image_grid_thw = np.array([[1, grid_h, grid_w]], dtype=np.int64)
    return pixel_values, image_grid_thw


def get_position_ids(input_ids, image_grid_thw):
    """
    Text tokens advance t, h and w together. Image tokens share one t and take
    their row and column as h and w, so the text after the image restarts from
    the longer side of the image grid.

    Returns
      position_ids  : [3, 1, seq]
      next_position : position of the first generated token
    """
    _, grid_h, grid_w = image_grid_thw[0] // [1, MERGE_SIZE, MERGE_SIZE]
    start = input_ids.index(IMAGE_TOKEN_ID)
    num_after = len(input_ids) - start - grid_h * grid_w

    before = np.tile(np.arange(start), (3, 1))
    rows, cols = np.indices((grid_h, grid_w)).reshape(2, -1)
    image = np.stack([np.zeros_like(rows), rows, cols]) + start
    after_start = start + max(grid_h, grid_w)
    after = np.tile(np.arange(num_after), (3, 1)) + after_start

    position_ids = np.concatenate([before, image, after], axis=1)
    return position_ids[:, None].astype(np.int64), int(after_start + num_after)


def draw_spotting(img, text):
    """Each line is a text followed by 8 <|LOC_n|> tokens: 4 corners (x, y) in 0-1000."""
    img = img.copy()
    draw = ImageDraw.Draw(img)
    for line in text.splitlines():
        locs = [int(v) for v in re.findall(r"<\|LOC_(\d+)\|>", line)]
        if len(locs) != 8:
            continue
        points = [
            (x * img.width / 1000, y * img.height / 1000)
            for x, y in zip(locs[0::2], locs[1::2])
        ]
        draw.polygon(points, outline=(255, 0, 0), width=2)
    return img


# ======================
# Main functions
# ======================


def encode_image(models, pixel_values, image_grid_thw):
    net = models["vision_encoder"]
    if not args.onnx:
        output = net.predict([pixel_values, image_grid_thw])
    else:
        output = net.run(
            None, {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw}
        )
    image_embeds = output[0]
    return image_embeds


def kv_names(prefix):
    return [
        f"{prefix}.{i}.{kind}" for i in range(NUM_LAYERS) for kind in ("key", "value")
    ]


def decode_step(models, inputs_embeds, position_ids, past):
    """past is None when the KV cache of the previous step is kept inside the ailia network."""
    net = models["language_model"]
    past_names, present_names = kv_names("past_key_values"), kv_names("present")

    if args.onnx:
        feed = {"inputs_embeds": inputs_embeds, "position_ids": position_ids}
        feed.update(zip(past_names, past))
        logits, *present = net.run(None, feed)
        return logits, present

    if past is not None:
        logits, *present = net.predict([inputs_embeds, position_ids, *past])
        return logits, None if COPY_BLOB_DATA else present

    present_shapes = [
        net.get_blob_shape(net.find_blob_index_by_name(name)) for name in present_names
    ]
    net.set_input_blob_data(inputs_embeds, net.find_blob_index_by_name("inputs_embeds"))
    net.set_input_blob_data(position_ids, net.find_blob_index_by_name("position_ids"))
    for past_name, present_name, shape in zip(
        past_names, present_names, present_shapes
    ):
        net.set_input_blob_shape(shape, net.find_blob_index_by_name(past_name))
        net.copy_blob_data(past_name, present_name)
    net.update()
    logits = net.get_blob_data(net.find_blob_index_by_name("logits"))
    return logits, None


def generate(models, input_ids, image_embeds, image_grid_thw):
    embed_tokens = models["embed_tokens"]

    inputs_embeds = embed_tokens[input_ids]
    inputs_embeds[np.array(input_ids) == IMAGE_TOKEN_ID] = image_embeds
    inputs_embeds = inputs_embeds[None]
    position_ids, next_position = get_position_ids(input_ids, image_grid_thw)
    past = [
        np.zeros((1, NUM_KV_HEADS, 0, HEAD_DIM), dtype=np.float32)
        for _ in range(NUM_LAYERS * 2)
    ]

    tokens = []
    while len(tokens) < args.max_new_tokens:
        start = time.perf_counter()
        logits, past = decode_step(models, inputs_embeds, position_ids, past)
        if args.benchmark and len(tokens) < 2:
            name = "decode" if tokens else "prefill"
            logger.info(f"\t{name} time {(time.perf_counter() - start) * 1000:.0f} ms")

        token = int(np.argmax(logits[0, -1]))
        if token == EOS_TOKEN_ID:
            break
        tokens.append(token)

        inputs_embeds = embed_tokens[[[token]]]
        position_ids = np.full((3, 1, 1), next_position, dtype=np.int64)
        next_position += 1

    return tokens


def predict(models, img):
    tokenizer = models["tokenizer"]

    pixel_values, image_grid_thw = preprocess(img, args.task)

    start = time.perf_counter()
    image_embeds = encode_image(models, pixel_values, image_grid_thw)
    if args.benchmark:
        logger.info(
            f"\tvision encoder time {(time.perf_counter() - start) * 1000:.0f} ms"
        )

    input_ids = tokenizer.encode_prompt(PROMPTS[args.task], len(image_embeds))
    tokens = generate(models, input_ids, image_embeds, image_grid_thw)
    return tokenizer.decode(tokens)


def recognize_from_image(models):
    for image_path in args.input:
        logger.info(image_path)
        img = Image.open(image_path).convert("RGB")

        logger.info("Start inference...")
        if args.benchmark:
            logger.info("BENCHMARK mode")
            total_time_estimation = 0
            for i in range(args.benchmark_count):
                start = int(round(time.time() * 1000))
                text = predict(models, img)
                end = int(round(time.time() * 1000))
                estimation_time = end - start
                logger.info(f"\tailia processing estimation time {estimation_time} ms")
                if i != 0:
                    total_time_estimation += estimation_time
            logger.info(
                f"\taverage time estimation {total_time_estimation / (args.benchmark_count - 1)} ms"
            )
        else:
            text = predict(models, img)

        print(text)

        if args.task == "spotting":
            savepath = get_savepath(args.savepath, image_path, ext=".png")
            draw_spotting(img, text).save(savepath)
            logger.info(f"saved at : {savepath}")

    logger.info("Script finished successfully.")


def main():
    check_and_download_models(WEIGHT_VIS_PATH, MODEL_VIS_PATH, REMOTE_PATH)
    check_and_download_models(WEIGHT_LM_PATH, MODEL_LM_PATH, REMOTE_PATH)
    check_and_download_file(EMBED_PATH, REMOTE_PATH)

    if not args.onnx:
        memory_mode = ailia.get_memory_mode(
            reduce_constant=True,
            ignore_input_with_initializer=True,
            reduce_interstage=False,
            reuse_interstage=True,
        )
        vision_encoder = ailia.Net(
            MODEL_VIS_PATH,
            WEIGHT_VIS_PATH,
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
        vision_encoder = onnxruntime.InferenceSession(
            WEIGHT_VIS_PATH, providers=providers
        )
        language_model = onnxruntime.InferenceSession(
            WEIGHT_LM_PATH, providers=providers
        )

    if args.disable_ailia_tokenizer:
        tokenizer = TransformersTokenizer(TOKENIZER_PATH)
    else:
        tokenizer = OcrTokenizer(TOKENIZER_PATH)

    models = {
        "vision_encoder": vision_encoder,
        "language_model": language_model,
        "embed_tokens": np.load(EMBED_PATH),
        "tokenizer": tokenizer,
    }

    recognize_from_image(models)


if __name__ == "__main__":
    main()
