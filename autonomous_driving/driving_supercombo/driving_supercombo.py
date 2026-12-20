import sys
import time
from logging import getLogger

import ailia
import cv2
import numpy as np

# import original modules
sys.path.append("../../util")
from arg_utils import get_base_parser, get_savepath, update_parser  # noqa
from math_utils import sigmoid, softmax  # noqa
from model_utils import check_and_download_models  # noqa
from webcamera_utils import get_capture, get_writer  # noqa

logger = getLogger(__name__)

# ======================
# Parameters
# ======================

WEIGHT_PATH = "driving_supercombo.onnx"
MODEL_PATH = "driving_supercombo.onnx.prototxt"
WEIGHT_BIG_PATH = "big_driving_supercombo.onnx"
MODEL_BIG_PATH = "big_driving_supercombo.onnx.prototxt"
REMOTE_PATH = "https://storage.googleapis.com/ailia-models/driving_supercombo/"

VIDEO_PATH = "demo.mp4"
SAVE_PATH = "output.mp4"

MODEL_RUN_FREQ = 20
DT_MDL = 1.0 / MODEL_RUN_FREQ
MEDMODEL_INPUT_SIZE = (512, 256)
MEDMODEL_CY = 47.6

IDX_N = 33
X_IDXS = [192.0 * ((idx / 32) ** 2) for idx in range(IDX_N)]
DESIRE_LEN = 8
DESIRE_PRED_LEN = 4
DESIRE_PRED_WIDTH = 8
POSE_WIDTH = 6
WIDE_FROM_DEVICE_WIDTH = 3
LEAD_WIDTH = 4
LEAD_TRAJ_LEN = 6
LEAD_MHP_SELECTION = 3
LANE_LINES_WIDTH = 2
NUM_LANE_LINES = 4
NUM_ROAD_EDGES = 2
PLAN_WIDTH = 15

PLAN_POSITION = slice(0, 3)
PLAN_VELOCITY = slice(3, 6)

# layout of the flat "outputs" vector
OUTPUT_SLICES = {
    "lane_lines": slice(0, 528),
    "lane_lines_prob": slice(528, 536),
    "road_edges": slice(536, 800),
    "meta": slice(800, 855),
    "desire_pred": slice(855, 887),
    "pose": slice(887, 899),
    "wide_from_device_euler": slice(899, 905),
    "road_transform": slice(905, 917),
    "plan": slice(917, 1907),
    "lead": slice(1907, 2051),
    "lead_prob": slice(2051, 2054),
    "desire_state": slice(2054, 2062),
    "action": slice(2062, 2066),
}

# temporal context carried between frames (zero at the start)
IMG_QUEUE_SHAPE = (2, 5, 6, 128, 256)
DESIRE_QUEUE_SHAPE = (132, 1, 8)
FEATURE_QUEUE_LEN = 128
FEATURE_LEN = {"standard": 512, "big": 16384}

# (width, height) -> focal length of the road camera [px]
DEVICE_CAMERAS = {
    (1928, 1208): 2648.0,
    (1344, 760): 1522.0 * 3 / 4,
    (1164, 874): 910.0,
}

HEIGHT_INIT = 1.22

# the mounting angles are only updated while driving straight and fast
MIN_SPEED_FILTER = 15 * 0.44704
MAX_VEL_ANGLE_STD = np.radians(0.25)
MAX_YAW_RATE_FILTER = np.radians(2)
MAX_HEIGHT_STD = np.exp(-3.5)

# the estimates are averaged in blocks of frames
SMOOTH_CYCLES = 10
BLOCK_SIZE = 100
INPUTS_NEEDED = 5
INPUTS_WANTED = 50
MAX_ALLOWED_YAW_SPREAD = np.radians(2)
MAX_ALLOWED_PITCH_SPREAD = np.radians(4)

# range of the mounting angles in which the model input still fits in the road camera
PITCH_LIMITS = np.array([-0.09074112085129739, 0.17])
YAW_LIMITS = np.array([-0.06912048084718224, 0.06912048084718235])

# the model input is cut out again every this number of frames
CALIB_UPDATE_INTERVAL = 5

# delay until the predicted action takes effect [s] (steering, acceleration)
LAT_DELAY = 0.3
LONG_DELAY = 0.45

# ======================
# Argument Parser Config
# ======================

parser = get_base_parser("openpilot driving_supercombo", VIDEO_PATH, SAVE_PATH)
parser.add_argument(
    "--model_type",
    default="standard",
    choices=("standard", "big"),
    help="model type",
)
parser.add_argument(
    "--focal", type=float, default=None, help="focal length of the road camera [px]"
)
parser.add_argument(
    "--hfov",
    type=float,
    default=None,
    help="horizontal field of view of the road camera [deg], used instead of --focal",
)
parser.add_argument(
    "--roll", type=float, default=0.0, help="initial mounting roll of the camera [rad]"
)
parser.add_argument(
    "--pitch",
    type=float,
    default=0.0,
    help="initial mounting pitch of the camera [rad], positive when facing down",
)
parser.add_argument(
    "--yaw", type=float, default=0.0, help="initial mounting yaw of the camera [rad]"
)
parser.add_argument(
    "--height",
    type=float,
    default=HEIGHT_INIT,
    help="initial height of the camera from the road [m], used for drawing",
)
parser.add_argument(
    "--valid_blocks",
    type=int,
    default=0,
    help="number of blocks the initial mounting angles and height were averaged over, "
    "reported at the end of a previous run",
)
parser.add_argument(
    "--rhd", action="store_true", help="right-hand drive (left-hand traffic)"
)
parser.add_argument("--onnx", action="store_true", help="execute onnxruntime version.")
args = update_parser(parser)


# ======================
# Secondary Functions
# ======================


def euler2rot(euler):
    """Rotation matrix from (roll, pitch, yaw), applied in Z-Y-X order."""
    phi, theta, psi = euler

    cx, sx = np.cos(phi), np.sin(phi)
    cy, sy = np.cos(theta), np.sin(theta)
    cz, sz = np.cos(psi), np.sin(psi)

    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])

    return Rz @ Ry @ Rx


def rot2euler(rot):
    roll = np.arctan2(rot[2, 1], rot[2, 2])
    pitch = -np.arcsin(rot[2, 0])
    yaw = np.arctan2(rot[1, 0], rot[0, 0])
    return np.array([roll, pitch, yaw])


# device : x->forward, y->right, z->down
# view : x->right, y->down, z->forward
view_frame_from_device_frame = np.array(
    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
)


def get_view_frame_from_calib_frame(roll, pitch, yaw, height):
    device_from_calib = euler2rot([roll, pitch, yaw])
    view_from_calib = view_frame_from_device_frame.dot(device_from_calib)
    return np.hstack((view_from_calib, [[0], [height], [0]]))


medmodel_intrinsics = np.array(
    [
        [910.0, 0.0, 0.5 * MEDMODEL_INPUT_SIZE[0]],
        [0.0, 910.0, MEDMODEL_CY],
        [0.0, 0.0, 1.0],
    ]
)

# wide view with the same input size as the narrow one
sbigmodel_intrinsics = np.array(
    [
        [455.0, 0.0, 0.5 * MEDMODEL_INPUT_SIZE[0]],
        [0.0, 455.0, 0.5 * (256 + MEDMODEL_CY)],
        [0.0, 0.0, 1.0],
    ]
)

calib_from_medmodel = np.linalg.inv(
    np.dot(medmodel_intrinsics, get_view_frame_from_calib_frame(0, 0, 0, 0))[:, :3]
)
calib_from_sbigmodel = np.linalg.inv(
    np.dot(sbigmodel_intrinsics, get_view_frame_from_calib_frame(0, 0, 0, 0))[:, :3]
)


def get_warp_matrix(device_from_calib_euler, intrinsics, bigmodel_frame=False):
    """Matrix that maps a pixel of the model input to a pixel of the camera image."""
    calib_from_model = calib_from_sbigmodel if bigmodel_frame else calib_from_medmodel
    device_from_calib = euler2rot(device_from_calib_euler)
    camera_from_calib = intrinsics @ view_frame_from_device_frame @ device_from_calib
    warp_matrix = camera_from_calib @ calib_from_model
    return warp_matrix


def get_intrinsics(width, height, focal, hfov):
    """Use the given focal length, else the one of a known device camera, else the field of view."""
    if focal is None and hfov is None and (width, height) in DEVICE_CAMERAS:
        focal = DEVICE_CAMERAS[(width, height)]
    if focal is None:
        hfov = 60.0 if hfov is None else hfov
        focal = (width / 2) / np.tan(np.deg2rad(hfov) / 2)
    return np.array(
        [[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]]
    )


def warp_perspective(src, M_inv, dst_w, dst_h):
    """Nearest-neighbor warp. Pixels outside the source take the nearest edge pixel."""
    h_src, w_src = src.shape
    M = M_inv.astype(np.float32)
    x = np.tile(np.arange(dst_w, dtype=np.float32), dst_h)
    y = np.repeat(np.arange(dst_h, dtype=np.float32), dst_w)
    src_x = M[0, 0] * x + M[0, 1] * y + M[0, 2]
    src_y = M[1, 0] * x + M[1, 1] * y + M[1, 2]
    src_w = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    src_x = src_x / src_w
    src_y = src_y / src_w
    xi = np.clip(np.round(src_x), 0, w_src - 1).astype(np.int32)
    yi = np.clip(np.round(src_y), 0, h_src - 1).astype(np.int32)
    return src[yi, xi].reshape(dst_h, dst_w)


def frame_prepare(frame, M_inv):
    """BGR frame -> (6, 128, 256) uint8: Y split into 4 half-size planes, then U and V."""
    h, w = frame.shape[:2]
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420)
    y_plane = yuv[:h]
    u_plane = yuv[h : h + h // 4].reshape(h // 2, w // 2)
    v_plane = yuv[h + h // 4 :].reshape(h // 2, w // 2)

    # the chroma planes are half the size of the luma plane
    M_inv_uv = M_inv * np.array(
        [[1.0, 1.0, 0.5], [1.0, 1.0, 0.5], [2.0, 2.0, 1.0]], dtype=np.float32
    )
    model_w, model_h = MEDMODEL_INPUT_SIZE
    y = warp_perspective(y_plane, M_inv, model_w, model_h)
    u = warp_perspective(u_plane, M_inv_uv, model_w // 2, model_h // 2)
    v = warp_perspective(v_plane, M_inv_uv, model_w // 2, model_h // 2)
    return np.stack(
        [y[0::2, 0::2], y[1::2, 0::2], y[0::2, 1::2], y[1::2, 1::2], u, v], axis=0
    )


def safe_exp(x):
    # exp(11) is the largest value that still fits the float16 weights
    return np.exp(np.clip(x, -np.inf, 11))


def parse_mdn(name, outs, out_shape):
    """Split a raw output into mean and standard deviation."""
    raw = outs[name]
    raw = raw.reshape((raw.shape[0], 1, -1))

    n_values = raw.shape[2] // 2
    pred_mu = raw[:, :, :n_values]
    pred_std = safe_exp(raw[:, :, n_values : 2 * n_values])

    final_shape = (raw.shape[0],) + out_shape
    outs[name] = pred_mu.reshape(final_shape)
    outs[name + "_stds"] = pred_std.reshape(final_shape)


def parse_categorical_crossentropy(name, outs, out_shape):
    raw = outs[name]
    raw = raw.reshape((raw.shape[0],) + out_shape)
    outs[name] = softmax(raw, axis=-1)


def parse_outputs(outs):
    parse_mdn("pose", outs, out_shape=(POSE_WIDTH,))
    parse_mdn("wide_from_device_euler", outs, out_shape=(WIDE_FROM_DEVICE_WIDTH,))
    parse_mdn("road_transform", outs, out_shape=(POSE_WIDTH,))
    parse_mdn("lane_lines", outs, out_shape=(NUM_LANE_LINES, IDX_N, LANE_LINES_WIDTH))
    parse_mdn("road_edges", outs, out_shape=(NUM_ROAD_EDGES, IDX_N, LANE_LINES_WIDTH))
    outs["lane_lines_prob"] = sigmoid(outs["lane_lines_prob"])
    parse_categorical_crossentropy(
        "desire_pred", outs, out_shape=(DESIRE_PRED_LEN, DESIRE_PRED_WIDTH)
    )
    outs["meta"] = sigmoid(outs["meta"])
    outs["lead_prob"] = sigmoid(outs["lead_prob"])
    parse_mdn("lead", outs, out_shape=(LEAD_MHP_SELECTION, LEAD_TRAJ_LEN, LEAD_WIDTH))
    parse_mdn("plan", outs, out_shape=(IDX_N, PLAN_WIDTH))
    parse_categorical_crossentropy("desire_state", outs, out_shape=(DESIRE_PRED_WIDTH,))
    return outs


def map_line_to_polygon(
    line, y_off, z_off, max_idx, max_distance, transform, img_w, img_h
):
    """Project a 3D line to the image as a ribbon of half-width y_off [m]."""
    points = line[: max_idx + 1]
    if 0 < max_idx < line.shape[0] - 1:
        p0, p1 = line[max_idx], line[max_idx + 1]
        iy = np.interp(max_distance, [p0[0], p1[0]], [p0[1], p1[1]])
        iz = np.interp(max_distance, [p0[0], p1[0]], [p0[2], p1[2]])
        points = np.concatenate([points, [[max_distance, iy, iz]]], axis=0)
    points = points[points[:, 0] >= 0]
    if len(points) == 0:
        return None

    left = points + np.array([0, -y_off, z_off])
    right = points + np.array([0, y_off, z_off])
    pl = transform @ left.T
    pr = transform @ right.T
    ok = (pl[2] > 1e-6) & (pr[2] > 1e-6)
    pl = (pl[:2, ok] / pl[2, ok]).T
    pr = (pr[:2, ok] / pr[2, ok]).T

    margin = 500
    keep = np.ones(len(pl), dtype=bool)
    for p in (pl, pr):
        keep &= (p[:, 0] >= -margin) & (p[:, 0] <= img_w + margin)
        keep &= (p[:, 1] >= -margin) & (p[:, 1] <= img_h + margin)
    if keep.sum() < 2:
        return None
    return np.concatenate([pl[keep], pr[keep][::-1]], axis=0)


def draw_result(frame, outs, transform, height, info_lines):
    """Draw lane lines (white), road edges (red), planned path (green) and the lead vehicle."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    alpha_mask = np.zeros((h, w), dtype=np.float32)

    def fill(poly, color, alpha):
        if poly is None:
            return
        layer = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(layer, [np.round(poly).astype(np.int32)], 255)
        m = layer > 0
        overlay[m] = color
        alpha_mask[m] = alpha

    X = np.array(X_IDXS)
    path = outs["plan"][0][:, PLAN_POSITION]
    lane_lines = [
        np.stack([X, outs["lane_lines"][0, i, :, 0], outs["lane_lines"][0, i, :, 1]], 1)
        for i in range(NUM_LANE_LINES)
    ]
    road_edges = [
        np.stack([X, outs["road_edges"][0, i, :, 0], outs["road_edges"][0, i, :, 1]], 1)
        for i in range(NUM_ROAD_EDGES)
    ]
    lane_line_probs = outs["lane_lines_prob"][0, 1::2]
    road_edge_stds = outs["road_edges_stds"][0, :, 0, 0]

    max_distance = np.clip(path[-1, 0], 10.0, 100.0)
    idx = np.where(X <= max_distance)[0]
    max_idx = idx[-1] if idx.size else 0
    for i in range(NUM_LANE_LINES):
        poly = map_line_to_polygon(
            lane_lines[i],
            0.025 * lane_line_probs[i],
            0.0,
            max_idx,
            max_distance,
            transform,
            w,
            h,
        )
        fill(poly, (255, 255, 255), float(np.clip(lane_line_probs[i], 0.0, 0.7)))
    for i in range(NUM_ROAD_EDGES):
        poly = map_line_to_polygon(
            road_edges[i], 0.025, 0.0, max_idx, max_distance, transform, w, h
        )
        fill(poly, (0, 0, 255), float(np.clip(1.0 - road_edge_stds[i], 0.0, 1.0)))
    idx = np.where(path[:, 0] <= max_distance)[0]
    path_idx = idx[-1] if idx.size else 0
    poly = map_line_to_polygon(
        path, 0.9, height, path_idx, max_distance, transform, w, h
    )
    fill(poly, (122, 248, 13), 0.4)

    a = alpha_mask[..., None]
    res_img = (frame * (1 - a) + overlay * a).astype(np.uint8)

    # lead vehicle at the current time
    lead, lead_prob = outs["lead"][0, 0], outs["lead_prob"][0, 0]
    if lead_prob > 0.5:
        d_rel, y_rel = lead[0, 0], lead[0, 1]
        k = np.argmin(np.abs(path[:, 0] - d_rel))
        p = transform @ np.array([d_rel, y_rel, path[k, 2] + height], dtype=np.float64)
        if p[2] > 1e-6:
            x, y = p[0] / p[2], p[1] / p[2]
            sz = np.clip((25 * 30) / (d_rel / 3 + 30), 15.0, 30.0) * 2.35 * w / 2160
            chevron = np.array(
                [[x + sz * 1.25, y + sz], [x, y], [x - sz * 1.25, y + sz]],
                dtype=np.int32,
            )
            cv2.fillPoly(res_img, [chevron], (49, 34, 201))
            cv2.polylines(res_img, [chevron], True, (37, 202, 218), max(2, w // 600))

    scale = w / 1928 * 1.2
    for j, line in enumerate(info_lines):
        org = (int(20 * scale), int((40 + 36 * j) * scale))
        cv2.putText(
            res_img,
            line,
            org,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            max(4, int(6 * scale)),
            cv2.LINE_AA,
        )
        cv2.putText(
            res_img,
            line,
            org,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            max(1, int(2 * scale)),
            cv2.LINE_AA,
        )
    return res_img


# ======================
# Main functions
# ======================


class ModelState:
    def __init__(self, net):
        self.net = net
        self.state_img_q = np.zeros(IMG_QUEUE_SHAPE, dtype=np.uint8)
        self.state_desire_q = np.zeros(DESIRE_QUEUE_SHAPE, dtype=np.float32)
        self.state_feat_q = np.zeros(
            (FEATURE_QUEUE_LEN, 1, FEATURE_LEN[args.model_type]), dtype=np.float32
        )

    def run(self, frame, transforms, inputs):
        # the narrow view and the wide view are both cut out from the same camera
        new_img = np.stack(
            [frame_prepare(frame, transforms[k]) for k in ("img", "big_img")]
        )

        feed = {
            "new_img": new_img,
            "desire": inputs["desire"],
            "traffic_convention": inputs["traffic_convention"],
            "action_t": inputs["action_t"],
            "state_img_q": self.state_img_q,
            "state_desire_q": self.state_desire_q,
            "state_feat_q": self.state_feat_q,
        }

        # feedforward
        if not args.onnx:
            output = self.net.predict(feed)
        else:
            output = self.net.run(None, feed)
        outputs, next_state_img_q, next_state_desire_q, next_state_feat_q = output

        self.state_img_q = next_state_img_q.astype(np.uint8)
        self.state_desire_q = next_state_desire_q
        self.state_feat_q = next_state_feat_q

        outs = {k: outputs[:, v] for k, v in OUTPUT_SLICES.items()}
        return parse_outputs(outs)


class Calibrator:
    """Estimates the mounting angles and the height of the camera while driving.

    The direction of travel predicted by the model shows how far the camera is turned
    away from straight ahead. The estimates are averaged in blocks of BLOCK_SIZE frames.
    """

    def __init__(self, rpy_init, height_init, valid_blocks):
        self.cal_status = "uncalibrated"
        self.reset(rpy_init, valid_blocks, height_init)
        self.seeded = self.valid_blocks > 0
        self.update_status()

    def reset(
        self, rpy_init, valid_blocks=0, height_init=HEIGHT_INIT, smooth_from=None
    ):
        self.rpy = np.array(rpy_init, dtype=np.float64)
        self.height = float(height_init)
        self.valid_blocks = valid_blocks

        self.rpys = np.tile(self.rpy, (INPUTS_WANTED, 1))
        self.heights = np.full(INPUTS_WANTED, self.height)

        self.idx = 0
        self.block_idx = 0

        if smooth_from is None:
            self.old_rpy = np.zeros(3)
            self.old_rpy_weight = 0.0
        else:
            self.old_rpy = smooth_from
            self.old_rpy_weight = 1.0

    def get_valid_idxs(self):
        # exclude the block being filled
        before_current = list(range(self.block_idx))
        after_current = list(
            range(min(self.valid_blocks, self.block_idx + 1), self.valid_blocks)
        )
        return before_current + after_current

    def update_status(self):
        valid_idxs = self.get_valid_idxs()
        if valid_idxs:
            self.height = np.mean(self.heights[valid_idxs])
            rpys = self.rpys[valid_idxs]
            self.rpy = np.mean(rpys, axis=0)
            calib_spread = np.abs(np.max(rpys, axis=0) - np.min(rpys, axis=0))
        else:
            calib_spread = np.zeros(3)

        if self.valid_blocks < INPUTS_NEEDED:
            if self.cal_status != "recalibrating":
                self.cal_status = "uncalibrated"
        elif (
            PITCH_LIMITS[0] < self.rpy[1] < PITCH_LIMITS[1]
            and YAW_LIMITS[0] < self.rpy[2] < YAW_LIMITS[1]
        ):
            self.cal_status = "calibrated"
        else:
            self.cal_status = "invalid"

        # a large spread means the camera was remounted: restart from the last block,
        # blending from the old angles so that the model input does not jump
        spread_too_high = (
            calib_spread[1] > MAX_ALLOWED_PITCH_SPREAD
            or calib_spread[2] > MAX_ALLOWED_YAW_SPREAD
        )
        if spread_too_high and self.cal_status == "calibrated":
            self.reset(self.rpys[self.block_idx - 1], smooth_from=self.rpy)
            self.cal_status = "recalibrating"

    def get_smooth_rpy(self):
        if self.old_rpy_weight > 0:
            return (
                self.old_rpy_weight * self.old_rpy
                + (1.0 - self.old_rpy_weight) * self.rpy
            )
        return self.rpy

    def update(self, outs):
        trans = outs["pose"][0, :3]
        rot = outs["pose"][0, 3:]
        trans_std = outs["pose_stds"][0, :3]
        road_height = outs["road_transform"][0, 2]
        road_height_std = outs["road_transform_stds"][0, 2]

        self.old_rpy_weight = max(0.0, self.old_rpy_weight - 1 / SMOOTH_CYCLES)

        straight_and_fast = (
            trans[0] > MIN_SPEED_FILTER and abs(rot[2]) < MAX_YAW_RATE_FILTER
        )
        rpy_certain = np.arctan2(trans_std[1], trans[0]) < MAX_VEL_ANGLE_STD
        height_certain = road_height_std < MAX_HEIGHT_STD
        certain_if_calib = (rpy_certain and height_certain) or (
            self.valid_blocks < INPUTS_NEEDED
        )
        if not (straight_and_fast and certain_if_calib):
            return

        # roll is not observable from the direction of travel
        observed_rpy = np.array(
            [0, -np.arctan2(trans[2], trans[0]), np.arctan2(trans[1], trans[0])]
        )
        new_rpy = rot2euler(euler2rot(self.get_smooth_rpy()) @ euler2rot(observed_rpy))
        new_rpy[1] = np.clip(
            new_rpy[1], PITCH_LIMITS[0] - 0.005, PITCH_LIMITS[1] + 0.005
        )
        new_rpy[2] = np.clip(new_rpy[2], YAW_LIMITS[0] - 0.005, YAW_LIMITS[1] + 0.005)

        # running mean inside the block
        weight = (BLOCK_SIZE - self.idx) / BLOCK_SIZE
        self.rpys[self.block_idx] += weight * (new_rpy - self.rpys[self.block_idx])
        self.heights[self.block_idx] += weight * (
            road_height - self.heights[self.block_idx]
        )

        self.idx = (self.idx + 1) % BLOCK_SIZE
        if self.idx == 0 and not self.seeded:
            # the first block only corrects the model input and is collected again
            self.seeded = True
            self.rpy = self.rpys[0].copy()
        elif self.idx == 0:
            self.block_idx += 1
            self.valid_blocks = max(self.block_idx, self.valid_blocks)
            self.block_idx = self.block_idx % INPUTS_WANTED

        self.update_status()


def recognize_from_video(net):
    for video_path in args.input:
        logger.info(video_path)
        capture = get_capture(video_path)
        assert capture.isOpened(), "Cannot capture source"
        w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS) or MODEL_RUN_FREQ

        calibrator = Calibrator(
            (args.roll, args.pitch, args.yaw), args.height, args.valid_blocks
        )
        device_from_calib_euler = calibrator.get_smooth_rpy().astype(np.float32)
        height = calibrator.height

        main_K = get_intrinsics(w, h, args.focal, args.hfov)
        logger.info(f"size: {w}x{h}, fps: {fps:.2f}, focal: {main_K[0, 0]:.1f}px")

        transforms = {
            "img": get_warp_matrix(device_from_calib_euler, main_K, False).astype(
                np.float32
            ),
            "big_img": get_warp_matrix(device_from_calib_euler, main_K, True).astype(
                np.float32
            ),
        }
        traffic_convention = np.zeros((1, 2), dtype=np.float32)
        traffic_convention[0, int(args.rhd)] = 1
        frame_delay = DT_MDL
        action_delay = DT_MDL / 2
        lat_action_t = LAT_DELAY + frame_delay + action_delay
        long_action_t = LONG_DELAY + frame_delay + action_delay
        inputs = {
            # no lane change request
            "desire": np.zeros(DESIRE_LEN, dtype=np.float32),
            "traffic_convention": traffic_convention,
            "action_t": np.array([[lat_action_t, long_action_t]], dtype=np.float32),
        }

        # calib frame (x forward, y right, z down) -> pixel of the road camera
        car_to_img = (
            main_K @ get_view_frame_from_calib_frame(*device_from_calib_euler, 0)[:, :3]
        )

        savepath = get_savepath(args.savepath, video_path, ext=".mp4")
        writer = get_writer(savepath, h, w, fps=MODEL_RUN_FREQ)

        model = ModelState(net)
        logger.info("Start inference...")
        total_time = 0
        frame_count = 0
        frame_idx = -1
        while True:
            ret, frame = capture.read()
            if not ret:
                break
            frame_idx += 1

            # the model expects consecutive frames at 20 fps
            if frame_idx * MODEL_RUN_FREQ / fps < frame_count:
                continue

            start = time.time()
            outs = model.run(frame, transforms, inputs)
            estimation_time = (time.time() - start) * 1000
            if frame_count != 0:
                total_time += estimation_time
            if args.benchmark:
                logger.info(f"\tailia processing time {estimation_time:.1f} ms")

            lane_line_probs = outs["lane_lines_prob"][0, 1::2]
            lead_prob = outs["lead_prob"][0, 0]
            lead_x = outs["lead"][0, 0, 0, 0]
            v_ego = outs["plan"][0, 0, PLAN_VELOCITY][0]
            lat_accel, accel = outs["action"][0, :2]
            info_lines = [
                f"frame {frame_count}  {estimation_time:.1f} ms",
                "lane probs " + " ".join(f"{p:.2f}" for p in lane_line_probs),
                f"lead prob {lead_prob:.2f}  dist {lead_x:.1f} m",
                f"v_ego {v_ego * 3.6:.1f} km/h",
                f"action lat accel {lat_accel:.2f}  accel {accel:.2f}",
                "calib rpy "
                + " ".join(f"{np.degrees(a):+.2f}" for a in device_from_calib_euler)
                + f" deg  height {height:.2f} m",
            ]
            if frame_count % 100 == 0:
                logger.info(" | ".join(info_lines))

            res_img = draw_result(frame, outs, car_to_img, height, info_lines)
            writer.write(res_img)
            frame_count += 1

            calibrator.update(outs)
            if frame_count % CALIB_UPDATE_INTERVAL == 0:
                device_from_calib_euler = calibrator.get_smooth_rpy().astype(np.float32)
                height = calibrator.height
                transforms["img"] = get_warp_matrix(
                    device_from_calib_euler, main_K, False
                ).astype(np.float32)
                transforms["big_img"] = get_warp_matrix(
                    device_from_calib_euler, main_K, True
                ).astype(np.float32)
                car_to_img = (
                    main_K
                    @ get_view_frame_from_calib_frame(*device_from_calib_euler, 0)[
                        :, :3
                    ]
                )

        capture.release()
        writer.release()

        if frame_count > 1:
            logger.info(
                f"frames: {frame_count}, "
                f"average processing time {total_time / (frame_count - 1):.1f} ms"
            )
        roll, pitch, yaw = calibrator.get_smooth_rpy()
        logger.info(
            f"calibration ({calibrator.cal_status}): --roll {roll:.6f} --pitch {pitch:.6f} "
            f"--yaw {yaw:.6f} --height {calibrator.height:.4f} "
            f"--valid_blocks {calibrator.valid_blocks}"
        )
        logger.info(f"saved at : {savepath}")

    logger.info("Script finished successfully.")


def main():
    if args.model_type == "big":
        weight_path, model_path = WEIGHT_BIG_PATH, MODEL_BIG_PATH
    else:
        weight_path, model_path = WEIGHT_PATH, MODEL_PATH
    check_and_download_models(weight_path, model_path, REMOTE_PATH)

    if not args.onnx:
        net = ailia.Net(model_path, weight_path, env_id=args.env_id)
    else:
        import onnxruntime

        cuda = 0 < ailia.get_gpu_environment_id()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if cuda
            else ["CPUExecutionProvider"]
        )
        net = onnxruntime.InferenceSession(weight_path, providers=providers)

    recognize_from_video(net)


if __name__ == "__main__":
    main()
