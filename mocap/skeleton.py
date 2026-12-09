from __future__ import annotations

import numpy as np

MP_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
]
N_LM = 33


class LM:
    NOSE = 0
    L_EAR, R_EAR = 7, 8
    L_SH, R_SH = 11, 12
    L_EL, R_EL = 13, 14
    L_WR, R_WR = 15, 16
    L_PINKY, R_PINKY = 17, 18
    L_INDEX, R_INDEX = 19, 20
    L_THUMB, R_THUMB = 21, 22
    L_HIP, R_HIP = 23, 24
    L_KNEE, R_KNEE = 25, 26
    L_ANK, R_ANK = 27, 28
    L_HEEL, R_HEEL = 29, 30
    L_FOOT, R_FOOT = 31, 32


_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
          (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
MIRROR_PERM = list(range(N_LM))
for _a, _b in _PAIRS:
    MIRROR_PERM[_a], MIRROR_PERM[_b] = _b, _a

DRAW_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (27, 31), (28, 30),
    (30, 32), (28, 32), (15, 19), (15, 17), (17, 19), (16, 20), (16, 18), (18, 20),
    (0, 7), (0, 8),
]

LIMB_BONES = [
    (11, 13), (13, 15), (15, 19), (15, 17),
    (12, 14), (14, 16), (16, 20), (16, 18),
    (23, 25), (25, 27), (27, 31), (27, 29),
    (24, 26), (26, 28), (28, 32), (28, 30),
]
LIMB_PARENT = {c: p for p, c in LIMB_BONES}
LIMB_PARENT.update({LM.L_THUMB: LM.L_WR, LM.R_THUMB: LM.R_WR})

BONES = [
    ("Hips", None, "Spine"),
    ("Spine", "Hips", "Spine1"),
    ("Spine1", "Spine", "Neck"),
    ("Neck", "Spine1", "Head"),
    ("Head", "Neck", "HeadTop"),
    ("LeftShoulder", "Spine1", "LeftArm"),
    ("LeftArm", "LeftShoulder", "LeftForeArm"),
    ("LeftForeArm", "LeftArm", "LeftHand"),
    ("LeftHand", "LeftForeArm", "LeftHandEnd"),
    ("RightShoulder", "Spine1", "RightArm"),
    ("RightArm", "RightShoulder", "RightForeArm"),
    ("RightForeArm", "RightArm", "RightHand"),
    ("RightHand", "RightForeArm", "RightHandEnd"),
    ("LeftUpLeg", "Hips", "LeftLeg"),
    ("LeftLeg", "LeftUpLeg", "LeftFoot"),
    ("LeftFoot", "LeftLeg", "LeftToeBase"),
    ("LeftToeBase", "LeftFoot", "LeftToeEnd"),
    ("RightUpLeg", "Hips", "RightLeg"),
    ("RightLeg", "RightUpLeg", "RightFoot"),
    ("RightFoot", "RightLeg", "RightToeBase"),
    ("RightToeBase", "RightFoot", "RightToeEnd"),
]

FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
HAND_CHAIN = {"Thumb": [1, 2, 3, 4], "Index": [5, 6, 7, 8], "Middle": [9, 10, 11, 12],
              "Ring": [13, 14, 15, 16], "Pinky": [17, 18, 19, 20]}
FINGER_BONES = []
for _side in ("Left", "Right"):
    for _f in FINGERS:
        for _i in (1, 2, 3):
            _n = f"{_side}Hand{_f}{_i}"
            _parent = f"{_side}Hand" if _i == 1 else f"{_side}Hand{_f}{_i - 1}"
            FINGER_BONES.append((_n, _parent, f"{_side}Hand{_f}{_i + 1}"))
BONES = BONES + FINGER_BONES
FINGER_NAMES = [b[0] for b in FINGER_BONES]
BONE_NAMES = [b[0] for b in BONES]
BONE_PARENT = {b[0]: b[1] for b in BONES}
BONE_TAIL = {b[0]: b[2] for b in BONES}
END_SITES = {"HeadTop": "Head", "LeftHandEnd": "LeftHand", "RightHandEnd": "RightHand",
             "LeftToeEnd": "LeftToeBase", "RightToeEnd": "RightToeBase"}
END_SITES.update({f"{s}Hand{f}4": f"{s}Hand{f}3" for s in ("Left", "Right") for f in FINGERS})

REST_JOINTS = {
    "Hips": (0.0, 1.00, 0.0),
    "Spine": (0.0, 1.10, 0.0),
    "Spine1": (0.0, 1.30, 0.0),
    "Neck": (0.0, 1.50, 0.0),
    "Head": (0.0, 1.60, 0.0),
    "HeadTop": (0.0, 1.78, 0.0),
    "LeftShoulder": (0.03, 1.45, 0.0),
    "LeftArm": (0.18, 1.45, 0.0),
    "LeftForeArm": (0.46, 1.45, 0.0),
    "LeftHand": (0.72, 1.45, 0.0),
    "LeftHandEnd": (0.82, 1.45, 0.0),
    "LeftUpLeg": (0.10, 0.95, 0.0),
    "LeftLeg": (0.10, 0.52, 0.0),
    "LeftFoot": (0.10, 0.08, 0.0),
    "LeftToeBase": (0.10, 0.01, 0.13),
    "LeftToeEnd": (0.10, 0.01, 0.20),
}
_W = np.array([0.72, 1.45, 0.0])
_FINGER_REST = {
    "Index": ((0.095, 0.0, 0.030), (0.040, 0.025, 0.020)),
    "Middle": ((0.097, 0.0, 0.008), (0.045, 0.028, 0.022)),
    "Ring": ((0.092, 0.0, -0.013), (0.042, 0.027, 0.021)),
    "Pinky": ((0.085, 0.0, -0.032), (0.032, 0.020, 0.018)),
}
for _f, (_base, _lens) in _FINGER_REST.items():
    _p = _W + np.array(_base)
    REST_JOINTS[f"LeftHand{_f}1"] = tuple(_p)
    for _i, _L in enumerate(_lens):
        _p = _p + np.array([_L, 0.0, 0.0])
        REST_JOINTS[f"LeftHand{_f}{_i + 2}"] = tuple(_p)
_p = _W + np.array([0.022, -0.008, 0.022])
_d = np.array([0.70, -0.15, 0.70]) / np.linalg.norm([0.70, -0.15, 0.70])
REST_JOINTS["LeftHandThumb1"] = tuple(_p)
for _i, _L in enumerate((0.040, 0.032, 0.026)):
    _p = _p + _d * _L
    REST_JOINTS[f"LeftHandThumb{_i + 2}"] = tuple(_p)
for _k in list(REST_JOINTS):
    if _k.startswith("Left"):
        x, y, z = REST_JOINTS[_k]
        REST_JOINTS["Right" + _k[4:]] = (-x, y, z)
REST_JOINTS = {k: np.array(v, dtype=np.float64) for k, v in REST_JOINTS.items()}

FRAME_BONES = {
    "Hips": ("hip_lat", "tail"),
    "Spine": ("tail", "mid_lat"),
    "Spine1": ("tail", "sh_lat"),
    "Head": ("tail", "head_lat"),
    "LeftHand": ("tail", "l_hand_fwd"),
    "RightHand": ("tail", "r_hand_fwd"),
    "LeftFoot": ("tail", "l_shin_up"),
    "RightFoot": ("tail", "r_shin_up"),
}
REST_AUX = {
    "hip_lat": np.array([1.0, 0, 0]), "mid_lat": np.array([1.0, 0, 0]),
    "sh_lat": np.array([1.0, 0, 0]), "head_lat": np.array([1.0, 0, 0]),
    "l_hand_fwd": np.array([0, 0, 1.0]), "r_hand_fwd": np.array([0, 0, 1.0]),
    "l_shin_up": np.array([0, 1.0, 0]), "r_shin_up": np.array([0, 1.0, 0]),
}


def rest_dir(bone: str) -> np.ndarray:
    return normalize(REST_JOINTS[BONE_TAIL[bone]] - REST_JOINTS[bone])


def bone_lengths(joints: dict) -> dict:
    return {b: float(np.linalg.norm(joints[BONE_TAIL[b]] - joints[b])) for b in BONE_NAMES}


def cross3(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def normalize(v, eps=1e-9):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])) if v.shape == (3,) else np.linalg.norm(v)
    return v / n if n > eps else v * 0.0


Q_ID = np.array([0.0, 0.0, 0.0, 1.0])


def q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def q_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def q_norm(q):
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else Q_ID.copy()


def q_rotate(q, v):
    u = np.asarray(q[:3])
    w = q[3]
    v = np.asarray(v, dtype=np.float64)
    t = 2.0 * cross3(u, v)
    return v + w * t + cross3(u, t)


def q_between(u, v):
    u = normalize(u)
    v = normalize(v)
    d = float(np.dot(u, v))
    if d < -0.999999:
        axis = cross3([1.0, 0, 0], u)
        if np.linalg.norm(axis) < 1e-6:
            axis = cross3([0, 1.0, 0], u)
        axis = normalize(axis)
        return np.array([axis[0], axis[1], axis[2], 0.0])
    c = cross3(u, v)
    return q_norm(np.array([c[0], c[1], c[2], 1.0 + d]))


def q_from_matrix(m):
    m = np.asarray(m)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    return q_norm(np.array(q))


def q_to_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def q_slerp(a, b, t):
    d = float(np.dot(a, b))
    if d < 0:
        b = -b
        d = -d
    if d > 0.9995:
        return q_norm(a + t * (b - a))
    th = np.arccos(d)
    return (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th)


def frame_matrix(primary, secondary):
    e1 = normalize(primary)
    s = np.asarray(secondary, dtype=np.float64)
    e2 = normalize(s - np.dot(s, e1) * e1)
    if np.linalg.norm(e2) < 1e-6:
        e2 = normalize(cross3(e1, [0, 0, 1.0]) if abs(e1[2]) < 0.9 else cross3(e1, [1.0, 0, 0]))
    e3 = cross3(e1, e2)
    return np.stack([e1, e2, e3], axis=1)


def q_align_frames(rest_p, rest_s, cur_p, cur_s):
    return q_from_matrix(frame_matrix(cur_p, cur_s) @ frame_matrix(rest_p, rest_s).T)


def euler_zxy_deg(q):
    m = q_to_matrix(q)
    x = np.arcsin(np.clip(m[2, 1], -1.0, 1.0))
    if abs(m[2, 1]) < 0.99999:
        y = np.arctan2(-m[2, 0], m[2, 2])
        z = np.arctan2(-m[0, 1], m[1, 1])
    else:
        y = 0.0
        z = np.arctan2(m[1, 0], m[0, 0])
    return np.degrees([z, x, y])


def q_from_euler_zxy_deg(z, x, y):
    def axis_q(axis, deg):
        h = np.radians(deg) / 2
        v = np.zeros(4)
        v[axis] = np.sin(h)
        v[3] = np.cos(h)
        return v
    return q_mul(q_mul(axis_q(2, z), axis_q(0, x)), axis_q(1, y))
