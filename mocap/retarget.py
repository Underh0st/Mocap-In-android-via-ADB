from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .config import CALIBRATION_FILE, FaceCfg, HandsCfg, RetargetCfg
from .enhancer import OneEuro
from .skeleton import (BONE_NAMES, cross3, BONES, END_SITES, FINGER_NAMES, FINGERS, FRAME_BONES,
                       HAND_CHAIN, LIMB_BONES, LM, Q_ID, REST_AUX, REST_JOINTS, normalize,
                       q_align_frames, q_between, q_conj, q_mul, q_rotate, q_slerp, q_to_matrix,
                       rest_dir)

KEY_LMS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
UPPER_LMS = [0, 11, 12, 13, 14, 15, 16, 23, 24]
LEG_LMS = [25, 26, 27, 28]
LM_ES = {0: "cabeza", 11: "hombro izquierdo", 12: "hombro derecho", 13: "codo izquierdo",
         14: "codo derecho", 15: "mano izquierda", 16: "mano derecha", 23: "cadera izquierda",
         24: "cadera derecha", 25: "rodilla izquierda", 26: "rodilla derecha",
         27: "pie izquierdo", 28: "pie derecho"}
FOOT_JOINTS = ["LeftFoot", "LeftToeBase", "LeftToeEnd", "RightFoot", "RightToeBase", "RightToeEnd"]
CAL_FRAME_BONES = ["Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot"]
_FINGER_SET = set(FINGER_NAMES)
BODY_BONES = [b for b in BONES if b[0] not in _FINGER_SET]


def _axis_angle(axis, deg):
    a = normalize(np.asarray(axis, dtype=np.float64))
    h = np.radians(deg) / 2
    return np.array([a[0] * np.sin(h), a[1] * np.sin(h), a[2] * np.sin(h), np.cos(h)])


RELAX = {}
for _s, _sg in (("Left", -1.0), ("Right", 1.0)):
    for _f in FINGERS:
        for _i, _deg in zip((1, 2, 3), (6, 12, 8) if _f == "Thumb" else (14, 20, 12)):
            RELAX[f"{_s}Hand{_f}{_i}"] = _axis_angle([0, 0, _sg], _deg)


def _hand_rest_frame(side):
    mcp = np.mean([REST_JOINTS[f"{side}Hand{f}1"] for f in ("Index", "Middle", "Ring", "Pinky")], axis=0)
    return (normalize(mcp - REST_JOINTS[side + "Hand"]),
            normalize(REST_JOINTS[side + "HandIndex1"] - REST_JOINTS[side + "HandPinky1"]))


HAND_REST = {s: _hand_rest_frame(s) for s in ("Left", "Right")}


def twist_about(q, axis):
    a = normalize(axis)
    p = np.dot(q[:3], a) * a
    t = np.array([p[0], p[1], p[2], q[3]])
    n = np.linalg.norm(t)
    return t / n if n > 1e-9 else Q_ID.copy()


def solve_fingers(D: dict, hands: dict, weights: dict, wrist_weight: float = 0.8,
                  twist_split: float = 0.5):
    for side in ("Left", "Right"):
        hb = side + "Hand"
        H = hands.get(side)
        w = weights.get(side, 0.0) if H is not None else 0.0
        if H is not None and w > 0:
            tail = np.mean(H[[5, 9, 13, 17]], axis=0) - H[0]
            Dh = q_align_frames(*HAND_REST[side], tail, H[5] - H[17])
            D[hb] = q_slerp(D[hb], Dh, w * wrist_weight)
        fa = side + "ForeArm"
        if twist_split > 0:
            r = q_mul(q_conj(D[fa]), D[hb])
            tw = twist_about(r, rest_dir(hb))
            D[fa] = q_mul(D[fa], q_slerp(Q_ID, tw, twist_split))
        for f in FINGERS:
            chain = HAND_CHAIN[f]
            for i in (1, 2, 3):
                name = f"{side}Hand{f}{i}"
                parent = hb if i == 1 else f"{side}Hand{f}{i - 1}"
                relaxed = q_mul(D[parent], RELAX[name])
                if H is not None and w > 0:
                    cur = H[chain[i]] - H[chain[i - 1]]
                    rd = q_rotate(D[parent], rest_dir(name))
                    tracked = q_mul(q_between(rd, cur), D[parent])
                    D[name] = q_slerp(relaxed, tracked, w)
                else:
                    D[name] = relaxed
    return D


CHAR_LEG = float(np.linalg.norm(REST_JOINTS["LeftUpLeg"] - REST_JOINTS["LeftLeg"])
                 + np.linalg.norm(REST_JOINTS["LeftLeg"] - REST_JOINTS["LeftFoot"]))


@dataclass
class RetargetFrame:
    t: float
    root: np.ndarray
    rotations: dict
    joints: dict
    quality: float
    face: dict | None = None

    def to_message(self, include_joints=True) -> dict:
        msg = {
            "t": round(self.t, 4),
            "q": round(self.quality, 1),
            "root": [round(float(v), 4) for v in self.root],
            "rot": {k: [round(float(c), 5) for c in v] for k, v in self.rotations.items()},
        }
        if self.face:
            msg["face"] = {k: round(float(v), 3) for k, v in self.face.items()}
        if include_joints:
            msg["joints"] = {k: [round(float(c), 4) for c in v] for k, v in self.joints.items()}
        return msg


@dataclass
class Calibration:
    G: np.ndarray = field(default_factory=lambda: Q_ID.copy())
    frame_rest: dict = field(default_factory=dict)
    limb_lengths: dict = field(default_factory=dict)
    root_ref: dict = field(default_factory=dict)
    leg_len_user: float = 0.85
    height_est: float = 1.7
    face_rest: list | None = None

    def to_json(self) -> dict:
        return {
            "G": self.G.tolist(),
            "frame_rest": {k: [v[0].tolist(), v[1].tolist()] for k, v in self.frame_rest.items()},
            "limb_lengths": {f"{p}-{c}": L for (p, c), L in self.limb_lengths.items()},
            "root_ref": self.root_ref, "leg_len_user": self.leg_len_user,
            "height_est": self.height_est, "face_rest": self.face_rest,
        }

    @classmethod
    def from_json(cls, d: dict) -> "Calibration":
        c = cls()
        c.G = np.array(d["G"], dtype=np.float64)
        c.frame_rest = {k: (np.array(v[0]), np.array(v[1])) for k, v in d["frame_rest"].items()}
        c.limb_lengths = {tuple(int(i) for i in k.split("-")): float(L)
                          for k, L in d["limb_lengths"].items()}
        c.root_ref = d.get("root_ref", {})
        c.leg_len_user = float(d.get("leg_len_user", 0.85))
        c.height_est = float(d.get("height_est", 1.7))
        c.face_rest = d.get("face_rest")
        return c

    def save(self, path=CALIBRATION_FILE):
        path.write_text(json.dumps(self.to_json(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path=CALIBRATION_FILE) -> "Calibration | None":
        if not path.exists():
            return None
        try:
            return cls.from_json(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            return None


def user_joints(P: np.ndarray):
    lh, rh, ls, rs = P[LM.L_HIP], P[LM.R_HIP], P[LM.L_SH], P[LM.R_SH]
    hips = (lh + rh) / 2
    neck = (ls + rs) / 2
    torso = neck - hips
    ears = (P[LM.L_EAR] + P[LM.R_EAR]) / 2
    head_lat = P[LM.L_EAR] - P[LM.R_EAR]
    fwd = P[LM.NOSE] - ears
    face_up = (P[2] + P[5]) / 2 - (P[9] + P[10]) / 2
    face_up = normalize(normalize(face_up) + 0.125 * normalize(fwd))
    up_head = normalize(normalize(cross3(fwd, head_lat)) + 0.6 * face_up)
    if np.linalg.norm(up_head) < 0.5:
        up_head = normalize(torso)
    J = {
        "Hips": hips,
        "Spine": hips + 0.2 * torso,
        "Spine1": hips + 0.6 * torso,
        "Neck": neck,
        "Head": neck + 0.5 * (ears - neck),
    }
    J["HeadTop"] = J["Head"] + up_head * 0.18
    for side, sh, el, wr, pk, ix, hp, kn, an, he, ft in (
            ("Left", ls, P[13], P[15], P[17], P[19], lh, P[25], P[27], P[29], P[31]),
            ("Right", rs, P[14], P[16], P[18], P[20], rh, P[26], P[28], P[30], P[32])):
        J[side + "Shoulder"] = neck + 0.17 * (sh - neck)
        J[side + "Arm"] = sh
        J[side + "ForeArm"] = el
        J[side + "Hand"] = wr
        J[side + "HandEnd"] = (pk + ix) / 2
        J[side + "UpLeg"] = hp
        J[side + "Leg"] = kn
        J[side + "Foot"] = an
        J[side + "ToeBase"] = he + 0.72 * (ft - he)
        J[side + "ToeEnd"] = ft
    aux = {
        "hip_lat": lh - rh,
        "sh_lat": ls - rs,
        "mid_lat": normalize(lh - rh) + normalize(ls - rs),
        "head_lat": head_lat,
        "l_hand_fwd": P[LM.L_INDEX] - P[LM.L_PINKY],
        "r_hand_fwd": P[LM.R_INDEX] - P[LM.R_PINKY],
        "l_shin_up": P[LM.L_KNEE] - P[LM.L_ANK],
        "r_shin_up": P[LM.R_KNEE] - P[LM.R_ANK],
    }
    return J, aux


def frame_vectors(bone, J, aux):
    pk, sk = FRAME_BONES[bone]
    tail = J[[b for b in BONES if b[0] == bone][0][2]] - J[bone]
    return (tail if pk == "tail" else aux[pk]), (tail if sk == "tail" else aux[sk])


def rest_frame_vectors(bone):
    pk, sk = FRAME_BONES[bone]
    tail = rest_dir(bone)
    return (tail if pk == "tail" else REST_AUX[pk]), (tail if sk == "tail" else REST_AUX[sk])


def solve_rotations(J, aux, frame_rest: dict | None = None) -> dict:
    D = {}
    for name, parent, tail in BODY_BONES:
        cur = J[tail] - J[name]
        pq = D[parent] if parent else Q_ID
        if name in FRAME_BONES:
            cp, cs = frame_vectors(name, J, aux)
            rp, rs = (frame_rest[name] if frame_rest and name in frame_rest
                      else rest_frame_vectors(name))
            D[name] = q_align_frames(rp, rs, cp, cs)
        elif np.linalg.norm(cur) < 1e-6:
            D[name] = pq
        else:
            rd = q_rotate(pq, rest_dir(name))
            D[name] = q_mul(q_between(rd, cur), pq)
    return D


def _fill_missing(D: dict) -> dict:
    if len(D) == len(BONES):
        return D
    D = dict(D)
    for name, parent, _ in BONES:
        if name not in D:
            D[name] = D[parent] if parent else Q_ID.copy()
    return D


def forward_kinematics(D: dict, root: np.ndarray) -> dict:
    D = _fill_missing(D)
    J = {}
    for name, parent, _tail in BONES:
        J[name] = root.copy() if parent is None else \
            J[parent] + q_rotate(D[parent], REST_JOINTS[name] - REST_JOINTS[parent])
    for end, b in END_SITES.items():
        J[end] = J[b] + q_rotate(D[b], REST_JOINTS[end] - REST_JOINTS[b])
    return J


def two_bone_ik(a, target, l1, l2, pole):
    d = target - a
    dist = float(np.clip(np.linalg.norm(d), 1e-4, (l1 + l2) * 0.999))
    dn = normalize(d)
    cos_a = np.clip((l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist), -1, 1)
    p = pole - np.dot(pole, dn) * dn
    p = normalize(p) if np.linalg.norm(p) > 1e-6 else normalize(cross3(dn, [1.0, 0, 0]))
    knee = a + dn * l1 * cos_a + p * l1 * np.sqrt(1 - cos_a ** 2)
    return knee, a + dn * dist


def _torso_units(img_lm, aspect):
    sh = (img_lm[11, :2] + img_lm[12, :2]) / 2
    hp = (img_lm[23, :2] + img_lm[24, :2]) / 2
    d = (sh - hp) * np.array([aspect, 1.0])
    return float(np.linalg.norm(d)), hp


def tpose_check(world: np.ndarray, conf: np.ndarray) -> str | None:
    missing = [LM_ES[i] for i in UPPER_LMS if conf[i] < 0.4]
    if missing:
        return "No se ve: " + ", ".join(missing) + ". Aléjate o recoloca el teléfono"
    lat = normalize(world[LM.L_SH] - world[LM.R_SH])
    for wr, sh, sgn, nm in ((LM.L_WR, LM.L_SH, 1, "izquierdo"), (LM.R_WR, LM.R_SH, -1, "derecho")):
        ang = np.degrees(np.arccos(np.clip(np.dot(normalize(world[wr] - world[sh]), sgn * lat), -1, 1)))
        if ang > 35:
            return f"No es T-pose: brazo {nm} a {ang:.0f}° de la horizontal"
    return None


class Retargeter:
    def __init__(self, cfg: RetargetCfg, mirror: bool = False, hands_cfg: HandsCfg | None = None,
                 face_cfg: FaceCfg | None = None):
        self.cfg = cfg
        self.face_cfg = face_cfg or FaceCfg()
        self._face_w = 0.0
        self._face_last = None
        self.hands_cfg = hands_cfg or HandsCfg()
        self._hand_w = {"Left": 0.0, "Right": 0.0}
        self._hand_last = {"Left": None, "Right": None}
        self.mirror = mirror
        self.calibration: Calibration | None = Calibration.load()
        self._root_filter = OneEuro(min_cutoff=0.8, beta=2.0)
        self.smooth_root = True
        self._auto_ref = None
        self._t_prev = None
        self._lock = {"Left": None, "Right": None}
        self._lock_w = {"Left": 0.0, "Right": 0.0}
        self._prev_ankle = {"Left": None, "Right": None}

    def reset(self):
        self._root_filter.reset()
        self._auto_ref = None
        self._t_prev = None
        self._lock = {"Left": None, "Right": None}
        self._prev_ankle = {"Left": None, "Right": None}

    def calibrate(self, samples: list, aspect: float, save: bool = True,
                  face_samples: list | None = None) -> tuple[Calibration, str]:
        if len(samples) < 5:
            raise ValueError("Muy pocos frames con persona detectada")
        W = np.median(np.stack([s.world for s in samples]), axis=0)
        W_raw = np.median(np.stack([s.world_raw for s in samples]), axis=0)
        conf = np.median(np.stack([getattr(s, "conf_raw", s.conf) for s in samples]), axis=0)
        IMG = np.median(np.stack([s.image_lm for s in samples]), axis=0)
        reason = tpose_check(W, conf)
        if reason:
            raise ValueError(reason)
        legs_ok = all(conf[i] >= 0.4 for i in LEG_LMS)
        hips = (W[23] + W[24]) / 2
        neck = (W[11] + W[12]) / 2
        lat_all = normalize(W[23] - W[24]) + normalize(W[11] - W[12])
        G = q_align_frames(neck - hips, lat_all, np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
        R = q_to_matrix(G)
        P = W @ R.T
        J, aux = user_joints(P)
        cal = Calibration(G=G)
        for b in CAL_FRAME_BONES:
            if not legs_ok and "Foot" in b:
                continue
            p, s = frame_vectors(b, J, aux)
            cal.frame_rest[b] = (normalize(p), normalize(s))
        cal.limb_lengths = {b: float(np.linalg.norm(W_raw[b[1]] - W_raw[b[0]])) for b in LIMB_BONES
                            if conf[b[0]] >= 0.5 and conf[b[1]] >= 0.5}
        tu, hp = _torso_units(IMG, aspect)
        cal.root_ref = {"hips_img": hp.tolist(), "torso_units": tu,
                        "torso_m": float(np.linalg.norm(neck - hips)), "aspect": aspect}
        torso_m = float(np.linalg.norm(neck - hips))
        if legs_ok:
            legs = [np.linalg.norm(W_raw[a] - W_raw[b]) + np.linalg.norm(W_raw[b] - W_raw[c])
                    for a, b, c in ((23, 25, 27), (24, 26, 28))]
            cal.leg_len_user = float(np.mean(legs))
            cal.height_est = float(np.linalg.norm(J["HeadTop"] - (J["LeftFoot"] + J["RightFoot"]) / 2) + 0.08)
        else:
            cal.leg_len_user = 1.55 * torso_m
            cal.height_est = float(np.linalg.norm(J["HeadTop"] - J["Hips"]) + cal.leg_len_user + 0.08)
        if face_samples:
            qs = [q_mul(G, self._face_canon(q)) for q in face_samples]
            ref = qs[0]
            acc = np.sum([q if np.dot(q, ref) >= 0 else -q for q in qs], axis=0)
            cal.face_rest = (acc / np.linalg.norm(acc)).tolist()
        self.calibration = cal
        if save:
            cal.save()
        self.reset()
        tilt = np.degrees(2 * np.arccos(np.clip(abs(G[3]), 0, 1)))
        warn = "" if legs_ok else " · piernas fuera de cuadro: estimadas por proporciones"
        return cal, (f"Calibrado: altura≈{cal.height_est:.2f} m, pierna={cal.leg_len_user:.2f} m, "
                     f"corrección de cámara {tilt:.1f}°{warn}")

    def _face_canon(self, q):
        q = np.asarray(q, dtype=np.float64)
        return np.array([q[0], -q[1], -q[2], q[3]]) if self.mirror else q

    def _apply_face(self, D: dict, face, G, dt):
        q = getattr(face, "q", None)
        if q is not None:
            q = self._face_canon(q)
            if G is not None:
                q = q_mul(G, q)
            cal = self.calibration
            if cal is not None and cal.face_rest is not None:
                q = q_mul(q, q_conj(np.asarray(cal.face_rest)))
            self._face_last = q
            self._face_w = min(1.0, self._face_w + dt / 0.2)
        else:
            self._face_w = max(0.0, self._face_w - dt / 0.5)
            if self._face_w == 0.0:
                self._face_last = None
        self.head_debug = {"pose": D["Head"].copy(),
                            "face": None if self._face_last is None else self._face_last.copy()}
        if self._face_last is None:
            return
        w = self._face_w * self.face_cfg.head_weight
        D["Head"] = q_slerp(D["Head"], self._face_last, w)
        r = q_mul(q_conj(D["Spine1"]), D["Head"])
        neck = q_mul(D["Spine1"], q_slerp(Q_ID, r, self.face_cfg.neck_share))
        D["Neck"] = q_slerp(D["Neck"], neck, w)

    def _hands_input(self, hands: dict | None, G, dt):
        cur = {}
        for side, r in (hands or {}).items():
            pts = np.asarray(getattr(r, "pts", r), dtype=np.float64)
            if self.mirror:
                side = "Right" if side == "Left" else "Left"
                pts = pts * np.array([-1.0, 1, 1])
            if G is not None:
                pts = pts @ q_to_matrix(G).T
            cur[side] = pts
        out = {}
        for side in ("Left", "Right"):
            if side in cur:
                self._hand_last[side] = cur[side]
                self._hand_w[side] = min(1.0, self._hand_w[side] + dt / 0.15)
            else:
                self._hand_w[side] = max(0.0, self._hand_w[side] - dt / 0.4)
                if self._hand_w[side] == 0.0:
                    self._hand_last[side] = None
            if self._hand_last[side] is not None:
                out[side] = self._hand_last[side]
        return out

    def process(self, pose, aspect: float, hands: dict | None = None, face=None) -> RetargetFrame:
        cal = self.calibration
        t = pose.t
        dt = 1 / 30 if self._t_prev is None else max(1e-3, t - self._t_prev)
        self._t_prev = t
        P = pose.world
        frame_rest = None
        if cal is not None:
            P = P @ q_to_matrix(cal.G).T
            frame_rest = cal.frame_rest
        J, aux = user_joints(P)
        D = solve_rotations(J, aux, frame_rest)
        self._apply_face(D, face, cal.G if cal is not None else None, dt)
        H = self._hands_input(hands, cal.G if cal is not None else None, dt)
        solve_fingers(D, H, self._hand_w, self.hands_cfg.wrist_weight, self.hands_cfg.twist_split)

        rest_hips = REST_JOINTS["Hips"]
        offs = np.zeros(3)
        leg_user = cal.leg_len_user if cal else 0.85
        scale = CHAR_LEG / max(leg_user, 0.3)
        if self.cfg.root_motion != "off":
            tu, hp = _torso_units(pose.image_lm, aspect)
            if cal and cal.root_ref:
                ref = cal.root_ref
            else:
                if self._auto_ref is None and tu > 1e-3:
                    self._auto_ref = {"hips_img": hp.tolist(), "torso_units": tu,
                                      "torso_m": float(np.linalg.norm(J["Neck"] - J["Hips"]))}
                ref = self._auto_ref
            if ref and tu > 1e-3:
                mpu = ref["torso_m"] / ref["torso_units"]
                k = ref["torso_units"] / tu
                h0 = np.array(ref["hips_img"])
                x = (hp[0] - h0[0]) * aspect * mpu * k
                y = -(hp[1] - h0[1]) * mpu * k
                z = 0.0
                if self.cfg.root_motion == "xyz":
                    f_units = (aspect / 2) / np.tan(np.radians(self.cfg.camera_hfov_deg) / 2)
                    z0 = f_units * ref["torso_m"] / ref["torso_units"]
                    z = z0 * (1 - k)
                if self.mirror:
                    x = -x
                offs = np.array([x, y, z])
                if self.smooth_root:
                    offs = self._root_filter(offs, dt)
                offs = offs * scale

        root = rest_hips + np.array([offs[0], 0.0, offs[2]])
        Jc = forward_kinematics(D, root)
        if self.cfg.floor_lock:
            min_y = min(Jc[j][1] for j in FOOT_JOINTS)
            lift = max(0.0, offs[1] - 0.06) if self.cfg.allow_jump else 0.0
            root[1] += -min_y + lift
        else:
            root[1] += offs[1]
        Jc = forward_kinematics(D, root)

        if self.cfg.foot_lock:
            if self._foot_ik(D, Jc, dt):
                Jc = forward_kinematics(D, root)
        else:
            self._lock = {"Left": None, "Right": None}

        quality = float(np.mean(np.clip(pose.conf[KEY_LMS], 0, 1)) * 100)
        blend = getattr(face, "blend", None) if self.face_cfg.blendshapes else None
        if blend and self.mirror:
            from .face import mirror_blend
            blend = mirror_blend(blend)
        return RetargetFrame(t, root, D, Jc, quality, blend or None)

    def _foot_ik(self, D, Jc, dt) -> bool:
        changed = False
        for side in ("Left", "Right"):
            ankle = Jc[side + "Foot"]
            prev = self._prev_ankle[side]
            speed = 0.0 if prev is None else float(np.linalg.norm(ankle - prev) / dt)
            self._prev_ankle[side] = ankle.copy()
            low = min(Jc[side + "Foot"][1] - 0.08, Jc[side + "ToeBase"][1]) < 0.04
            lock = self._lock[side]
            if lock is None:
                if speed < 0.25 and low:
                    self._lock[side] = ankle.copy()
                    self._lock_w[side] = 0.0
                continue
            hip = Jc[side + "UpLeg"]
            l1 = float(np.linalg.norm(REST_JOINTS[side + "Leg"] - REST_JOINTS[side + "UpLeg"]))
            l2 = float(np.linalg.norm(REST_JOINTS[side + "Foot"] - REST_JOINTS[side + "Leg"]))
            if speed > 0.7 or not low or np.linalg.norm(lock - hip) > 0.98 * (l1 + l2):
                self._lock[side] = None
                continue
            self._lock_w[side] = min(1.0, self._lock_w[side] + dt / 0.15)
            target = ankle + (lock - ankle) * self._lock_w[side]
            knee, target = two_bone_ik(hip, target, l1, l2, Jc[side + "Leg"] - (hip + ankle) / 2
                                       + np.array([0, 0, 0.05]))
            ul, lg = side + "UpLeg", side + "Leg"
            D[ul] = q_mul(q_between(q_rotate(D["Hips"], rest_dir(ul)), knee - hip), D["Hips"])
            D[lg] = q_mul(q_between(q_rotate(D[ul], rest_dir(lg)), target - knee), D[ul])
            changed = True
        return changed


def local_rotations(D: dict) -> dict:
    D = _fill_missing(D)
    out = {}
    for name, parent, _ in BONES:
        out[name] = D[name] if parent is None else q_mul(q_conj(D[parent]), D[name])
    return out


assert len(BONE_NAMES) == len(BONES)
