import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mocap.config import EnhancerCfg, RetargetCfg
from mocap.enhancer import PoseEnhancer
from mocap.export import write_bvh
from mocap.retarget import (Retargeter, forward_kinematics, local_rotations,
                            solve_rotations, user_joints)
from mocap.retarget import BODY_BONES
BODY = [b[0] for b in BODY_BONES]
from mocap.skeleton import (BONE_NAMES, LIMB_BONES, Q_ID, REST_JOINTS, euler_zxy_deg,
                            q_between, q_from_euler_zxy_deg, q_from_matrix, q_mul, q_rotate,
                            q_to_matrix)
from mocap.synthetic import animated, fake_pose, rot_x, rot_y, rot_z, rotate_chain, tpose_landmarks


def qdist(a, b):
    return np.degrees(2 * np.arccos(np.clip(abs(np.dot(a, b)), 0, 1)))


def new_retargeter():
    r = Retargeter(RetargetCfg(root_motion="off", floor_lock=False))
    r.calibration = None
    return r


def test_quaternion_basics():
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        assert qdist(q_from_matrix(q_to_matrix(q)), q) < 1e-4
        v = rng.normal(size=3)
        assert np.allclose(q_to_matrix(q) @ v, q_rotate(q, v))
        z, x, y = euler_zxy_deg(q)
        assert qdist(q_from_euler_zxy_deg(z, x, y), q) < 1e-3
        a, b = rng.normal(size=3), rng.normal(size=3)
        assert np.allclose(q_rotate(q_between(a, b), a / np.linalg.norm(a)), b / np.linalg.norm(b), atol=1e-6)
    assert np.allclose(q_rotate(q_between([1, 0, 0], [-1, 0, 0]), [1, 0, 0]), [-1, 0, 0], atol=1e-6)


def test_tpose_gives_identity():
    J, aux = user_joints(tpose_landmarks())
    D = solve_rotations(J, aux)
    for b in BODY:
        assert qdist(D[b], Q_ID) < 0.5, (b, qdist(D[b], Q_ID))


def test_global_yaw_propagates():
    M = rot_y(np.radians(90))
    J, aux = user_joints(tpose_landmarks() @ M.T)
    D = solve_rotations(J, aux)
    q = q_from_matrix(M)
    for b in BODY:
        assert qdist(D[b], q) < 0.5, b


def test_arm_down():
    P = rotate_chain(tpose_landmarks(), 11, [13, 15, 17, 19, 21], rot_z(np.radians(-90)))
    J, aux = user_joints(P)
    D = solve_rotations(J, aux)
    d = q_rotate(D["LeftArm"], [1, 0, 0])
    assert np.allclose(d, [0, -1, 0], atol=1e-3)
    assert qdist(D["RightArm"], Q_ID) < 0.5


def test_fk_rest():
    D = {b: Q_ID.copy() for b in BONE_NAMES}
    J = forward_kinematics(D, REST_JOINTS["Hips"])
    for k, v in J.items():
        assert np.allclose(v, REST_JOINTS[k]), k


def test_fk_matches_directions():
    P = animated(1.3)
    J, aux = user_joints(P)
    D = solve_rotations(J, aux)
    Jc = forward_kinematics(D, REST_JOINTS["Hips"])
    for b in ["LeftForeArm", "RightArm", "LeftLeg"]:
        tail = {"LeftForeArm": "LeftHand", "RightArm": "RightForeArm", "LeftLeg": "LeftFoot"}[b]
        user = (J[tail] - J[b]) / np.linalg.norm(J[tail] - J[b])
        char = (Jc[tail] - Jc[b]) / np.linalg.norm(Jc[tail] - Jc[b])
        assert np.dot(user, char) > 0.999, b


def test_calibration_removes_camera_tilt():
    r = new_retargeter()
    tilt = rot_x(np.radians(12)) @ rot_y(np.radians(15))
    samples = [fake_pose(tpose_landmarks() @ tilt.T, t=i / 30) for i in range(20)]
    cal, msg = r.calibrate(samples, 4 / 3, save=False)
    assert "Calibrado" in msg
    fr = r.process(fake_pose(tpose_landmarks() @ tilt.T, t=1.0), 4 / 3)
    for b in BODY:
        assert qdist(fr.rotations[b], Q_ID) < 1.0, (b, qdist(fr.rotations[b], Q_ID))


def test_calibration_rejects_non_tpose():
    r = new_retargeter()
    P = rotate_chain(tpose_landmarks(), 11, [13, 15, 17, 19, 21], rot_z(np.radians(-80)))
    try:
        r.calibrate([fake_pose(P, i / 30) for i in range(10)], 4 / 3, save=False)
    except ValueError as e:
        assert "T-pose" in str(e)
    else:
        raise AssertionError("debería rechazar")


def test_calibration_without_feet():
    r = new_retargeter()
    samples = []
    for i in range(10):
        p = fake_pose(tpose_landmarks(), i / 30)
        p.conf_raw = np.ones(33)
        p.conf_raw[[25, 26, 27, 28, 29, 30, 31, 32]] = 0.1
        samples.append(p)
    cal, msg = r.calibrate(samples, 4 / 3, save=False)
    assert "estimadas" in msg and "LeftFoot" not in cal.frame_rest
    assert (25, 27) not in cal.limb_lengths and (11, 13) in cal.limb_lengths
    p = fake_pose(tpose_landmarks(), 0)
    p.conf_raw = np.ones(33)
    p.conf_raw[15] = 0.1
    try:
        r.calibrate([p] * 10, 4 / 3, save=False)
    except ValueError as e:
        assert "mano izquierda" in str(e)
    else:
        raise AssertionError("debería indicar la mano que falta")


def test_floor_lock():
    r = Retargeter(RetargetCfg(root_motion="off", floor_lock=True))
    r.calibration = None
    fr = r.process(fake_pose(animated(0.7), 0.0), 4 / 3)
    lowest = min(fr.joints[j][1] for j in ["LeftFoot", "LeftToeBase", "LeftToeEnd", "RightFoot",
                                           "RightToeBase", "RightToeEnd"])
    assert abs(lowest) < 1e-6


def test_enhancer_reduces_jitter_and_keeps_lengths():
    enh = PoseEnhancer(EnhancerCfg(mlp=False))
    rng = np.random.default_rng(0)
    base = tpose_landmarks()
    outs, raws = [], []
    for i in range(240):
        noisy = base + rng.normal(0, 0.015, base.shape)
        out, conf = enh.process(noisy, np.ones(33), i / 30)
        if i > 60:
            outs.append(out)
            raws.append(noisy)
    jit_raw = np.std(np.diff(np.array(raws), axis=0))
    jit_out = np.std(np.diff(np.array(outs), axis=0))
    assert jit_out < jit_raw * 0.35, (jit_raw, jit_out)
    for p, c in LIMB_BONES:
        Ls = [np.linalg.norm(o[c] - o[p]) for o in outs]
        assert np.std(Ls) < 0.005, (p, c, np.std(Ls))
    enh.set_bone_lengths({b: float(np.linalg.norm(base[b[1]] - base[b[0]])) for b in LIMB_BONES})
    for i in range(30):
        out, _ = enh.process(base + rng.normal(0, 0.015, base.shape), np.ones(33), 9 + i / 30)
        for p, c in LIMB_BONES:
            assert abs(np.linalg.norm(out[c] - out[p]) - np.linalg.norm(base[c] - base[p])) < 1e-6


def test_enhancer_occlusion_hold():
    enh = PoseEnhancer(EnhancerCfg(mlp=False))
    base = tpose_landmarks()
    for i in range(30):
        enh.process(base, np.ones(33), i / 30)
    conf = np.ones(33)
    conf[15] = 0.0
    out, c = enh.process(base + [0, 0, 0] , conf, 31 / 30)
    assert np.linalg.norm(out[15] - base[15]) < 0.05
    assert c[15] < 0.5


def test_bvh_roundtrip():
    r = new_retargeter()
    T, roots, rots = [], [], []
    for i in range(40):
        fr = r.process(fake_pose(animated(i / 30), i / 30), 4 / 3)
        T.append(fr.t)
        roots.append(fr.root)
        rots.append(np.stack([fr.rotations[b] for b in BONE_NAMES]))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "t.bvh"
        write_bvh(path, np.array(T), np.array(roots), np.array(rots), fps=30, scale=100)
        txt = path.read_text()
    assert "ROOT Hips" in txt and "Frames: 40" in txt
    lines = txt.split("MOTION")[1].strip().splitlines()
    vals = np.array(lines[2].split(), dtype=float)
    n_ch = 6 + 3 * (len(BONE_NAMES) - 1)
    assert len(vals) == n_ch
    order = []
    children = {}
    for name, parent, _ in __import__("mocap.skeleton", fromlist=["BONES"]).BONES:
        children.setdefault(parent, []).append(name)

    def walk(b):
        order.append(b)
        for c in children.get(b, []):
            walk(c)
    walk("Hips")
    k = order.index("LeftForeArm")
    z, x, y = vals[6 + 3 * (k - 1): 9 + 3 * (k - 1)] if k > 0 else vals[3:6]
    q_bvh = q_from_euler_zxy_deg(z, x, y)
    D0 = {b: rots[0][i] for i, b in enumerate(BONE_NAMES)}
    q_ref = local_rotations(D0)["LeftForeArm"]
    assert qdist(q_bvh, q_ref) < 0.05


def test_local_rotations_compose():
    J, aux = user_joints(animated(2.0))
    D = solve_rotations(J, aux)
    L = local_rotations(D)
    acc = q_mul(q_mul(q_mul(L["Hips"], L["Spine"]), L["Spine1"]), L["LeftShoulder"])
    assert qdist(acc, D["LeftShoulder"]) < 1e-3


def test_smart_filter_keeps_limbs():
    import cv2
    from mocap.config import SegmentationCfg
    from mocap.segmentation import Segmenter
    cfg = SegmentationCfg(model="none", protect_body=True)
    seg = Segmenter(cfg)
    p = fake_pose(tpose_landmarks())
    h, w = 480, 640
    img = np.full((h, w, 3), 200, np.uint8)
    torso_only = np.zeros((h, w), np.float32)
    x0, x1 = int(p.image_lm[12, 0] * w), int(p.image_lm[11, 0] * w)
    y0, y1 = int(p.image_lm[11, 1] * h), int(p.image_lm[23, 1] * h)
    torso_only[y0:y1, x0:x1] = 1.0
    mask = seg.compute(img, 0, torso_only, (p.image_lm, p.conf_raw))
    assert mask is not None
    vals = Segmenter.sample(mask, p.image_lm)
    for i in (15, 16, 27, 28, 0):
        assert vals[i] > 0.8, (i, vals[i])
    assert mask[5, 5] < 0.05 and mask[h - 5, w - 5] < 0.05
    out = seg.apply(img, mask)
    assert abs(int(out[5, 5, 0]) - 128) < abs(200 - 128)
    assert Segmenter(cfg).compute(img, 0, torso_only, None) is None
    cfg2 = SegmentationCfg(model="none", protect_body=False)
    strict = Segmenter(cfg2).compute(img, 0, torso_only)
    assert Segmenter.sample(strict, p.image_lm)[15] < 0.2
    del cv2


def _hand_points(side="Left", bend_index_deg=0.0):
    from mocap.skeleton import HAND_CHAIN
    H = np.zeros((21, 3))
    H[0] = REST_JOINTS[side + "Hand"]
    for f, chain in HAND_CHAIN.items():
        for i, idx in enumerate(chain):
            H[idx] = REST_JOINTS[f"{side}Hand{f}{i + 1}"]
    if bend_index_deg:
        M = rot_z(np.radians(-bend_index_deg if side == "Left" else bend_index_deg))
        piv = H[5].copy()
        H[6:9] = (H[6:9] - piv) @ M.T + piv
    return H - H[0] + [0.3, 0.1, 0.0]


def test_fingers_follow_hand_landmarks():
    r = new_retargeter()
    for k in range(12):
        fr = r.process(fake_pose(tpose_landmarks(), t=k / 30), 4 / 3,
                       {"Left": _hand_points("Left", 90), "Right": _hand_points("Right")})
    J = fr.joints
    d = normalize_v(J["LeftHandIndex2"] - J["LeftHandIndex1"])
    assert np.dot(d, [0, -1, 0]) > 0.98, d
    d = normalize_v(J["LeftHandMiddle2"] - J["LeftHandMiddle1"])
    assert np.dot(d, [1, 0, 0]) > 0.98, d
    d = normalize_v(J["RightHandIndex2"] - J["RightHandIndex1"])
    assert np.dot(d, [-1, 0, 0]) > 0.98, d
    assert qdist(fr.rotations["LeftHand"], Q_ID) < 2.0
    for k in range(20):
        fr = r.process(fake_pose(tpose_landmarks(), t=1 + k / 30), 4 / 3, None)
    d = normalize_v(fr.joints["LeftHandIndex4"] - fr.joints["LeftHandIndex1"])
    assert 0.6 < np.dot(d, [1, 0, 0]) < 0.97, d


def test_face_drives_head_and_neck():
    from types import SimpleNamespace
    from mocap.face import _view_correction, mirror_blend
    assert np.allclose(_view_correction(320, 240, 640, 480, 65), np.eye(3))
    yaw = q_from_matrix(rot_y(np.radians(30)))
    r = new_retargeter()
    for k in range(15):
        fr = r.process(fake_pose(tpose_landmarks(), t=k / 30), 4 / 3, None,
                       SimpleNamespace(q=yaw, blend={"jawOpen": 0.7, "eyeBlinkLeft": 1.0}))
    h = qdist(fr.rotations["Head"], Q_ID)
    assert 25 < h < 31, h
    n = qdist(fr.rotations["Neck"], Q_ID)
    assert 6 < n < 14, n
    assert fr.face["jawOpen"] == 0.7
    msg = fr.to_message()
    assert msg["face"]["eyeBlinkLeft"] == 1.0
    assert mirror_blend({"eyeBlinkLeft": 1.0})["eyeBlinkRight"] == 1.0
    r2 = new_retargeter()
    samples = [fake_pose(tpose_landmarks(), t=i / 30) for i in range(10)]
    cal, msg = r2.calibrate(samples, 4 / 3, save=False, face_samples=[yaw] * 10)
    assert cal.face_rest is not None
    for k in range(15):
        fr = r2.process(fake_pose(tpose_landmarks(), t=k / 30), 4 / 3, None, SimpleNamespace(q=yaw, blend={}))
    assert qdist(fr.rotations["Head"], Q_ID) < 1.5
    r3 = new_retargeter()
    r3.mirror = True
    for k in range(15):
        fr = r3.process(fake_pose(tpose_landmarks(), t=k / 30), 4 / 3, None, SimpleNamespace(q=yaw, blend={}))
    fwd = q_rotate(fr.rotations["Head"], [0, 0, 1.0])
    assert fwd[0] < -0.3, fwd


def normalize_v(v):
    return v / np.linalg.norm(v)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:
                fails += 1
                print("FAIL", name, repr(e))
    sys.exit(1 if fails else 0)
