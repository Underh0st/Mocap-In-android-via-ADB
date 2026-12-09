import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mocap.clip import (ClipData, ClipProcessor, VideoReader, estimate_calibration, fill_gaps,
                        find_tpose, fuse, median_bone_lengths, runs, smooth_quats, smooth_track,
                        torso_rotation, unflip)
from mocap.config import Config
from mocap.enhancer import OneEuro
from mocap.export import load_session
from mocap.skeleton import BONE_NAMES, MIRROR_PERM, q_rotate
from mocap.synthetic import animated, fake_pose, rot_x, tpose_landmarks
from mocap.unity_export import clip_payload, write_unity_clip


def synthetic_clip(seconds=4.0, fps=30.0, tpose_s=1.0, noise=0.004, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fps)) / fps
    n = len(t)
    world = np.zeros((n, 33, 3))
    img = np.zeros((n, 33, 3))
    for i, ti in enumerate(t):
        w = tpose_landmarks() if ti < tpose_s else animated(ti)
        world[i] = w + rng.normal(scale=noise, size=w.shape)
        img[i] = fake_pose(w, ti, 16 / 9).image_lm
    vis = np.full((n, 33), 0.95)
    return ClipData(t=t, valid=np.ones(n, bool), image_lm=img, world=world, vis=vis, conf=vis.copy(),
                    hands=np.full((n, 2, 21, 3), np.nan), face_q=np.full((n, 4), np.nan),
                    face_blend=np.zeros((n, 0)), face_names=[], aspect=16 / 9, fps=fps, rotation=0,
                    size=(640, 360))


def test_runs():
    assert runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    assert runs(np.array([1, 1], bool)) == [(0, 2)]
    assert runs(np.array([], bool)) == []


def test_fill_gaps_interpolates_short_gaps_only():
    t = np.arange(20) / 10.0
    x = np.stack([t, 2 * t], axis=1)[:, None, :].repeat(2, axis=1)
    ok = np.ones((20, 2), bool)
    ok[5:8, 0] = False
    ok[2:18, 1] = False
    x_bad = x.copy()
    x_bad[~ok] = 99.0
    out, filled = fill_gaps(x_bad, ok, t, max_gap=0.5)
    assert filled[5:8, 0].all() and not filled[:5, 0].any()
    assert np.allclose(out[5:8, 0], x[5:8, 0])
    assert not filled[:, 1].any()
    assert np.all(out[2:18, 1] == 99.0)


def test_zero_phase_smoothing_has_no_lag():
    fps = 60.0
    t = np.arange(240) / fps
    clean = np.sin(2 * np.pi * 0.8 * t)[:, None]
    noisy = clean + np.random.default_rng(3).normal(scale=0.05, size=clean.shape)
    out = smooth_track(noisy, t, min_cutoff=1.5, beta=0.3)
    f = OneEuro(1.5, 0.3)
    causal = np.array([f(x, 1 / fps) for x in noisy])
    core = slice(30, -30)
    assert np.abs(out[core] - clean[core]).mean() < 0.5 * np.abs(causal[core] - clean[core]).mean()
    lags = range(-10, 11)
    corr = [np.dot(np.roll(out[:, 0], k)[core], clean[core, 0]) for k in lags]
    assert abs(list(lags)[int(np.argmax(corr))]) <= 1


def test_smooth_quats_keep_unit_norm_and_hemisphere():
    t = np.arange(50) / 30.0
    ang = np.linspace(0, 1.2, 50)
    q = np.stack([np.sin(ang / 2), np.zeros(50), np.zeros(50), np.cos(ang / 2)], axis=1)
    q[1::2] *= -1
    out = smooth_quats(q, t, np.ones(50, bool), 3.0, 0.5)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
    assert np.all(np.sum(out[1:] * out[:-1], axis=1) > 0)


def test_unflip_roundtrip_and_fuse():
    rng = np.random.default_rng(5)
    img = rng.uniform(0.2, 0.8, size=(33, 3))
    world = rng.normal(size=(33, 3))
    vis = rng.uniform(0.5, 1, size=33)
    flipped = img[MIRROR_PERM].copy()
    flipped[:, 0] = 1 - flipped[:, 0]
    det_f = (flipped, world[MIRROR_PERM] * [-1, 1, 1], vis[MIRROR_PERM], None)
    back = unflip(det_f)
    assert np.allclose(back[0], img) and np.allclose(back[1], world) and np.allclose(back[2], vis)
    a = (img, world, vis, None)
    b = (img + 0.01, world + 0.02, vis, None)
    outlier = (img + 0.5, world + 3.0, vis, None)
    fused = fuse([a, b, outlier, None])
    assert np.allclose(fused[1], world + 0.01, atol=1e-9)
    assert fuse([None, None]) is None


def test_torso_rotation_detects_upside_down():
    w = tpose_landmarks()
    up = fake_pose(w, 0, 1.0).image_lm
    vis = np.ones(33)
    assert torso_rotation(up, vis, 100, 100) == 0
    down = up.copy()
    down[:, :2] = 1 - down[:, :2]
    assert torso_rotation(down, vis, 100, 100) == 180
    side = up.copy()
    side[:, 0], side[:, 1] = 1 - up[:, 1], up[:, 0]
    assert torso_rotation(side, vis, 100, 100) in (90, 270)


def test_bone_lengths_and_calibration_from_clip():
    d = synthetic_clip()
    lengths = median_bone_lengths(d.world, d.vis, d.valid)
    ref = tpose_landmarks()
    for (p, c), L in lengths.items():
        assert abs(L - np.linalg.norm(ref[c] - ref[p])) < 0.02
    tilted = d.world @ rot_x(np.radians(12)).T
    cal = estimate_calibration(tilted, d.vis, d.valid, lengths)
    up = (tilted[0, 11] + tilted[0, 12]) / 2 - (tilted[0, 23] + tilted[0, 24]) / 2
    fixed = q_rotate(cal.G, up / np.linalg.norm(up))
    assert fixed[1] > np.cos(np.radians(3))
    assert 0.6 < cal.leg_len_user < 1.1


def test_find_tpose_segment():
    d = synthetic_clip(tpose_s=1.0)
    idx = find_tpose(d.world, d.vis, d.valid)
    assert idx is not None and d.t[idx[-1]] < 1.0
    d2 = synthetic_clip(tpose_s=0.0)
    assert find_tpose(d2.world, d2.vis, d2.valid) is None


def test_solve_synthetic_clip_end_to_end():
    d = synthetic_clip(seconds=3.0)
    cfg = Config()
    c = cfg.clip
    c.export_fbx = False
    c.foot_lock = False
    with tempfile.TemporaryDirectory() as tmp:
        import mocap.export as ex
        old = ex.RECORDINGS_DIR
        ex.RECORDINGS_DIR = Path(tmp)
        try:
            res = ClipProcessor(cfg).solve(d, "synthetic")
        finally:
            ex.RECORDINGS_DIR = old
        assert res.calibration.startswith("T-pose")
        assert res.frames == len(d.t) and res.unity is not None
        sess = load_session(res.npz)
        assert sess["rot"].shape == (len(d.t), len(BONE_NAMES), 4)
        assert np.allclose(np.linalg.norm(sess["rot"], axis=-1), 1, atol=1e-6)
        payload = json.loads(Path(res.unity).read_text())
        assert payload["frameCount"] == len(d.t)
        assert len(payload["rotations"]) == payload["frameCount"] * len(BONE_NAMES) * 4


def test_unity_payload_resamples_and_fills_bones():
    n = 40
    t = np.cumsum(np.r_[0, np.random.default_rng(1).uniform(0.02, 0.05, n - 1)])
    rot = np.tile([0.0, 0, 0, 1], (n, 3, 1))
    sess = {"t": t, "root": np.zeros((n, 3)), "rot": rot, "bones": np.array(["Hips", "Spine", "Spine1"]),
            "face": np.full((n, 2), 0.5), "face_names": np.array(["jawOpen", "eyeBlinkLeft"])}
    p = clip_payload(sess, fps=30)
    assert p["bones"] == BONE_NAMES
    assert p["frameCount"] == int(np.floor((t[-1] - t[0]) * 30)) + 1
    assert len(p["face"]) == p["frameCount"] * 2 and abs(p["face"][0] - 0.5) < 1e-6
    assert len(p["root"]) == p["frameCount"] * 3


def _write_video(path, frames=12, size=(160, 120), fps=24):
    import av
    out = av.open(str(path), "w")
    st = out.add_stream("mpeg4", rate=fps)
    st.width, st.height = size
    st.pix_fmt = "yuv420p"
    for i in range(frames):
        img = np.full((size[1], size[0], 3), (i * 10) % 255, np.uint8)
        for p in st.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
            out.mux(p)
    for p in st.encode():
        out.mux(p)
    out.close()


def test_video_reader_timestamps():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v.mp4"
        _write_video(path)
        r = VideoReader(path)
        items = list(r)
        r.close()
        assert len(items) == 12
        ts = np.array([t for t, _ in items])
        assert np.all(np.diff(ts) > 0) and abs(np.median(np.diff(ts)) - 1 / 24) < 1e-3
        assert items[0][1].shape == (120, 160, 3)


def test_unity_export_file():
    d = synthetic_clip(seconds=1.0, tpose_s=0)
    import mocap.export as ex
    with tempfile.TemporaryDirectory() as tmp:
        old = ex.RECORDINGS_DIR
        ex.RECORDINGS_DIR = Path(tmp)
        try:
            cfg = Config()
            cfg.clip.export_fbx = False
            cfg.clip.export_unity = False
            res = ClipProcessor(cfg).solve(d, "u")
            out = write_unity_clip(res.npz)
        finally:
            ex.RECORDINGS_DIR = old
        assert out.name == "u.mocap.json"
        p = json.loads(out.read_text())
        assert p["format"] == "mocap-adb-clip" and p["fps"] == 30.0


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
