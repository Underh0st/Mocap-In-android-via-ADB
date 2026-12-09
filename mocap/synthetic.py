from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .skeleton import REST_JOINTS as R


def tpose_landmarks() -> np.ndarray:
    P = np.zeros((33, 3))
    head = R["Head"] + np.array([0, 0.02, 0])
    P[7] = head + [0.07, 0, 0]
    P[8] = head + [-0.07, 0, 0]
    P[0] = head + [0, 0, 0.10]
    for i, o in zip(range(1, 7), ([0.03, .03, .08], [.04, .03, .08], [.05, .03, .07],
                                  [-.03, .03, .08], [-.04, .03, .08], [-.05, .03, .07])):
        P[i] = head + o
    P[9], P[10] = head + [0.03, -0.05, 0.09], head + [-0.03, -0.05, 0.09]
    for s, sg in (("Left", 0), ("Right", 1)):
        P[11 + sg] = R[s + "Arm"]
        P[13 + sg] = R[s + "ForeArm"]
        P[15 + sg] = R[s + "Hand"]
        end = R[s + "HandEnd"]
        P[17 + sg] = end + [0, 0, -0.03]
        P[19 + sg] = end + [0, 0, 0.03]
        P[21 + sg] = R[s + "Hand"] + [0, 0, 0.05]
        P[23 + sg] = R[s + "UpLeg"]
        P[25 + sg] = R[s + "Leg"]
        P[27 + sg] = R[s + "Foot"]
        P[29 + sg] = R[s + "Foot"] * [1, 0, 1] + [0, 0.01, -0.05]
        P[31 + sg] = R[s + "ToeEnd"]
    hips = (P[23] + P[24]) / 2
    return P - hips


def rot_y(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def rot_x(a):
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def rotate_chain(P, pivot_idx, idxs, M):
    P = P.copy()
    piv = P[pivot_idx].copy()
    for i in idxs:
        P[i] = piv + (P[i] - piv) @ M.T
    return P


LEFT_ARM = [13, 15, 17, 19, 21]
RIGHT_ARM = [14, 16, 18, 20, 22]
LEFT_FOREARM = [15, 17, 19, 21]
RIGHT_FOREARM = [16, 18, 20, 22]


def animated(t: float) -> np.ndarray:
    P = tpose_landmarks()
    P = rotate_chain(P, 12, RIGHT_ARM, rot_z(np.radians(-60 + 50 * np.sin(t * 1.5))))
    P = rotate_chain(P, 11, LEFT_ARM, rot_z(np.radians(40)))
    P = rotate_chain(P, 13, LEFT_FOREARM, rot_z(np.radians(50 + 35 * np.sin(t * 6))))
    k = np.radians(25 + 25 * np.sin(t * 2))
    P = rotate_chain(P, 23, [25, 27, 29, 31], rot_x(-k * 0.6))
    P = rotate_chain(P, 25, [27, 29, 31], rot_x(k * 1.4))
    P = P @ rot_y(np.radians(20 * np.sin(t * 0.5))).T
    return P


def fake_pose(world: np.ndarray, t: float = 0.0, aspect: float = 4 / 3):
    img = np.zeros((33, 3))
    img[:, 0] = 0.5 + world[:, 0] * 0.25 / aspect
    img[:, 1] = 0.55 - world[:, 1] * 0.25
    return SimpleNamespace(world=world, world_raw=world, conf=np.ones(33), conf_raw=np.ones(33),
                           image_lm=img, t=t, mask=None)
