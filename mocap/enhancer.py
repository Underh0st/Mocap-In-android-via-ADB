from __future__ import annotations

from collections import deque

import numpy as np

from .config import EnhancerCfg
from .skeleton import LIMB_BONES, LIMB_PARENT, LM, N_LM


class OneEuro:
    def __init__(self, min_cutoff=1.0, beta=0.5, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, dt):
        if self.x is None or dt <= 0:
            self.x = x.copy()
            self.dx = np.zeros_like(x)
            return x
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x

    def reset(self):
        self.x = None


class ConstVelKalman:
    def __init__(self, n: int, q: float, r: float):
        self.n, self.q, self.r = n, q, r
        self.p = None
        self.v = np.zeros(n)
        self.P00 = np.ones(n)
        self.P01 = np.zeros(n)
        self.P11 = np.ones(n)

    def reset(self):
        self.p = None

    def step(self, z, r_scale, measured, dt, damping=0.9):
        if self.p is None:
            self.p = z.copy()
            self.v[:] = 0
            self.P00[:] = self.r
            self.P01[:] = 0
            self.P11[:] = 1.0
            return self.p.copy()
        q = self.q
        self.p = self.p + self.v * dt
        self.v = np.where(measured, self.v, self.v * damping)
        P00 = self.P00 + 2 * dt * self.P01 + dt * dt * self.P11 + q * dt ** 3 / 3
        P01 = self.P01 + dt * self.P11 + q * dt ** 2 / 2
        P11 = self.P11 + q * dt
        R = self.r * r_scale
        S = P00 + R
        K0 = P00 / S
        K1 = P01 / S
        y = z - self.p
        jump = measured & (np.abs(y) > 0.6)
        upd = measured
        self.p = np.where(upd, self.p + K0 * y, self.p)
        self.v = np.where(upd, self.v + K1 * y, self.v)
        nP00 = np.where(upd, (1 - K0) * P00, P00)
        nP01 = np.where(upd, (1 - K0) * P01, P01)
        nP11 = np.where(upd, P11 - K1 * P01, P11)
        self.P00, self.P01, self.P11 = nP00, nP01, np.maximum(nP11, 1e-6)
        if jump.any():
            self.p = np.where(jump, z, self.p)
            self.v = np.where(jump, 0.0, self.v)
        return self.p.copy()


_NEUTRAL_DOWN = np.array([0.0, -1.0, 0.0])


class PoseEnhancer:
    def __init__(self, cfg: EnhancerCfg):
        self.cfg = cfg
        self.kf = ConstVelKalman(N_LM * 3, cfg.kalman_q, cfg.kalman_r)
        self.euro = OneEuro(cfg.min_cutoff, cfg.beta, cfg.d_cutoff)
        self.t_prev = None
        self.occluded_for = np.zeros(N_LM)
        self.last_rel = {}
        self.signs = {b: 1.0 for b in LIMB_BONES}
        self.len_samples = {b: deque(maxlen=120) for b in LIMB_BONES}
        self.calibrated_lengths: dict | None = None
        self.mlp = None
        self._mlp_hist: deque = deque(maxlen=8)
        if cfg.mlp:
            from .enhancer_mlp import load_default
            self.mlp = load_default()

    def reset(self):
        self.kf.reset()
        self.euro.reset()
        self.t_prev = None
        self.occluded_for[:] = 0
        self.last_rel.clear()
        self._mlp_hist.clear()

    def set_bone_lengths(self, lengths: dict | None):
        self.calibrated_lengths = lengths

    def bone_length(self, bone) -> float | None:
        if self.calibrated_lengths and bone in self.calibrated_lengths:
            return self.calibrated_lengths[bone]
        s = self.len_samples[bone]
        return float(np.median(s)) if len(s) >= 10 else None

    def process(self, world: np.ndarray, conf: np.ndarray, t: float):
        cfg = self.cfg
        dt = 1 / 30 if self.t_prev is None else float(np.clip(t - self.t_prev, 1e-3, 0.25))
        if self.t_prev is not None and t - self.t_prev > 1.0:
            self.reset()
            dt = 1 / 30
        self.t_prev = t
        x = world.astype(np.float64).copy()
        visible = conf >= cfg.visibility_threshold

        if self.mlp is not None:
            self._mlp_hist.append(x.copy())
            if len(self._mlp_hist) >= self.mlp.window:
                x = self.mlp.apply(np.stack(list(self._mlp_hist)[-self.mlp.window:]))

        for b in LIMB_BONES:
            if conf[b[0]] > 0.8 and conf[b[1]] > 0.8:
                self.len_samples[b].append(float(np.linalg.norm(x[b[1]] - x[b[0]])))

        if cfg.kalman:
            vis3 = np.repeat(np.clip(conf, 0.05, 1.0), 3)
            meas3 = np.repeat(visible, 3)
            x = self.kf.step(x.reshape(-1), 1.0 / vis3 ** 2, meas3, dt).reshape(N_LM, 3)

        self.occluded_for = np.where(visible, 0.0, self.occluded_for + dt)
        for c, p in LIMB_PARENT.items():
            if visible[c] and visible[p]:
                self.last_rel[c] = x[c] - x[p]
            elif self.occluded_for[c] > cfg.occlusion_hold_s and c in self.last_rel:
                rel = self.last_rel[c]
                k = min(1.0, dt / max(cfg.occlusion_relax_s, 1e-3))
                L = np.linalg.norm(rel)
                rel = (1 - k) * rel + k * _NEUTRAL_DOWN * L
                rel = rel / (np.linalg.norm(rel) + 1e-9) * L
                self.last_rel[c] = rel
                x[c] = x[p] + rel
        if cfg.one_euro:
            x = self.euro(x, dt)
        if cfg.predict_ms > 0 and cfg.kalman and self.kf.p is not None:
            x = x + self.kf.v.reshape(N_LM, 3) * (cfg.predict_ms / 1000.0)
        if cfg.depth_stabilize:
            x = self._stabilize_depth(x)
        conf_out = np.where(visible, conf, conf * np.exp(-self.occluded_for))
        return x, conf_out

    def _stabilize_depth(self, x: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        out = x.copy()
        for b in LIMB_BONES:
            p, c = b
            L = self.bone_length(b)
            if not L:
                out[c] = out[p] + (x[c] - x[p])
                continue
            d = x[c] - x[p]
            dxy = d[:2].copy()
            n = np.linalg.norm(dxy)
            if n > 0.999 * L:
                dxy *= 0.999 * L / n
                n = 0.999 * L
            dz_mag = np.sqrt(max(L * L - n * n, 0.0))
            if abs(d[2]) > cfg.depth_hysteresis * L:
                self.signs[b] = 1.0 if d[2] > 0 else -1.0
            w = cfg.depth_lock
            dz = w * self.signs[b] * dz_mag + (1 - w) * d[2]
            v = np.array([dxy[0], dxy[1], dz])
            v *= L / (np.linalg.norm(v) + 1e-9)
            out[c] = out[p] + v
        for c in (LM.L_THUMB, LM.R_THUMB):
            p = LIMB_PARENT[c]
            out[c] = out[p] + (x[c] - x[p])
        return out
