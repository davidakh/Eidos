"""How wrong the model was about its guess aka the measurements."""

import mlx.core as mx
import numpy as np

from .measurements import ROT, Z
from .models import all_configs

class RotatedNLL:
    def __init__(self, k_max: int):
        self.k = max(1, k_max)
        self.terms = all_configs(self.k)
        self.rot_re = mx.array(ROT.real.reshape(-1), dtype=mx.float32)
        self.rot_im = mx.array(ROT.imag.reshape(-1), dtype=mx.float32)

    def __call__(self, model, bases: mx.array, outs: mx.array) -> mx.array:
        b, n = bases.shape

        pos = mx.argsort((bases == Z).astype(mx.int32), axis=1)[:, : self.k]   
        b_pos = mx.take_along_axis(bases, pos, axis=1)                         
        o_pos = mx.take_along_axis(outs, pos, axis=1)                      

        hot = (pos[:, :, None] == mx.arange(n)[None, None, :]).astype(mx.float32)  
        filled = (self.terms[None].astype(mx.float32) @ hot).astype(outs.dtype)   
        touched = hot.sum(axis=1)[:, None, :].astype(outs.dtype)                  
        configs = outs[:, None, :] * (1 - touched) + filled      

        flat = b_pos[:, None, :] * 4 + o_pos[:, None, :] * 2 + self.terms[None]
        u_re, u_im = self.rot_re[flat], self.rot_im[flat]
        c_re, c_im = u_re[..., 0], u_im[..., 0]
        for j in range(1, self.k):
            c_re, c_im = (c_re * u_re[..., j] - c_im * u_im[..., j],
                          c_re * u_im[..., j] + c_im * u_re[..., j])

        logmod, phase = model.log_psi(configs)
        live = (mx.abs(c_re) + mx.abs(c_im)) > 1e-9
        logmod = mx.where(live, logmod, -1e30)
        m = mx.stop_gradient(logmod.max(axis=1, keepdims=True))
        w = mx.exp(logmod - m)
        cos, sin = mx.cos(phase), mx.sin(phase)
        a_re = (w * (c_re * cos - c_im * sin)).sum(axis=1)
        a_im = (w * (c_re * sin + c_im * cos)).sum(axis=1)
        log_prob = 2 * m.squeeze(1) + mx.log(mx.maximum(a_re**2 + a_im**2, 1e-30))
        return -log_prob

def fidelity(psi_true: np.ndarray, psi_model: np.ndarray) -> float:
    return float(abs(np.vdot(psi_true, psi_model)) ** 2)