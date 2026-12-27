"""Pure-torch barrier functions (no Isaac Lab imports, so they can be unit-tested on their own).

Both return r_BF = h_dot + gamma * h with gamma = 1 (eq. 6), summed over joints, where h_dot = h'(q) * q_dot (eq. 9).
The *_parts variants return the two summands (h, h_dot) separately.
"""

import torch


def exp_barrier(q: torch.Tensor, q_dot: torch.Tensor, q_min: torch.Tensor, q_max: torch.Tensor, A: float, B: float):
    h, h_dot = exp_barrier_parts(q, q_dot, q_min, q_max, A, B)
    return h + h_dot


def quad_barrier(q: torch.Tensor, q_dot: torch.Tensor, q_min: torch.Tensor, q_max: torch.Tensor, A: float):
    h, h_dot = quad_barrier_parts(q, q_dot, q_min, q_max, A)
    return h + h_dot


def exp_barrier_parts(q, q_dot, q_min, q_max, A: float, B: float):
    """h_exp of eq. 8 (with the minus sign of the authors' code; the paper prints a "+" before the second exponential).

    h(q)  = A * (1 - e^{B(q - q_max)} - e^{B(q_min - q)})
    h'(q) = A * B * (e^{B(q_min - q)} - e^{B(q - q_max)})
    """
    e_hi = torch.exp(B * (q - q_max))
    e_lo = torch.exp(B * (q_min - q))
    h = A * (1.0 - e_hi - e_lo)
    dh_dq = A * B * (e_lo - e_hi)
    return torch.sum(h, dim=1), torch.sum(dh_dq * q_dot, dim=1)


def quad_barrier_parts(q, q_dot, q_min, q_max, A: float):
    """h_quad of eq. 7.

    h(q)  = A * (q - q_max) * (q_min - q)      (positive inside the bounds, zero on them, negative outside)
    h'(q) = A * (q_min + q_max - 2 q)
    """
    h = A * (q - q_max) * (q_min - q)
    dh_dq = A * (q_min + q_max - 2.0 * q)
    return torch.sum(h, dim=1), torch.sum(dh_dq * q_dot, dim=1)
