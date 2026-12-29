"""A singular value decomposition that checks its own answer.

On one of our machines (macOS, PyTorch 2.10) torch.linalg.svd sometimes returned wrong factors without
raising an error. Every decomposition in this repository goes through `svd`, which verifies the result
and tries another solver if it is wrong. Importing this module also makes platos_key use it.
"""

import numpy as np
import platos_key.maps as maps
import scipy.linalg
import torch

TOLERANCE = 1e-8


def _is_correct(A, U, S, Vh):
    if not all(torch.isfinite(x).all() for x in (U, S, Vh)):
        return False
    eye = torch.eye(len(S), dtype=A.dtype)
    rebuilt = ((U * S) @ Vh - A).norm() <= TOLERANCE * A.norm()
    orthonormal = max((U.T @ U - eye).abs().max(), (Vh @ Vh.T - eye).abs().max()) <= TOLERANCE
    return bool(rebuilt and orthonormal)


def svd(A):
    """Thin SVD in float64 on the CPU: A = U diag(S) Vh."""
    A = A.detach().cpu().double()
    solvers = (
        lambda: torch.linalg.svd(A, full_matrices=False),
        lambda: np.linalg.svd(A.numpy(), full_matrices=False),
        lambda: scipy.linalg.svd(A.numpy(), full_matrices=False, lapack_driver="gesvd"),
    )
    for solve in solvers:
        try:
            U, S, Vh = (torch.as_tensor(np.ascontiguousarray(x)) for x in solve())
        except (torch.linalg.LinAlgError, np.linalg.LinAlgError):
            continue
        if _is_correct(A, U, S, Vh):
            return U, S, Vh
    raise maps.LinAlgCheckError(f"no solver gave a correct SVD of a {tuple(A.shape)} matrix")


maps.svd_checked = svd

_f64 = maps.f64


def _f64_on_cpu(x, device=None):
    """Apple GPUs have no float64, so maps are fitted and applied on the CPU there."""
    if x.device.type == "mps" or str(device).startswith("mps"):
        return _f64(x.cpu(), "cpu")
    return _f64(x, device)


maps.f64 = _f64_on_cpu
