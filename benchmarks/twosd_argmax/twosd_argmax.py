"""Serial twoSD selection with the solver's existing pool and GPU cut aggregation."""

import ctypes as ct
from pathlib import Path

import numpy as np

from src.argmax_operation import ArgmaxOperation


def _load_library():
    lib = ct.CDLL(str(Path(__file__).with_name("libtwosd.so")))
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    indices = np.ctypeslib.ndpointer(dtype=np.int64, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.twosd_init.argtypes = [ct.c_int] * 4 + [doubles]
    lib.twosd_init.restype = ct.c_void_p
    lib.twosd_update.argtypes = [ct.c_void_p, ct.c_size_t, indices, doubles, doubles, doubles]
    lib.twosd_update.restype = ct.c_int
    lib.twosd_select.argtypes = [ct.c_void_p, doubles, ct.c_size_t,
                                 ct.POINTER(ct.c_int64), indices, doubles]
    lib.twosd_select.restype = ct.c_int
    lib.twosd_free.argtypes = [ct.c_void_p]
    lib.twosd_free.restype = None
    return lib


class TwoSDArgmax(ArgmaxOperation):
    """Fixed RHS sample only. The shared Python LRU determines physical slot IDs."""

    def __init__(self, *, C, r_bar, **kwargs):
        super().__init__(C=C, r_bar=r_bar, **kwargs)
        if self.enable_optimality_check:
            raise ValueError("Matched twoSD selection requires exact LP solves")
        self._lib = _load_library()
        self._pool = None
        self._pending = {}
        self._C = C.astype(np.float64, copy=False)
        self._r_bar = r_bar
        self._lb = self.lb_y_full[self.bounded_mask]
        self._ub = self.ub_y_full[self.bounded_mask]

    def add_scenarios(self, new_short_r_delta):
        if self._pool or not 0 < len(new_short_r_delta) <= self.MAX_OMEGA:
            raise ValueError("Supply the complete fixed sample once")
        super().add_scenarios(new_short_r_delta)
        sample = np.ascontiguousarray(new_short_r_delta, dtype=np.float64)
        self._pool = self._lib.twosd_init(self.num_scenarios, self.MAX_PI, self.R_SPARSE_LEN,
                                          self.X_DIM, sample)
        if not self._pool:
            raise MemoryError("Could not initialize twoSD cache")
        return True

    def close(self):
        self._lib.twosd_free(self._pool)
        self._pool = None

    def add_pi(self, new_pi, new_rc, new_vbasis, new_cbasis):
        if not super().add_pi(new_pi, new_rc, new_vbasis, new_cbasis):
            return False
        # Reading the just-inserted (most recent) key preserves LRU order.
        slot = self.lru_manager[self._hash_basis_pair(new_vbasis, new_cbasis)]
        self._pending[slot] = (new_pi.copy(), new_rc.copy())
        return True

    def finalize_dual_additions(self):
        if not self._pending:
            return
        slots = np.array(sorted(self._pending), dtype=np.int64)
        pi = np.array([self._pending[i][0] for i in slots], dtype=np.float64)
        rc = np.array([self._pending[i][1] for i in slots], dtype=np.float64)
        # Same bound convention as ArgmaxOperation._find_optimal_basis_fast_path.
        intercept = pi @ self._r_bar - np.maximum(rc, 0) @ self._lb + np.maximum(-rc, 0) @ self._ub
        piC = np.ascontiguousarray((self._C.T @ pi.T).T)
        short_pi = np.ascontiguousarray(pi[:, self.r_sparse_indices_cpu])
        if not np.isfinite(intercept).all() or not np.isfinite(piC).all():
            raise ValueError("Nonfinite twoSD coefficients")
        status = self._lib.twosd_update(self._pool, len(slots), slots, short_pi, intercept, piC)
        if status:
            raise RuntimeError(f"twoSD cache update failed ({status})")
        self._pending.clear()

    def _select(self, x, subset, touch_lru):
        if not self._pool or not self.num_pi or self._pending:
            raise RuntimeError("Load scenarios and finalize the dual pool before selection")
        if x.shape != (self.X_DIM,):
            raise ValueError("Incorrect first-stage decision shape")
        padded_x = np.empty(self.X_DIM + 1)
        padded_x[0], padded_x[1:] = 0, x
        count, obs = self.num_scenarios, None
        if subset is not None:
            subset = np.ascontiguousarray(subset, dtype=np.int64)
            if subset.ndim != 1:
                raise ValueError("Expected a vector of scenario indices")
            count = len(subset)
            obs = subset.ctypes.data_as(ct.POINTER(ct.c_int64))
        indices = np.empty(count, dtype=np.int64)
        scores = np.empty(count, dtype=np.float64)
        status = self._lib.twosd_select(self._pool, padded_x, count, obs, indices, scores)
        if status:
            raise RuntimeError(f"twoSD selection failed ({status})")
        if touch_lru:
            self.update_lru_on_access(indices)
        return indices, scores

    def find_optimal_basis_fast(self, x, touch_lru=True):
        return self._select(x, None, touch_lru)

    def _find_optimal_basis_fast_path(self, x, scenario_indices, touch_lru=True):
        indices, scores = self._select(x, scenario_indices, touch_lru)
        return scores, indices, np.zeros(len(indices), dtype=bool)
