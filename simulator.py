import numpy as np
from scipy.linalg import expm

# Try importing Numba (for fast Wigner)
USE_NUMBA = True
try:
    from numba import njit, prange
except ImportError:
    USE_NUMBA = False

# -------------------- Helper Functions --------------------
def destroy(d):
    a = np.zeros((d, d), dtype=complex)
    for n in range(1, d):
        a[n - 1, n] = np.sqrt(n)
    return a

def number_operator(d):
    return np.diag(np.arange(d))

def build_floquet(mode, d, chi, K, t_kick, T, J=0.0):
    """
    mode: 'single' or 'coupled'
    For coupled it will build a symmetric two-mode system with dimension d^2.
    """
    if mode == 'single':
        a = destroy(d)
        n = number_operator(d)
        eye = np.eye(d, dtype=complex)
        H_kerr = chi * (n @ (n - eye))
        H_kick = K * (a + a.conj().T)
        U_kick = expm(-1j * H_kick * t_kick)
        U_free = expm(-1j * H_kerr * (T - t_kick))
        U = U_kick @ U_free
        return U, [a], [n], d

    elif mode == 'coupled':
        I_d = np.eye(d, dtype=complex)
        a = destroy(d)
        a1 = np.kron(a, I_d)
        a2 = np.kron(I_d, a)

        n1 = np.kron(number_operator(d), I_d)
        n2 = np.kron(I_d, number_operator(d))

        D = d * d
        I_D = np.eye(D, dtype=complex)
        H_kerr = chi * (n1 @ (n1 - I_D) + n2 @ (n2 - I_D))
        H_couple = J * (a1.conj().T @ a2 + a2.conj().T @ a1)
        H_kick = K * (a1 + a1.conj().T + a2 + a2.conj().T)
        U_kick = expm(-1j * H_kick * t_kick)
        U_free = expm(-1j * (H_kerr + H_couple) * (T - t_kick))
        U = U_kick @ U_free
        return U, [a1, a2], [n1, n2], D

    else:
        raise ValueError("Unknown mode")


############## SIMULATOR ############
class Simulator:
    def __init__(self):
        self.mode = 'single'
        self.d = 12
        self.chi = 0.12
        self.K = 3.0
        self.T = 1.0
        self.t_kick = 0.05
        self.J = 0.0
        self.WIGNER_NX = 100
        self.WIGNER_NY = 100
        self.WIGNER_FPS = 10
        self.reset_and_build()

    def reset_and_build(self):
        self.U, self.a_ops, self.n_ops, self.dim = build_floquet(
            self.mode, self.d, self.chi, self.K, self.t_kick, self.T, self.J
        )
        if self.mode == 'single':
            psi = np.zeros((self.dim,), dtype=complex)
            psi[2], psi[4] = 1.0, 1.0
            self.psi = psi / np.linalg.norm(psi)
        else:
            psi = np.zeros((self.dim,), dtype=complex)
            idx = lambda i, j: i * self.d + j
            psi[idx(2, 2)], psi[idx(4, 1)] = 1.0, 1.0
            self.psi = psi / np.linalg.norm(psi)

        self.time_index = 0
        self.xs = []
        self.history_psi = []
        self.running = False
        self.wigner_cache = None
        self.last_wigner_time = 0.0

    def step_one_period(self):
        """Evolve psi by one Floquet period, record expectation of X."""
        if self.U is None or self.psi is None:
            return
        self.psi = self.U @ self.psi
        # record <X> (use first mode's operator even if coupled)
        Xop = (self.a_ops[0] + self.a_ops[0].conj().T) / np.sqrt(2.0)
        xval = np.vdot(self.psi, Xop @ self.psi).real
        self.xs.append(xval)
        self.history_psi.append(self.psi.copy())
        self.time_index += 1
        if len(self.xs) > 2000:
            self.xs = self.xs[-1000:]
            self.history_psi = self.history_psi[-1000:]
############## WIGNER CALCULATION #############
if USE_NUMBA:
    from numba import prange, njit

    @njit(parallel=True, fastmath=True)
    def compute_wigner_numba(D_dag_mats, psi, parity):
        ny, nx, d, _ = D_dag_mats.shape
        W = np.zeros((ny, nx), dtype=np.float64)
        for iy in prange(ny):
            for ix in range(nx):
                acc = 0.0
                for i in range(d):
                    prob = 0.0j
                    for j in range(d):
                        prob += D_dag_mats[iy, ix, i, j] * psi[j]
                    acc += parity[i] * (prob.real**2 + prob.imag**2)
                W[iy, ix] = (2.0 / np.pi) * acc
        return W
else:
    def compute_wigner_numba(D_dag_mats, psi, parity):
        ny, nx, d, _ = D_dag_mats.shape
        W = np.zeros((ny, nx))
        for iy in range(ny):
            for ix in range(nx):
                vec = D_dag_mats[iy, ix] @ psi
                W[iy, ix] = (2.0 / np.pi) * np.dot(parity, np.abs(vec)**2)
        return W

def reduced_state_eigs_from_full(psi_full, d):
    psi_mat = psi_full.reshape((d, d))
    rho1 = psi_mat @ psi_mat.conj().T
    eigvals, eigvecs = np.linalg.eigh(rho1)
    return [(eigvals[k].real, eigvecs[:, k]) for k in range(len(eigvals)) if eigvals[k] > 1e-10]

def compute_wigner_mixed_from_full_psi(psi_full, D_mats, parity):
    d = int(np.sqrt(len(psi_full)))
    W_total = np.zeros((D_mats.shape[0], D_mats.shape[1]))
    for p, vec in reduced_state_eigs_from_full(psi_full, d):
        Wv = compute_wigner_numba(D_mats, vec, parity)
        W_total += p * Wv
    return W_total

# -------------------- FFT / Time-Crystal Detector --------------------
def compute_fft(xs, T):
    if len(xs) < 16:
        return np.array([]), np.array([])
    arr = np.array(xs[-256:])
    arr -= np.mean(arr)
    N = len(arr)
    freqs = np.fft.rfftfreq(N, d=1.0)
    mags = np.abs(np.fft.rfft(arr * np.hanning(N)))
    return freqs, mags

def score_time_crystal(xs, T):
    freqs, mags = compute_fft(xs, T)
    if freqs.size == 0:
        return 0.0
    fund_idx = np.argmax(mags)
    dom_freq = freqs[fund_idx]
    sub_idx = np.argmin(np.abs(freqs - 0.5))
    score = mags[sub_idx] / (mags[fund_idx] + 1e-12)
    return score
