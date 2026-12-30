"""
stage5m_r2_substrate.py -- SFIT Part V, r = 2 high-precision study, STAGE A (FROZEN). Substrate only, no carrier.

Estimates nu (crossings of all pairs per renewal) and V_k (long-run variance of the per-renewal token reward R_{n,k},
pooled over k, no mean subtraction -- the Stage 5J definitions) WITHOUT lag truncation, by batch means.
Same exact Part I renewal dynamics as the Stage 5J and 5M simulators: at each renewal one uniformly chosen defect gets a
uniform heading, then all defects relax over tau ~ Exp(3r); a pair crosses in that interval iff its x-gap changes sign,
at q* = -a/b in (q_e, 1) (q = exp(-elapsed time)); the token is sgn(y_A - y_B) at q*, R_A += token, R_B -= token.

Cutoffs. M = 25(1+3r) is computed in exact form (= 175 at r = 2). The Stage 5J code computed floor(25/(1-rho)) in
floating point, which returns 174.99999999999994 -> 174 at r = 2; that ACTUAL 5J cutoff, M_5J = 174, is used below only
where the Stage 5J estimator is reproduced.
Primary estimator (frozen):   V_K = c(0) + 2 sum_{m=1..K} c(m), K = 4M = 700 lags, c(m) = pooled E[R_{n,k} R_{n-m,k}]
                              without mean subtraction, by FFT.
Truncation-free check:        batch means V_BM(L) = mean of (block sum of R_{n,k})^2 / L, for L = 2^8..2^16.
Tail diagnostic:              lag-window sums W1 = sum_{m=1..25} c(m), W2 = sum_{m=26..M_5J} c(m), W3 = sum_{m=M_5J+1..K} c(m).
                              W3 is exactly what the Stage 5J estimator V_{M_5J} leaves out (V_K = V_{M_5J} + 2 W3).
These are diagnostics: agreement within statistical error does not certify that a smaller tail is absent.
Chain-level values are returned so that the scorer can form covariances.

Requires numba.  Usage: python stage5m_r2_substrate.py r G T seed      (prints one JSON line)
"""
import sys, json, math, hashlib, numpy as np
from numba import njit

LOGL = [8, 10, 12, 14, 16]

@njit(cache=True)
def chain(r, T, B, seed):
    np.random.seed(seed)
    E = np.zeros((3, 2)); X = np.zeros((3, 2))
    for i in range(3):
        a = np.random.uniform(0.0, 2*math.pi); E[i, 0] = math.cos(a); E[i, 1] = math.sin(a)
        X[i, 0] = E[i, 0]; X[i, 1] = E[i, 1]
    R = np.zeros((T, 3), np.int8); ncr = 0
    PA = (0, 0, 1); PB = (1, 2, 2)
    for t in range(-B, T):
        i = np.random.randint(0, 3); a = np.random.uniform(0.0, 2*math.pi)
        E[i, 0] = math.cos(a); E[i, 1] = math.sin(a)
        qe = math.exp(-np.random.exponential(1.0/(3.0*r)))
        for p in range(3):
            A = PA[p]; Bd = PB[p]
            ga = E[A, 0] - E[Bd, 0]; gb = (X[A, 0]-E[A, 0]) - (X[Bd, 0]-E[Bd, 0])
            if gb != 0.0:
                qs = -ga/gb
                if qs > qe and qs < 1.0:
                    dy = (E[A, 1]-E[Bd, 1]) + ((X[A, 1]-E[A, 1]) - (X[Bd, 1]-E[Bd, 1]))*qs
                    s = 1 if dy > 0 else -1
                    if t >= 0:
                        R[t, A] += s; R[t, Bd] -= s; ncr += 1
        for j in range(3):
            X[j, 0] = E[j, 0] + (X[j, 0]-E[j, 0])*qe; X[j, 1] = E[j, 1] + (X[j, 1]-E[j, 1])*qe
    return R, ncr/T

def corr(R, K):
    """pooled c(m) = E[R_n R_{n-m}] (no mean subtraction), m = 0..K, by zero-padded FFT."""
    T = R.shape[0]; n = 1 << int(math.ceil(math.log2(T + K + 1))); c = np.zeros(K+1)
    for k in range(3):
        f = np.fft.rfft(R[:, k].astype(np.float64), n); ac = np.fft.irfft(f*np.conj(f), n)[:K+1]
        c += ac/(T - np.arange(K+1))
    return c/3

def main():
    r = float(sys.argv[1]); G, T, seed = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    M = int(max(60, math.floor(25*(1 + 3*r)))); B = 4*M                 # exact form: 175 at r = 2
    rho = 3*r/(1+3*r); M5J = int(max(60, math.floor(25/(1-rho))))      # the cutoff Stage 5J actually used (174 at r = 2)
    if T % (1 << max(LOGL)): sys.exit("T must be a multiple of 2^%d" % max(LOGL))
    K = 4*M
    nu, VL, VM, VK, W = [], {str(1 << l): [] for l in LOGL}, [], [], {"W1": [], "W2": [], "W3": []}
    for g in range(G):
        R, n = chain(r, T, B, seed*1000 + g); nu.append(n)
        for l in LOGL:
            L = 1 << l; S = R.astype(np.int64).reshape(T//L, L, 3).sum(1)
            VL[str(L)].append(float((S.astype(np.float64)**2).mean()/L))
        c = corr(R, K)
        VM.append(float(c[0] + 2*c[1:M5J+1].sum())); VK.append(float(c[0] + 2*c[1:K+1].sum()))
        W["W1"].append(float(c[1:26].sum())); W["W2"].append(float(c[26:M5J+1].sum())); W["W3"].append(float(c[M5J+1:K+1].sum()))
    sha = hashlib.sha256(open(__file__, 'rb').read().replace(b'\r\n', b'\n')).hexdigest()
    se = lambda z: float(np.std(z, ddof=1)/np.sqrt(len(z)))
    print(json.dumps({"script": "stage5m_r2_substrate.py", "sha256": sha, "r": r, "G": G, "T": T, "seed": seed,
        "M": M, "M_5J": M5J, "K": K, "burn_in": B,
        "nu": [float(np.mean(nu)), se(nu)], "V_K": [float(np.mean(VK)), se(VK)],
        "nu_groups": nu, "V_K_groups": VK, "V_M_groups": VM, "V_BM_groups": VL, "W_groups": W}))

if __name__ == "__main__":
    main()
