"""
stage5m_r2_sim.py -- SFIT Part V, r = 2 high-precision study, STAGE B (FROZEN). One arm = one (r, eps).

Dynamics are identical to the frozen Stage 5M ladder simulator stage5m_ladder_sim.py (sha 02016dff...): the two-channel
carrier x <- x + eps*x(1-x)*xi on the invariant face, xi = Omega_1 - Omega_2 at every crossing of the exact event-driven
Part I substrate, crossings applied in time order; each carrier on its own independent substrate chain, burned in for
B = max(400, 4*M) tumbles; record = first exit of (eta, 1-eta). M is computed exactly as in the ladder, as
floor(25/(1-rho)) in floating point, which gives M = 174 and B = 696 at r = 2 (not 175 / 700): kept unchanged so
that the burn-in is identical to the ladder's. The burn-in is ~100 relaxation times either way. The only changes are the outputs: the second moment of
the exit renewal count (for the exit-time standard error) and per-outcome mean exit counts.

Usage: python stage5m_r2_sim.py r eps eta x0 C seed      (prints one JSON line)
"""
import sys, json, hashlib, numpy as np

PA = np.array([0, 0, 1]); PB = np.array([1, 2, 2])
XI_SIGN = np.array([2.0, 1.0, -1.0])     # xi per pair (0,1),(0,2),(1,2) for over/under label u = sgn(y_A - y_B)
CAP = 20_000_000                          # tumble cap per arm; unfinished carriers are reported, never dropped silently

def main():
    r, eps, eta, x0 = map(float, sys.argv[1:5]); C, seed = int(sys.argv[5]), int(sys.argv[6])
    rho = 3*r/(1+3*r); M = int(max(60, np.floor(25/(1-rho)))); B = max(400, 4*M)
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2*np.pi, (C, 3)); E = np.stack((np.cos(ph), np.sin(ph)), 2); X = E.copy()
    for _ in range(B):
        rows = np.arange(C); i = rng.integers(0, 3, C); nw = rng.uniform(0, 2*np.pi, C)
        E[rows, i, 0] = np.cos(nw); E[rows, i, 1] = np.sin(nw)
        qe = np.exp(-rng.exponential(1/(3*r), C)); X = E + (X - E)*qe[:, None, None]
    x = np.full(C, x0); ids = np.arange(C); out = np.full(C, -1, np.int8); tex = np.zeros(C, np.int64)
    t = 0; ncross = 0
    while ids.size and t < CAP:
        t += 1; n = ids.size; rows = np.arange(n)
        i = rng.integers(0, 3, n); nw = rng.uniform(0, 2*np.pi, n)
        E[rows, i, 0] = np.cos(nw); E[rows, i, 1] = np.sin(nw)
        qe = np.exp(-rng.exponential(1/(3*r), n)); D = X - E
        a = E[:, PA, 0] - E[:, PB, 0]; b = D[:, PA, 0] - D[:, PB, 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            qs = -a/b
        hit = np.isfinite(qs) & (qs > qe[:, None]) & (qs < 1.0)
        dy = (E[:, PA, 1]-E[:, PB, 1]) + (D[:, PA, 1]-D[:, PB, 1])*np.where(hit, qs, 0.0)
        xi = np.where(hit, np.sign(dy)*XI_SIGN, 0.0); ncross += int(hit.sum())
        order = np.argsort(-np.where(hit, qs, -1.0), axis=1)
        done = np.zeros(n, bool)
        for c in range(3):
            xc = xi[rows, order[:, c]]; upd = (~done) & (xc != 0)
            x[upd] += eps*x[upd]*(1-x[upd])*xc[upd]
            lo = (~done) & (x <= eta); hi = (~done) & (x >= 1-eta)
            out[ids[lo]] = 0; out[ids[hi]] = 1; done |= lo | hi
        X = E + D*qe[:, None, None]
        if done.any():
            tex[ids[done]] = t; keep = ~done
            ids, x, E, X = ids[keep], x[keep], E[keep], X[keep]
    fin = out >= 0; k = int((out == 1).sum()); nf = int(fin.sum()); p = k/nf
    te = tex[fin].astype(np.float64); top = out[fin] == 1
    sha = hashlib.sha256(open(__file__, 'rb').read().replace(b'\r\n', b'\n')).hexdigest()
    print(json.dumps({"script": "stage5m_r2_sim.py", "sha256": sha, "r": r, "eps": eps, "eta": eta, "x0": x0,
        "C": C, "seed": seed, "burn_in": B, "finished": nf, "unfinished": C - nf, "n_top": k,
        "P_hat": p, "SE": float(np.sqrt(p*(1-p)/nf)), "max_tumbles": t,
        "mean_exit_tumbles": float(te.mean()), "sd_exit_tumbles": float(te.std(ddof=1)),
        "mean_exit_tumbles_top": float(te[top].mean()), "mean_exit_tumbles_bottom": float(te[~top].mean()),
        "crossings_total": ncross}))

if __name__ == "__main__":
    main()
