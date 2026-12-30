"""
stage5m_r2_score.py -- scores the SFIT Part V r = 2 high-precision study against the FROZEN plan (FROZEN).

Predictions are FROZEN FORMULAS of the Stage A substrate estimates (nu, V_k), evaluated here:
  A_R = 3 V_k,  B_R = (3 V_k - 2 nu)/2,  theta = 1 - 2 B_R/A_R = (2/3) nu / V_k,
  h_eta(x0)  = [I_x0(th,th) - I_eta(th,th)] / [I_{1-eta}(th,th) - I_eta(th,th)]       (finite-threshold record law)
  m(x0)      = solution of  (A_R/2) f^2 m'' + B_R f f' m' = -1  on (eta, 1-eta), m = 0 at both ends, f = x(1-x)
               (mean exit time on the diffusion scale t = eps^2 n; computed by the scale/speed Green's function)
Uncertainties of h and m are propagated from the chain-level covariance of (nu, V_k) by the delta method.

Usage: python stage5m_r2_score.py PLAN.json STAGEA.jsonl STAGEB.jsonl RUNLOG.json EXPECTED_PLAN_SHA
       python stage5m_r2_score.py --verify PLAN.json EXPECTED_PLAN_SHA     (pre-flight: plan hash + every frozen file)
"""
import sys, json, hashlib, numpy as np
from scipy.special import betainc, beta as Bfun
from scipy.integrate import quad
from scipy.stats import chi2

nh = lambda f: hashlib.sha256(open(f, 'rb').read().replace(b'\r\n', b'\n')).hexdigest()

def coeffs(nu, V):
    A = 3*V; B = (3*V - 2*nu)/2
    return A, B, 1 - 2*B/A

def h_eta(x0, th, eta):
    I = lambda z: betainc(th, th, z)
    return float((I(x0) - I(eta))/(I(1-eta) - I(eta)))

def mean_exit(x0, A, B, eta, weight=None):
    """E[exit time] for L = (A/2) f^2 d^2 + B f f' d on (eta, 1-eta); weight(y) replaces 1 in L m = -weight."""
    th = 1 - 2*B/A; f = lambda y: y*(1-y); Bt = Bfun(th, th)
    S = lambda y: betainc(th, th, y)
    md = lambda y: 2*Bt*f(y)**(-1-th)/A * (1.0 if weight is None else weight(y))
    Sl, Sr, Sx = S(eta), S(1-eta), S(x0)
    I1 = quad(lambda y: (Sr - S(y))*md(y), x0, 1-eta, limit=400, epsabs=0, epsrel=1e-11)[0]
    I2 = quad(lambda y: (S(y) - Sl)*md(y), eta, x0, limit=400, epsabs=0, epsrel=1e-11)[0]
    return float(((Sx - Sl)*I1 + (Sr - Sx)*I2)/(Sr - Sl))

def predict(nu, V, cov, x0, eta):
    """h and m with delta-method standard errors; cov = covariance matrix of the means (nu, V)."""
    def F(n, v):
        A, B, th = coeffs(n, v); return np.array([h_eta(x0, th, eta), mean_exit(x0, A, B, eta), th, A, B])
    f0 = F(nu, V); d = 1e-6
    J = np.column_stack([(F(nu+d, V) - F(nu-d, V))/(2*d), (F(nu, V+d) - F(nu, V-d))/(2*d)])
    s = np.sqrt(np.einsum('ij,jk,ik->i', J, cov, J))
    return dict(h=f0[0], sigma_h=s[0], m=f0[1], sigma_m=s[1], theta=f0[2], sigma_theta=s[2], A_R=f0[3], B_R=f0[4])

def linfit(e, y, s):
    A = np.c_[np.ones(len(e)), e]; W = np.diag(1/s**2); Cv = np.linalg.inv(A.T@W@A); b = Cv@A.T@W@y
    chi = float(((y - A@b)/s)@((y - A@b)/s)); return b, Cv, chi, float(chi2.sf(chi, len(e)-2))

def verify(pf, expected):
    """Pre-flight check run by the runner before anything is simulated. Exit code 0 only if all hashes match."""
    ok = nh(pf) == expected.strip().lower()
    print(f"plan {pf}: {'OK' if ok else 'MISMATCH ' + nh(pf)}")
    for f, h in json.load(open(pf))["frozen_scripts"].items():
        try: m = nh(f) == h
        except FileNotFoundError: m = False
        print(f"{f}: {'OK' if m else 'MISMATCH'}"); ok &= m
    sys.exit(0 if ok else 1)

def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--verify": verify(sys.argv[2], sys.argv[3])
    if len(sys.argv) != 6: sys.exit(__doc__)
    pf, af, bf, lf, expected = sys.argv[1:6]
    P = json.load(open(pf)); fz = P["frozen_scripts"]; prob = []
    if nh(pf) != expected.strip().lower(): prob.append("plan file hash differs from the committed hash")
    if nh(__file__) != fz["stage5m_r2_score.py"]: prob.append("scorer hash differs from frozen")
    log = json.load(open(lf, encoding="utf-8-sig"))
    if not log.get("committed_before_run"): prob.append("runner did not verify a pushed commit before the first run")
    eta, x0 = P["design"]["eta"], P["design"]["x0"]
    # ---------------- Stage A
    A_lines = [json.loads(l) for l in open(af, encoding="utf-8-sig") if l.strip().startswith("{")]
    if len(A_lines) != 1: prob.append(f"Stage A: expected 1 output line, found {len(A_lines)}")
    a = A_lines[0]; pa = P["stage_A"]
    if a["sha256"] != fz["stage5m_r2_substrate.py"]: prob.append("Stage A simulator hash differs")
    for k in ("r", "G", "T", "seed", "K", "M_5J"):
        if a[k] != pa[k]: prob.append(f"Stage A: {k} {a[k]} != {pa[k]}")
    nu_g, V_g = np.array(a["nu_groups"]), np.array(a["V_K_groups"]); G = len(nu_g)
    cov = np.cov(np.vstack([nu_g, V_g]))/G
    pred = predict(nu_g.mean(), V_g.mean(), cov, x0, eta)
    BM = np.array(a["V_BM_groups"][str(pa["plateau_L"])]); dif = BM - V_g
    plateau_z = float(dif.mean()/(dif.std(ddof=1)/np.sqrt(G)))
    A_ok = abs(plateau_z) <= 3
    tail = {k: [float(np.mean(v)), float(np.std(v, ddof=1)/np.sqrt(G))] for k, v in a["W_groups"].items()}
    VM = np.array(a["V_M_groups"])
    # ---------------- Stage B
    lines = [json.loads(l) for l in open(bf, encoding="utf-8-sig") if l.strip().startswith("{")]
    key = lambda d: round(float(d["eps"]), 8); runs = {}
    for d in lines:
        if key(d) in runs: prob.append(f"duplicate arm eps={key(d)}")
        runs[key(d)] = d
    for arm in P["arms"]:
        d = runs.get(key(arm))
        if d is None: prob.append(f"missing arm eps={key(arm)}"); continue
        if d["sha256"] != fz["stage5m_r2_sim.py"]: prob.append(f"arm eps={key(arm)}: simulator hash differs")
        for f in ("r", "seed", "C", "eta", "x0"):
            if d[f] != arm[f]: prob.append(f"arm eps={key(arm)}: {f} {d[f]} != {arm[f]}")
        if d["unfinished"] != 0: prob.append(f"arm eps={key(arm)}: {d['unfinished']} unfinished carriers")
    for k in runs:
        if k not in {key(x) for x in P["arms"]}: prob.append(f"unplanned arm eps={k}")
    res = {"stage_A": {"nu": [float(nu_g.mean()), float(np.sqrt(cov[0, 0]))], "V_K": [float(V_g.mean()), float(np.sqrt(cov[1, 1]))],
                       "corr_nu_V": float(cov[0, 1]/np.sqrt(cov[0, 0]*cov[1, 1])),
                       "plateau_V_BM_minus_V_K_z": plateau_z, "plateau_ok": A_ok, "tail_windows": tail,
                       "V_M_stage5J_definition": [float(VM.mean()), float(VM.std(ddof=1)/np.sqrt(G))]},
           "prediction": pred}
    if not prob:
        arms = sorted(runs.values(), key=lambda d: d["eps"])
        e = np.array([d["eps"] for d in arms]); p = np.array([d["P_hat"] for d in arms]); sp = np.array([d["SE"] for d in arms])
        tau = np.array([d["eps"]**2*d["mean_exit_tumbles"] for d in arms])
        st = np.array([d["eps"]**2*d["sd_exit_tumbles"]/np.sqrt(d["finished"]) for d in arms])
        born = (x0 - eta)/(1 - 2*eta)
        res["T3_non_born"] = [{"eps": float(ei), "z": float((pi - born)/si), "ok": bool((pi - born)/si >= 5)} for ei, pi, si in zip(e, p, sp)]
        def extrap(y, s, target, starget, name):
            b, Cv, chi, pv = linfit(e, y, s); sig = float(np.sqrt(Cv[0, 0] + starget**2)); z = float((b[0] - target)/sig)
            q = np.linalg.solve(np.c_[np.ones(3), e, e**2], y)
            st_ = ("PASS" if abs(z) <= 3 else "FAIL") if pv >= 0.01 else "INCONCLUSIVE"
            return {"observable": name, "intercept": float(b[0]), "sigma_total": sig, "slope": float(b[1]), "chi2": chi, "p_lin": pv,
                    "prediction": target, "sigma_prediction": starget, "z": z, "status": st_,
                    "intercept_quadratic_unscored": float(q[0])}
        res["T2_record_law"] = extrap(p, sp, pred["h"], pred["sigma_h"], "P(top exit)")
        res["T5_diffusion_strength"] = extrap(tau, st, pred["m"], pred["sigma_m"], "eps^2 x mean exit renewals")
        i0 = int(np.argmin(e))
        res["diagnostic_smallest_eps_unscored"] = {
            "eps": float(e[i0]), "z_P": float((p[i0] - pred["h"])/np.hypot(sp[i0], pred["sigma_h"])),
            "z_tau": float((tau[i0] - pred["m"])/np.hypot(st[i0], pred["sigma_m"]))}
        ref = P["reference_prediction_stage5J_inputs"]
        res["diagnostic_stage5J_inputs_unscored"] = {
            "z_P0": float((res["T2_record_law"]["intercept"] - ref["h"])/np.hypot(np.sqrt(res["T2_record_law"]["sigma_total"]**2 - pred["sigma_h"]**2), ref["sigma_h"])),
            "z_tau0": float((res["T5_diffusion_strength"]["intercept"] - ref["m"])/np.hypot(np.sqrt(res["T5_diffusion_strength"]["sigma_total"]**2 - pred["sigma_m"]**2), ref["sigma_m"]))}
        res["arms"] = [{"eps": float(ei), "P_hat": float(pi), "SE": float(si), "tau_hat": float(ti), "SE_tau": float(sti)}
                       for ei, pi, si, ti, sti in zip(e, p, sp, tau, st)]
    if prob: overall = "INVALID"
    elif not all(x["ok"] for x in res["T3_non_born"]): overall = "FAIL"
    elif not A_ok: overall = "INCONCLUSIVE"
    elif any(res[t]["status"] == "FAIL" for t in ("T2_record_law", "T5_diffusion_strength")): overall = "FAIL"
    elif any(res[t]["status"] == "INCONCLUSIVE" for t in ("T2_record_law", "T5_diffusion_strength")): overall = "INCONCLUSIVE"
    else: overall = "PASS"
    out = {"plan_sha256": nh(pf), "runlog": log, "provenance_problems": prob, "results": res, "overall": overall}
    json.dump(out, open("stage5m_r2_score_output.json", "w"), indent=1, default=float)
    for q in prob: print("PROVENANCE:", q)
    sA = res["stage_A"]; pr = res["prediction"]
    print(f"Stage A: nu={sA['nu'][0]:.6f}+-{sA['nu'][1]:.1e}  V_K={sA['V_K'][0]:.5f}+-{sA['V_K'][1]:.1e}  plateau z={plateau_z:+.2f}  W3(tail)={tail['W3'][0]:+.1e}+-{tail['W3'][1]:.1e}")
    print(f"Prediction: theta={pr['theta']:.5f}  h_eta={pr['h']:.5f}+-{pr['sigma_h']:.1e}  m(x0)={pr['m']:.4f}+-{pr['sigma_m']:.1e}")
    for t in ("T2_record_law", "T5_diffusion_strength"):
        if t in res: x = res[t]; print(f"{t}: intercept={x['intercept']:.5f}+-{x['sigma_total']:.1e} vs {x['prediction']:.5f}  p_lin={x['p_lin']:.3f}  z={x['z']:+.2f}  {x['status']}")
    if "T3_non_born" in res: print("T3 min z vs Born:", round(min(x["z"] for x in res["T3_non_born"]), 1))
    print("OVERALL:", overall)

if __name__ == "__main__":
    main()
