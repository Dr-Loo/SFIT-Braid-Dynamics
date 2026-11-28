"""
stage5m_ladder_score.py -- scores the Stage 5M epsilon-ladder against the FROZEN prediction file.
Usage: python stage5m_ladder_score.py stage5m_ladder_predictions.json stage5m_ladder_output.jsonl stage5m_ladder_runlog.json EXPECTED_SHA
"""
import sys, json, hashlib, numpy as np
from scipy.stats import chi2

nh = lambda f: hashlib.sha256(open(f, 'rb').read().replace(b'\r\n', b'\n')).hexdigest()

def main():
    if len(sys.argv) != 5: sys.exit(__doc__)
    pf, of, lf, expected = sys.argv[1:5]
    P = json.load(open(pf)); fz = P["frozen_scripts"]; prob = []
    if nh(pf) != expected.strip().lower(): prob.append("prediction file hash differs from the committed hash")
    if nh(__file__) != fz["stage5m_ladder_score.py"]: prob.append("scorer hash differs from frozen")
    log = json.load(open(lf, encoding="utf-8-sig"))
    if not log.get("committed_before_run"): prob.append("runner did not verify a pushed commit before the first arm")
    lines = [json.loads(l) for l in open(of, encoding="utf-8-sig") if l.strip().startswith("{")]
    key = lambda d: (round(float(d["r"]), 6), round(float(d["eps"]), 6))
    runs = {}
    for d in lines:
        if key(d) in runs: prob.append(f"duplicate arm {key(d)}")
        runs[key(d)] = d
    for a in P["arms"]:
        d = runs.get(key(a))
        if d is None: prob.append(f"missing arm {key(a)}"); continue
        if d["sha256"] != fz["stage5m_ladder_sim.py"]: prob.append(f"arm {key(a)}: simulator hash differs")
        for f in ("seed", "C", "eta", "x0"):
            if d[f] != a[f]: prob.append(f"arm {key(a)}: {f} {d[f]} != {a[f]}")
        if d["unfinished"] != 0: prob.append(f"arm {key(a)}: {d['unfinished']} unfinished carriers")
    planned = {key(a) for a in P["arms"]}
    for k in runs:
        if k not in planned: prob.append(f"unplanned arm {k}")
    res = {"T1": [], "T2": [], "T3": []}
    for q in P["predictions"]:
        r = round(q["r"], 6); h, sh, born = q["h_eta"], q["sigma_h"], q["born_finite"]
        arms = sorted([runs[k] for k in runs if k[0] == r], key=lambda d: d["eps"])
        for d in arms:
            res["T3"].append({"r": r, "eps": d["eps"], "z_born": (d["P_hat"] - born)/d["SE"],
                              "ok": (d["P_hat"] - born)/d["SE"] >= 5})
        small = [d for d in arms if abs(d["eps"] - 0.0125) < 1e-9]
        if small:
            d = small[0]; z = (d["P_hat"] - h)/np.hypot(d["SE"], sh)
            res["T1"].append({"r": r, "P_hat": d["P_hat"], "SE": d["SE"], "h_eta": h, "z": z, "ok": abs(z) <= 3})
        if len(arms) == 3:
            e = np.array([d["eps"] for d in arms]); p = np.array([d["P_hat"] for d in arms]); s = np.array([d["SE"] for d in arms])
            A = np.c_[np.ones(3), e]; W = np.diag(1/s**2); Cv = np.linalg.inv(A.T@W@A); beta = Cv@A.T@W@p
            chi = float(((p - A@beta)/s)@((p - A@beta)/s)); pv = float(chi2.sf(chi, 1))
            s0 = float(np.sqrt(Cv[0, 0] + sh**2)); z0 = (beta[0] - h)/s0
            A2 = np.c_[np.ones(3), e, e**2]; q2 = np.linalg.solve(A2, p)
            row = {"r": r, "P0_linear": float(beta[0]), "sigma_P0": s0, "slope": float(beta[1]), "chi2": chi, "p_lin": pv,
                   "z_P0": float(z0), "P0_quadratic_unscored": float(q2[0])}
            row["status"] = ("PASS" if abs(z0) <= 3 else "FAIL") if pv >= 0.01 else "INCONCLUSIVE"
            res["T2"].append(row)
    if prob: overall = "INVALID"
    elif not all(x["ok"] for x in res["T1"] + res["T3"]) or any(x["status"] == "FAIL" for x in res["T2"]): overall = "FAIL"
    elif any(x["status"] == "INCONCLUSIVE" for x in res["T2"]): overall = "INCONCLUSIVE"
    else: overall = "PASS"
    out = {"predictions_sha256": nh(pf), "runlog": log, "provenance_problems": prob, "results": res, "overall": overall}
    json.dump(out, open("stage5m_ladder_score_output.json", "w"), indent=1, default=float)
    for p_ in prob: print("PROVENANCE:", p_)
    for x in res["T1"]: print(f"T1 r={x['r']}: P={x['P_hat']:.4f}+-{x['SE']:.4f} vs h={x['h_eta']:.4f}  z={x['z']:+.2f}  {'ok' if x['ok'] else 'FAIL'}")
    for x in res["T2"]: print(f"T2 r={x['r']}: P0={x['P0_linear']:.4f}+-{x['sigma_P0']:.4f} p_lin={x['p_lin']:.3f} z={x['z_P0']:+.2f} {x['status']}")
    print("T3 min z vs Born:", round(min(x["z_born"] for x in res["T3"]), 1) if res["T3"] else None)
    print("OVERALL:", overall)

if __name__ == "__main__":
    main()
