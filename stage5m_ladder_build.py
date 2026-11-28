"""
stage5m_ladder_build.py -- builds the FROZEN Stage 5M epsilon-ladder prediction file (stage5m_ladder_predictions.json).
theta(r) = nu_k/V_k = (2/3) nu/V from PREVIOUSLY ARCHIVED Stage 5J estimates (cited below); its uncertainty is propagated
into the finite-threshold prediction h_eta(x0; theta). Run once; COMMIT AND PUSH the JSON before any arm is run.
"""
import json, hashlib, numpy as np
from scipy.special import betainc

H = lambda f: hashlib.sha256(open(f, 'rb').read().replace(b'\r\n', b'\n')).hexdigest()
ETA, X0, C = 0.02, 0.15, 40000
EPS = [0.05, 0.025, 0.0125]
SRC = {  # r: (nu, SE, V, SE, source)  -- archived in github.com/Dr-Loo/SFIT-Braid-Dynamics commit d82f497
    0.02: (0.6422304937500001, 6.848494771302769e-05, 0.9754830769070636, 0.0008336145253901467,
           "Stage 5J plain-loop output, r=0.02"),
    0.5:  (0.37889630078125003, 4.444356032985837e-05, 0.5346421782189055, 0.0003470368237879645,
           "Stage 5J primary output, r=0.5"),
    2.0:  (0.2157911375, 3.777234164500261e-05, 0.33737206545493104, 0.00042754182662580343,
           "Stage 5J plain-loop output, r=2.0")}

def h_eta(x, th):
    I = lambda z: betainc(th, th, z)
    return (I(x) - I(ETA))/(I(1-ETA) - I(ETA))

arms, preds = [], []
for k, (r, (nu, snu, V, sV, src)) in enumerate(SRC.items()):
    th = (2/3)*nu/V; sth = th*np.hypot(snu/nu, sV/V)
    p = h_eta(X0, th); dp = (h_eta(X0, th + 1e-5) - h_eta(X0, th - 1e-5))/2e-5
    preds.append({"r": r, "theta": th, "sigma_theta": sth, "h_eta": p, "sigma_h": abs(dp)*sth,
                  "ideal_I_x0": float(betainc(th, th, X0)), "born_finite": (X0-ETA)/(1-2*ETA), "theta_source": src})
    for j, e in enumerate(EPS):
        arms.append({"r": r, "eps": e, "eta": ETA, "x0": X0, "C": C, "seed": 5300 + 10*k + j})

P = {"stage": "SFIT Part V Stage 5M -- pre-registered epsilon-ladder for the two-channel record law",
     "status": "FROZEN; must be committed and pushed to a public repository before the first arm is run",
     "frozen_scripts": {f: H(f) for f in ["stage5m_ladder_sim.py", "stage5m_ladder_score.py", "stage5m_ladder_build.py"]},
     "model": "x <- x + eps x(1-x)(Omega_1 - Omega_2) at every crossing of the exact Part I substrate; exit of (eta, 1-eta)",
     "prediction": "h_eta(x0; theta) = [I_x0(th,th) - I_eta(th,th)] / [I_{1-eta}(th,th) - I_eta(th,th)], theta = nu_k/V_k",
     "predictions": preds, "arms": arms,
     "tests": {
       "z_definition": "z = (P_hat - h_eta) / sqrt(SE^2 + sigma_h^2), SE binomial over independent carriers",
       "T1_primary": "for each r: |z| <= 3 at eps = 0.0125 (finite-eps bias at the smallest step is part of the tested claim)",
       "T2_extrapolation": "for each r: weighted linear fit P(eps) = P0 + c1 eps over the 3 arms. If the fit's chi2 (1 dof) "
                           "has p >= 0.01, then |P0 - h_eta| <= 3 sigma(P0) (sigma including sigma_h) is required; if p < 0.01 "
                           "the linear model is rejected and T2 is INCONCLUSIVE for that r (reported, not FAIL)",
       "T3_non_born": "for each arm: (P_hat - born_finite)/SE >= 5",
       "validity": "every arm finished (unfinished = 0), frozen hashes/seeds/sizes match, one run per arm, "
                   "runner-recorded commit of this file precedes the first arm and is present on the remote",
       "outcome": "INVALID if validity fails; else FAIL if any T1 or T3 fails, or any scored T2 fails; else INCONCLUSIVE if "
                  "any T2 is INCONCLUSIVE; else PASS",
       "secondary_unscored": "quadratic-in-eps extrapolation; mean exit times; crossing totals"},
     "scope": "Tests the conditional Part V two-channel record law for this stochastic carrier at three r values. It does "
              "not prove the diffusion limit and says nothing about physical measurement probabilities."}
json.dump(P, open("stage5m_ladder_predictions.json", "w"), indent=1)
for q in preds: print(q["r"], round(q["theta"], 5), "h_eta =", round(q["h_eta"], 5), "+-", f"{q['sigma_h']:.1e}",
                      " ideal I =", round(q["ideal_I_x0"], 4), " born =", round(q["born_finite"], 4))
print("TIMESTAMP (commit+push) THIS HASH:", H("stage5m_ladder_predictions.json"))
