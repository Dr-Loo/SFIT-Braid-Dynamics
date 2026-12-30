"""
stage5m_r2_build.py -- builds the FROZEN plan for the SFIT Part V r = 2 high-precision study (FROZEN).
Run once; COMMIT AND PUSH stage5m_r2_plan.json before anything is run.
Predictions are frozen formulas (stage5m_r2_score.py) applied to the Stage A output, so the plan fixes the formulas, the
seeds, the sizes and the acceptance rules, not the numbers. The Stage 5J-input values are recorded for reference only.
"""
import json, hashlib, numpy as np
from stage5m_r2_score import coeffs, h_eta, mean_exit, predict

H = lambda f: hashlib.sha256(open(f, 'rb').read().replace(b'\r\n', b'\n')).hexdigest()
rnd = lambda v: float(f"{v:.10g}")   # 10 significant digits: the plan file is identical across platforms and scipy builds
R, ETA, X0, C = 2.0, 0.02, 0.15, 160000
EPS = [0.025, 0.0125, 0.00625]
NU5J, SNU5J, V5J, SV5J = 0.2157911375, 3.777234164500261e-05, 0.33737206545493104, 0.00042754182662580343  # Stage 5J plain-loop, r=2, commit d82f497

ref = predict(NU5J, V5J, np.diag([SNU5J**2, SV5J**2]), X0, ETA)
A, B, th = coeffs(NU5J, V5J)
# power: exit-time sd from the second moment of the limit diffusion (L m2 = -2 m)
ys = np.linspace(ETA, 1-ETA, 801); ms = np.array([mean_exit(y, A, B, ETA) for y in ys])
from scipy.interpolate import CubicSpline
cs = CubicSpline(ys, ms); m2 = mean_exit(X0, A, B, ETA, weight=lambda y: 2*cs(y)); sd_ratio = float(np.sqrt(m2 - ref["m"]**2)/ref["m"])
e = np.array(EPS); Xd = np.c_[np.ones(3), e]; k00 = float(np.linalg.inv(Xd.T@Xd)[0, 0])   # equal-SE intercept variance factor
seP = np.sqrt(ref["h"]*(1-ref["h"])/C); seT = sd_ratio*ref["m"]/np.sqrt(C)
power = {"SE_P_per_arm": rnd(seP), "sigma_P0_expected": rnd(np.sqrt(k00)*seP), "SE_tau_per_arm": rnd(seT),
         "sigma_tau0_expected": rnd(np.sqrt(k00)*seT), "exit_time_sd_over_mean_theory": rnd(sd_ratio),
         "note": "sigma_P0 ~ 0.00125: a record-law residual of 0.004 is ~3.2 sigma, one of 0.003 only ~2.4 sigma, so the study "
                 "is informative but not guaranteed to resolve a residual of 0.003. sigma_tau0 ~ 0.3% of m(x0)."}

P = {"stage": "SFIT Part V: High-Precision Validation of the Two-Channel Diffusion Limit at r = 2",
     "question": "Is the derived limiting generator L = (A_R/2) f^2 d^2 + B_R f f' d quantitatively correct, in both its "
                 "ratio theta = 1 - 2B_R/A_R (record law) and its scale A_R (exit time)?",
     "status": "FROZEN; must be committed and pushed to a public repository before Stage A or any arm is run",
     "frozen_scripts": {f: H(f) for f in ["stage5m_r2_substrate.py", "stage5m_r2_sim.py", "stage5m_r2_score.py",
                                          "stage5m_r2_build.py", "run_stage5m_r2.ps1"]},
     "design": {"r": R, "eta": ETA, "x0": X0, "time_scale": "diffusion time t = eps^2 x (number of renewals)"},
     "stage_A": {"r": R, "G": 192, "T": 1 << 24, "seed": 5400, "plateau_L": 65536, "K": 700, "M_5J": 174,
                 "estimator": "nu = crossings of all pairs per renewal; V_k = c(0) + 2 sum_{m<=K} c(m), K = 4 x 25(1+3r) = 700 "
                              "(exact form), pooled over k, no mean subtraction (Stage 5J definitions)",
                 "cutoff_note": "Stage 5J computed M = floor(25/(1-rho)) in floating point; at r = 2 this is "
                                "floor(174.99999999999994) = 174, not 175. The Stage 5J r = 2 estimate is therefore a 174-lag sum, "
                                "and the Stage 5M ladder burn-in was 696. Stage A uses the exact form for its own cutoff (K = 700) "
                                "and M_5J = 174 wherever it reproduces the Stage 5J estimator (V_M diagnostic, windows W2/W3). "
                                "The Stage B simulator keeps the ladder's formula, so its burn-in (696) matches the ladder."},
     "arms": [{"r": R, "eps": x, "eta": ETA, "x0": X0, "C": C, "seed": 5410 + j} for j, x in enumerate(EPS)],
     "predictions": {"h_eta": "h_eta(x0; theta) with theta = (2/3) nu / V_k from Stage A",
                     "m_x0": "mean exit time of L from x0 on (eta, 1-eta), A_R = 3 V_k, B_R = (3 V_k - 2 nu)/2 from Stage A",
                     "uncertainty": "delta method from the chain-level covariance of (nu, V_k)"},
     "reference_prediction_stage5J_inputs": {k: rnd(v) for k, v in ref.items()},
     "tests": {
       "T2_record_law (scored)": "weighted linear fit P(eps) = P0 + c1 eps over the 3 arms. If chi2 (1 dof) has p >= 0.01: PASS iff "
                                 "|P0 - h_eta| <= 3 sqrt(sigma(P0)^2 + sigma_h^2), else FAIL. If p < 0.01: INCONCLUSIVE.",
       "T5_diffusion_strength (scored)": "same rule for tau(eps) = eps^2 x mean exit renewals against m(x0), SE_tau = eps^2 sd / sqrt(C).",
       "T3_non_born (scored)": "every arm: (P_hat - (x0-eta)/(1-2eta)) / SE >= 5.",
       "A_plateau (validity gate for the inputs)": "chain-level difference V_BM(L=65536) - V_K must satisfy |z| <= 3; otherwise "
                                         "the outcome is INCONCLUSIVE (unless T3 fails). This is a statistical diagnostic, not a "
                                         "certificate: passing it does not exclude a covariance tail smaller than its resolution.",
       "provenance": "frozen hashes, seeds and sizes match; every carrier finished; one line per planned run; the runner-recorded "
                     "commit of this file precedes the first run and is on the remote.",
       "outcome": "INVALID if provenance fails; else FAIL if T3 fails; else INCONCLUSIVE if A_plateau fails; else FAIL if T2 or T5 "
                  "FAILS; else INCONCLUSIVE if T2 or T5 is INCONCLUSIVE; else PASS.",
       "unscored_diagnostics": "single-eps z at eps = 0.00625; quadratic-in-eps intercepts; z against the Stage 5J-input "
                               "predictions; tail windows W1 (lags 1-25), W2 (26-174), W3 (175-700) of the token covariance; "
                               "V_M with the Stage 5J cutoff M_5J = 174."},
     "why_extrapolation_is_primary": "The corrector makes finite-eps deviations O(eps). At the per-arm precision here (SE_P ~ 0.001, "
                                     "SE_tau ~ 0.25%) an O(eps) bias at a single eps would decide a single-eps test, so the scored "
                                     "tests are on the eps -> 0 intercepts, with an explicit linearity check.",
     "qualifications": {
       "extrapolation": "Linear extrapolation in eps is an empirical model. Stage 5M proves weak convergence, not an O(eps) rate "
                        "for the exit observables; the chi2 linearity check is the protection, and a rejected fit is INCONCLUSIVE.",
       "exit_time_moments": "Convergence of eps^2 x mean exit renewals to m(x0) requires uniform integrability of the scaled exit "
                            "times, which weak convergence alone does not give and Stage 5M does not prove. T5 therefore tests the "
                            "diffusion strength under that additional assumption.",
       "statistical_level": "All verdicts are statistical evidence under the stated model and independence assumptions, not "
                            "certification."},
     "power": power,
     "prior_observations_disclosed": {
       "ladder_r2_unscored": "Stage 5M ladder (commit c721b6a), r = 2, eta = 0.02, x0 = 0.15, C = 40000: P_hat = 0.2113, 0.2130, "
                             "0.2133 (SE 0.0020) and eps^2 x mean exit renewals = 8.177, 8.156, 8.031 at eps = 0.05, 0.025, 0.0125. "
                             "The exit times were recorded but not scored there.",
       "computed_before_freezing": "m(x0) = 7.8993 and h_eta = 0.20956 from the Stage 5J inputs (2026-12-10), i.e. the reference values above.",
       "external_review": "An external review (2026-12-30) found the floating-point cutoff (174 vs 175) and a plan-hash mismatch "
                          "caused by re-running the builder on another platform; both are fixed in this version.",
       "hypothesis_motivating_stage_A": "P_hat at r = 2 sits about 0.004 above h_eta in all three ladder arms. One candidate cause is a "
                                        "downward truncation bias of the Stage 5J V_k (lag sum cut at M_5J = 174; Level 1 makes the token "
                                        "correlations non-negative, so truncation can only lower V_k). Stage A tests this directly (W3).",
       "pilot_runs": "Small pilot runs of the Stage A and Stage B scripts (different seeds, <= 4 chains / 4000 carriers) were used only "
                     "to check the code and time it. No pilot output is used in any prediction or score."},
     "runtime_estimate": "Stage A ~0.6 h, arms ~0.2 h / 0.7 h / 2.7 h on the build machine; expect roughly 3x longer on a 2-core "
                         "laptop (~12 h in total). The runner is resumable: a finished run is never repeated, and an interrupted "
                         "run is restarted from its frozen seed, which reproduces it exactly.",
     "scope": "Tests the conditional Part V two-channel record law and diffusion strength for this stochastic carrier at r = 2 and "
              "its convergence as eps -> 0. It does not prove the diffusion limit and says nothing about physical measurement "
              "probabilities."}
json.dump(P, open("stage5m_r2_plan.json", "w"), indent=1)
print(f"reference (5J inputs): theta={ref['theta']:.5f} h_eta={ref['h']:.5f}+-{ref['sigma_h']:.1e} m(x0)={ref['m']:.4f}+-{ref['sigma_m']:.1e}")
print(f"power: sigma_P0={power['sigma_P0_expected']:.5f}  sigma_tau0={power['sigma_tau0_expected']:.4f}  sd/mean={sd_ratio:.4f}")
print("COMMIT AND PUSH stage5m_r2_plan.json; its hash is:", H("stage5m_r2_plan.json"))
