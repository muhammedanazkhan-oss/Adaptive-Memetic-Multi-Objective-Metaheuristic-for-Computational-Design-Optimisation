# -*- coding: utf-8 -*-
"""Reconstructed continuous reduced-order model (ROM) of the ETC simulator.
Constants and property models are recovered from the dataset; the model
evaluates the physics at arbitrary continuous coordinates via a vectorised
mean-temperature iteration. Validated to reproduce the 54,432-run dataset."""
import numpy as np, pandas as pd
UP = "/sessions/friendly-festive-planck/mnt/uploads/ETC_Hybrid_Nanofluid_Sweep.xlsx"
D = 0.008; Ai = np.pi * D**2 / 4.0; L = 1.8; Ac = 2.0
TAU_ALPHA = 0.80; UL = 1.80; ETA_PUMP = 0.70; A_FP = 44.21
# recovered nanoparticle properties (rho, cp, k) per component
NP = {"Al2O3": (3970, 765, 39.9), "Cu": (8933, 385, 404.7),
      "MWCNT": (2100, 711, 2801.6), "Fe3O4": (5180, 670, 26.5),
      "Graphene": (2250, 2100, 4628.9), "TiO2": (4250, 686, 615.0)}
PAIR_COMP = {"Al2O3-Cu": ("Al2O3", "Cu"), "MWCNT-Fe3O4": ("MWCNT", "Fe3O4"),
             "Graphene-TiO2": ("Graphene", "TiO2")}

_FIT = None
def _fits():
    global _FIT
    if _FIT is not None:
        return _FIT
    import json
    raw = json.load(open("/sessions/friendly-festive-planck/mnt/outputs/results/rom_fits.json"))
    _FIT = {bf: {k: np.array(v) for k, v in c.items()} for bf, c in raw.items()}
    return _FIT

def _bf_props(bf, Tm):
    c = _fits()[bf]
    rho = np.polyval(c["rho"], Tm); cp = np.polyval(c["cp"], Tm)
    k = np.polyval(c["k"], Tm); mu = np.exp(np.polyval(c["lmu"], Tm)) * 1e-3  # Pa s
    return rho, cp, k, mu

def _ts_ratio(k1, k2, phi1, phi2, kb):
    ph = phi1 + phi2; kpe = np.where(ph > 0, (phi1 * k1 + phi2 * k2) / np.where(ph > 0, ph, 1), kb)
    return (kpe + 2 * kb + 2 * ph * (kpe - kb)) / (kpe + 2 * kb - ph * (kpe - kb))

def rom_eval(pair, base_fluid, w_pct, s1_pct, V_Lmin, Ti, Is, Ta, n_iter=60):
    """Vectorised. pair, base_fluid are arrays of strings or scalars."""
    w_pct = np.atleast_1d(np.asarray(w_pct, float)); n = len(w_pct)
    s1 = np.atleast_1d(np.asarray(s1_pct, float)) / 100.0
    V = np.atleast_1d(np.asarray(V_Lmin, float))
    Ti = np.broadcast_to(np.asarray(Ti, float), (n,)).astype(float)
    Is = np.broadcast_to(np.asarray(Is, float), (n,)).astype(float)
    Ta = np.broadcast_to(np.asarray(Ta, float), (n,)).astype(float)
    pair = np.broadcast_to(np.asarray(pair), (n,)); base_fluid = np.broadcast_to(np.asarray(base_fluid), (n,))
    w = w_pct / 100.0; w1 = s1 * w; w2 = (1 - s1) * w; wbf = 1 - w
    rho1 = np.array([NP[PAIR_COMP[p][0]][0] for p in pair]); cp1 = np.array([NP[PAIR_COMP[p][0]][1] for p in pair]); k1 = np.array([NP[PAIR_COMP[p][0]][2] for p in pair])
    rho2 = np.array([NP[PAIR_COMP[p][1]][0] for p in pair]); cp2 = np.array([NP[PAIR_COMP[p][1]][1] for p in pair]); k2 = np.array([NP[PAIR_COMP[p][1]][2] for p in pair])
    Vdot = V / 60.0 / 1000.0; u = Vdot / Ai
    Tm = Ti.copy()
    for _ in range(n_iter):
        rho_bf = np.empty(n); cp_bf = np.empty(n); k_bf = np.empty(n); mu_bf = np.empty(n)
        for bf in np.unique(base_fluid):
            m = base_fluid == bf
            rho_bf[m], cp_bf[m], k_bf[m], mu_bf[m] = _bf_props(bf, Tm[m])
        denom = wbf / rho_bf + w1 / rho1 + w2 / rho2
        phi1 = (w1 / rho1) / denom; phi2 = (w2 / rho2) / denom; phi = phi1 + phi2
        rho = (1 - phi) * rho_bf + phi1 * rho1 + phi2 * rho2
        rhocp = (1 - phi) * rho_bf * cp_bf + phi1 * rho1 * cp1 + phi2 * rho2 * cp2
        cp = rhocp / rho
        k = k_bf * _ts_ratio(k1, k2, phi1, phi2, k_bf)
        mu = mu_bf / (1 - phi) ** 2.5
        Re = rho * u * D / mu; Pr = mu * cp / k
        Gz = Re * Pr * D / L
        Nu_lam = 3.66 + 0.0668 * Gz / (1 + 0.04 * Gz ** (2 / 3))
        Ren = np.clip(Re, 1e-6, None)
        fturb = (0.790 * np.log(Ren) - 1.64) ** -2
        Nu_turb = (fturb / 8) * (Ren - 1000) * Pr / (1 + 12.7 * np.sqrt(fturb / 8) * (Pr ** (2 / 3) - 1))
        Nu = np.where(Re < 2300, Nu_lam, Nu_turb)
        f = np.where(Re < 2300, 64 / Ren, fturb)
        h = Nu * k / D
        Fp = h / (h + A_FP * UL)
        mdot = rho * Vdot; mc = mdot * cp
        FR = (mc / (Ac * UL)) * (1 - np.exp(-Ac * UL * Fp / mc))
        S = Is * TAU_ALPHA
        Qu = FR * Ac * (S - UL * (Ti - Ta))
        To = Ti + Qu / mc
        Tm_new = 0.5 * (Ti + To)
        if np.max(np.abs(Tm_new - Tm)) < 1e-7:
            Tm = Tm_new; break
        Tm = Tm_new
    eta = FR * (TAU_ALPHA - UL * (Ti - Ta) / Is)
    dP = f * (L / D) * rho * u ** 2 / 2.0
    Wp = Vdot * dP / ETA_PUMP
    return dict(eta=eta, Wp=Wp, Nu=Nu, Re=Re, f=f, Pr=Pr, h=h, phi=phi, To=To, Tm=Tm, dP=dP)


if __name__ == "__main__":
    s = pd.read_csv("/sessions/friendly-festive-planck/mnt/outputs/results/rom_valid_sample.csv")
    r = rom_eval(s.hybrid_pair.values, s.base_fluid.values, s.w_pct.values, s.comp1_share_pct.values,
                 s.V_Lmin.values, s.Ti_C.values, s.Is_Wm2.values, s.Ta_C.values)
    def mape(a, b): return float(np.mean(np.abs((a - b) / np.where(np.abs(b) > 1e-9, b, 1))) * 100)
    print("ROM validation on %d random rows:" % len(s))
    print("  eta  MAPE=%.3f%%  max=%.3f%%" % (mape(r["eta"], s.eta_thermal.values), float(np.max(np.abs((r["eta"]-s.eta_thermal.values)/s.eta_thermal.values))*100)))
    print("  Nu   MAPE=%.3f%%" % mape(r["Nu"], s.Nu.values))
    print("  Re   MAPE=%.3f%%" % mape(r["Re"], s.Re.values))
    print("  Wp   MAPE=%.3f%%  max=%.3f%%" % (mape(r["Wp"], s.Wp_W.values), float(np.max(np.abs((r["Wp"]-s.Wp_W.values)/np.clip(s.Wp_W.values,1e-9,None)))*100)))
