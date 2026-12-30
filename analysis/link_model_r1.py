"""Link model with detector dead time and afterpulsing (journal round 1).

See EXPERIMENT_DESIGN_R1.md, sections 1 and 2. `link_model.py` is left as
submitted; with tau_s = p_ap = 0 this module reproduces it.
"""

from __future__ import annotations

import numpy as np

from config import E_0, F_REP, Q_SIFT
from link_model import binary_entropy, channel_transmittance

N_DETECTORS = 2

# Detector envelopes. Sources and device rows: EXPERIMENT_DESIGN_R1.md, section 2.
ETA = {"ingaas": (0.20, 0.60), "snspd": (0.60, 0.85)}
TAU_S = {"ingaas": (1.5e-9, 200e-9), "snspd": (0.7e-9, 50e-9)}
SNSPD_PDC = (1e-8, 1e-7)
# InGaAs/InP: bounds of p_dc and p_ap at low and at high efficiency,
# interpolated in between (p_dc in log10) and constant outside.
ETA_KNOTS = (0.31, 0.55)
INGAAS_PDC = ((1.3e-6, 2.25e-4), (2.7e-4, 4.7e-4))
INGAAS_PAP = ((0.014, 0.044), (0.048, 0.148))


def _between(lo, hi, u):
    return lo + (hi - lo) * u


def detector_from_quantiles(u_tech, u_eta, u_dc, u_tau, u_ap) -> dict:
    """Map independent U(0,1) inputs to one device (Rosenblatt construction).

    Order of conditioning: technology, efficiency, then dark counts, dead time
    and afterpulsing given both.
    """
    tech = "ingaas" if u_tech < 0.5 else "snspd"
    eta = _between(*ETA[tech], u_eta)
    tau = 10.0 ** _between(*np.log10(TAU_S[tech]), u_tau)
    if tech == "snspd":
        p_dc, p_ap = 10.0 ** _between(*np.log10(SNSPD_PDC), u_dc), 0.0
    else:
        w = np.clip((eta - ETA_KNOTS[0]) / (ETA_KNOTS[1] - ETA_KNOTS[0]), 0.0, 1.0)
        dc = [_between(*np.log10(k), w) for k in zip(*INGAAS_PDC)]
        ap = [_between(*k, w) for k in zip(*INGAAS_PAP)]
        p_dc, p_ap = 10.0 ** _between(*dc, u_dc), _between(*ap, u_ap)
    return {"eta_det": float(eta), "p_dc": float(p_dc),
            "tau_s": float(tau), "p_ap": float(p_ap)}


def secret_key_rate(d_km, alpha, eta_det, p_dc, e_d, mu, f_EC, L0,
                    tau_s=0.0, p_ap=0.0) -> np.ndarray:
    """Secret-key rate in bit/s. alpha, e_d and L0 may be per-link arrays."""
    eta = eta_det * channel_transmittance(d_km, alpha, L0)
    Y0 = 1.0 - (1.0 - p_dc) ** 2
    click = -np.expm1(-eta * mu)
    Q = Y0 + click - Y0 * click
    Y1 = 1.0 - (1.0 - Y0) * (1.0 - eta)

    # Afterpulses: p_ap extra clicks per click, half of them wrong.
    Q_ap = Q * (1.0 + p_ap)
    E_ap = (E_0 * Y0 + e_d * click + E_0 * p_ap * Q) / Q_ap
    e1 = (E_0 * Y0 + e_d * eta + E_0 * p_ap * Y1) / (Y1 * (1.0 + p_ap))
    # The secure single-photon yield is not credited with afterpulses.
    Q1 = mu * np.exp(-mu) * Y1

    r = Q_SIFT * (Q1 * (1.0 - binary_entropy(e1)) - Q_ap * f_EC * binary_entropy(E_ap))
    live = 1.0 / (1.0 + F_REP * Q_ap * tau_s / N_DETECTORS)
    return F_REP * np.maximum(0.0, r) * live
