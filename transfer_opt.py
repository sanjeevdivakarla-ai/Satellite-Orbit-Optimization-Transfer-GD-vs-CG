#!/usr/bin/env python3
r"""
PART B - Multivariable problem (6 variables): two-burn orbit transfer with a plane change.
Gradient Descent vs Nonlinear Conjugate Gradient, both written from scratch in satellite_opt.py.

22MAT220 Mathematics for Computing-III - End Semester Project

Run:   python transfer_opt.py            (full run, a few minutes)
       python transfer_opt.py --quick    (fast test)

------------------------------------------------------------------
PROBLEM
------------------------------------------------------------------
A satellite sits in a low circular parking orbit (185 km). Its tilt i0 is set by the launch-site latitude
(a due-east launch cannot give a smaller inclination than the site latitude). It must reach a circular target
orbit of radius r_t and inclination i_t (real GEO satellites from the UCS database).
Two impulsive burns:
    burn 1 at the start point (in the parking orbit)
    burn 2 at the apoapsis (highest point) of the transfer orbit produced by burn 1
Decision variables (6), each burn written in the local frame (radial, along-track, out-of-plane):
    x = (dv1_R, dv1_T, dv1_N, dv2_R, dv2_T, dv2_N)
Units: mu = 1, length unit = target radius r_t, speed unit = sqrt(mu / r_t).

Physics (vector algebra only, no numerical integration):
    h = r x v,   e = (v x h)/mu - r/|r|,   energy E = |v|^2/2 - mu/|r|,   a = -mu/(2E)
    i = angle between h and the z-axis
    apoapsis of an ellipse: r_A = -a(1+|e|) e/|e|,  speed there |h|/|r_A|, direction h_hat x r_A_hat

Objective (penalty form of the constrained problem "least fuel such that the final orbit is the target"):
    J(x) = W * [ ((a - r_t)/r_t)^2 + |e|^2 + |h_hat - h_t|^2 ]  +  |dv1| + |dv2|
           \__________ orbit error (should be 0) ___________/    \__ fuel __/
    h_hat = unit normal of the final orbit plane, h_t = unit normal of the target plane
    (target plane: inclination i_t, same node line as the parking orbit, since both burns happen on that line).
    |h_hat - h_t|^2 = 2(1 - cos(angle between planes)) ~ angle^2: smooth, and it has a single minimum.
    (Using (i - i_t)^2 instead is ambiguous: a plane tilted i_t "the other way" also has inclination i_t,
     and the optimizer can end in that more expensive minimum. We tested this; see the README.)
The fuel term is the total delta-v (proportional to propellant by the rocket equation).
Large W forces the orbit error towards 0, but makes the problem ill-conditioned (kappa grows ~ W):
this is exactly where GD and CG separate.

Lagrange check (independent of the optimizer):
For tangential burns at the two apsides, only the split of the plane change is unknown:
    minimise  dv1(d1) + dv2(d2)   subject to   d1 + d2 = Di = i0 - i_t
    L = dv1(d1) + dv2(d2) - lam (d1 + d2 - Di)
    dL/dd1 = 0 and dL/dd2 = 0  =>  dv1'(d1) = dv2'(d2) = lam      (equal marginal cost of turning)
    dv1 = sqrt(v0^2 + vp^2 - 2 v0 vp cos d1),   dv1' = v0 vp sin d1 / dv1   (same form for burn 2)
Solved by bisection. lam = extra delta-v per radian of extra plane change (the "shadow price").
Penalty-Lagrange link: at the penalty optimum, 2 W (i - i_t) is an estimate of lam.
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from satellite_opt import gradient_descent, conjugate_gradient, find_dataset, _read_table, MU, R_EARTH

PARK_ALT = 185.0          # km, parking orbit altitude
EPS_FUEL = 1e-10          # smoothing inside |dv| so that the fuel term is differentiable at dv = 0

# Approximate geographic latitude (deg) of launch sites that appear for GEO satellites in the UCS database.
SITE_LAT = {
    "Guiana Space Center": 5.2,
    "Cape Canaveral": 28.5,
    "Baikonur Cosmodrome": 45.9,
    "Xichang Satellite Launch Center": 28.2,
    "Sea Launch Odyssey": 0.0,
    "Satish Dhawan Space Centre": 13.7,
    "Tanegashima Space Center": 30.4,
    "Wenchang Satellite Launch Center": 19.6,
    "Wenchang Space Center": 19.6,
}
SITE_SHORT = {
    "Guiana Space Center": "Kourou", "Cape Canaveral": "Cape Canaveral", "Baikonur Cosmodrome": "Baikonur",
    "Xichang Satellite Launch Center": "Xichang", "Sea Launch Odyssey": "Sea Launch", "Satish Dhawan Space Centre": "Sriharikota",
    "Tanegashima Space Center": "Tanegashima", "Wenchang Satellite Launch Center": "Wenchang", "Wenchang Space Center": "Wenchang",
}


# =====================================================================
# 1. Orbit algebra
# =====================================================================
def elements(r, v):
    h = np.cross(r, v)
    rn = np.linalg.norm(r)
    e = np.cross(v, h) - r / rn
    E = 0.5 * (v @ v) - 1.0 / rn
    return h, e, E


def inclination(h):
    return np.arctan2(np.hypot(h[0], h[1]), h[2])          # radians, stable near 0


def local_frame(r, v):
    """Rows: radial R, along-track T, out-of-plane N."""
    R = r / np.linalg.norm(r)
    h = np.cross(r, v)
    N = h / np.linalg.norm(h)
    return np.array([R, np.cross(N, R), N])


def apoapsis_state(r, v):
    """Position and velocity at the highest point of the (elliptic) orbit through (r, v)."""
    h, e, E = elements(r, v)
    if E >= 0:
        return None                                        # escape orbit: no apoapsis
    a = -1.0 / (2.0 * E)
    en = np.linalg.norm(e)
    ehat = e / en if en > 1e-12 else r / np.linalg.norm(r)
    rA = -a * (1.0 + en) * ehat
    rAn = np.linalg.norm(rA)
    hn = np.linalg.norm(h)
    vA = np.cross(h / hn, rA / rAn) * (hn / rAn)
    return rA, vA


# =====================================================================
# 2. Problem (same interface as Problem in satellite_opt.py, so the same GD / CG code runs on it)
# =====================================================================
class TransferProblem:
    def __init__(self, i0_deg, target_alt_km, i_t_deg, W=1000.0, park_alt_km=PARK_ALT):
        self.L = R_EARTH + target_alt_km                   # length unit (km)
        self.VU = np.sqrt(MU / self.L)                      # speed unit (km/s)
        self.r0 = (R_EARTH + park_alt_km) / self.L
        self.i0, self.it = np.radians(i0_deg), np.radians(i_t_deg)
        self.W = float(W)
        v0 = np.sqrt(1.0 / self.r0)
        self.r1 = np.array([self.r0, 0.0, 0.0])            # start on the node line
        self.v1 = v0 * np.array([0.0, np.cos(self.i0), np.sin(self.i0)])
        self.F1 = local_frame(self.r1, self.v1)
        self.h_t = np.array([0.0, -np.sin(self.it), np.cos(self.it)])   # target plane normal (same node line)
        aT = 0.5 * (self.r0 + 1.0)                           # Hohmann guess, no plane change
        self.x_hohmann = np.array([0.0, np.sqrt(2 / self.r0 - 1 / aT) - v0, 0.0,
                                   0.0, 1.0 - np.sqrt(2.0 - 1 / aT), 0.0])
        self.x_star = np.zeros(6)                            # set later to a reference solution
        self.nf = self.ng = 0

    def reset(self):
        self.nf = self.ng = 0

    def final_state(self, x):
        vb = self.v1 + self.F1.T @ x[:3]
        s = apoapsis_state(self.r1, vb)
        if s is None:
            return None
        rA, vA = s
        return rA, vA + local_frame(rA, vA).T @ x[3:]

    def orbit(self, x):
        """Final orbit: semi-major axis (units of r_t), eccentricity, inclination (rad), unit plane normal."""
        s = self.final_state(x)
        if s is None:
            return None
        h, e, E = elements(*s)
        a = -1.0 / (2.0 * E) if E < 0 else np.inf
        return a, float(np.linalg.norm(e)), inclination(h), h / np.linalg.norm(h)

    def error_terms(self, x):
        o = self.orbit(x)
        if o is None or not np.isfinite(o[0]):
            return None
        a, en, i, hh = o
        dh = hh - self.h_t
        return (a - 1.0) ** 2, en ** 2, dh @ dh

    def fuel(self, x):
        return np.sqrt(x[:3] @ x[:3] + EPS_FUEL) + np.sqrt(x[3:] @ x[3:] + EPS_FUEL)

    def J_raw(self, x):
        t = self.error_terms(x)
        if t is None:
            return np.inf
        return self.W * sum(t) + self.fuel(x)

    def grad_raw(self, x, h=1e-7):
        """Central differences: dJ/dx_k ~ (J(x + h e_k) - J(x - h e_k)) / 2h."""
        g = np.zeros(6)
        for k in range(6):
            d = np.zeros(6)
            d[k] = h
            g[k] = (self.J_raw(x + d) - self.J_raw(x - d)) / (2 * h)
        return g

    def J(self, x):
        self.nf += 1
        return self.J_raw(x)

    def grad(self, x):
        self.ng += 1
        return self.grad_raw(x)

    def hessian(self, x, h=1e-5):
        H = np.zeros((6, 6))
        for k in range(6):
            d = np.zeros(6)
            d[k] = h
            H[:, k] = (self.grad_raw(x + d) - self.grad_raw(x - d)) / (2 * h)
        return 0.5 * (H + H.T)

    def plane_change_burn1_deg(self, x):
        hb = np.cross(self.r1, self.v1 + self.F1.T @ x[:3])
        return np.degrees(self.i0 - inclination(hb))

    def describe(self, x):
        a, en, i, hh = self.orbit(x)
        plane_err = np.degrees(np.arccos(np.clip(hh @ self.h_t, -1, 1)))
        return dict(plane_err_deg=plane_err,dv1_kms=np.linalg.norm(x[:3]) * self.VU, dv2_kms=np.linalg.norm(x[3:]) * self.VU,
                    dv_total_kms=(np.linalg.norm(x[:3]) + np.linalg.norm(x[3:])) * self.VU,
                    radius_err_km=(a - 1.0) * self.L, ecc=en, incl_err_deg=np.degrees(i - self.it),
                    plane_change_burn1_deg=self.plane_change_burn1_deg(x),
                    dv1_RTN_ms=tuple(np.round(x[:3] * self.VU * 1000, 1)),
                    dv2_RTN_ms=tuple(np.round(x[3:] * self.VU * 1000, 1)))


def transfer_path(P, x):
    """The path the satellite flies: transfer orbit after burn 1 and coast time to burn 2 (Kepler's equation)."""
    vb = P.v1 + P.F1.T @ x[:3]
    h, e, E = elements(P.r1, vb)
    a, en = -1.0 / (2.0 * E), float(np.linalg.norm(e))
    nu = np.arccos(np.clip(e @ P.r1 / (en * np.linalg.norm(P.r1)), -1, 1)) if en > 1e-12 else 0.0
    if P.r1 @ vb < 0:
        nu = 2 * np.pi - nu
    Ea = 2 * np.arctan(np.sqrt((1 - en) / (1 + en)) * np.tan(nu / 2))
    tof = (np.pi - (Ea - en * np.sin(Ea))) * np.sqrt(a ** 3) * np.sqrt(P.L ** 3 / MU)      # seconds
    return dict(perigee_alt_km=a * (1 - en) * P.L - R_EARTH, apogee_alt_km=a * (1 + en) * P.L - R_EARTH,
                ecc=en, coast_hours=tof / 3600.0)


# =====================================================================
# 3. Lagrange-multiplier solution of the reduced problem (independent check)
# =====================================================================
def lagrange_split(P):
    """Split of the plane change between the two burns from dv1'(d1) = dv2'(d2) = lambda, d1 + d2 = Di."""
    r0, Di = P.r0, P.i0 - P.it
    v0 = np.sqrt(1 / r0)
    aT = 0.5 * (r0 + 1.0)
    vp, vA, vt = np.sqrt(2 / r0 - 1 / aT), np.sqrt(2.0 - 1 / aT), 1.0

    def dv1(d):
        return np.sqrt(v0 ** 2 + vp ** 2 - 2 * v0 * vp * np.cos(d))

    def dv2(d):
        return np.sqrt(vA ** 2 + vt ** 2 - 2 * vA * vt * np.cos(d))

    def g(d1):                                            # dv1'(d1) - dv2'(Di - d1)
        d2 = Di - d1
        return v0 * vp * np.sin(d1) / dv1(d1) - vA * vt * np.sin(d2) / dv2(d2)

    if abs(Di) < 1e-12:
        d1 = 0.0
    else:
        lo, hi = 0.0, Di                                  # g(lo) <= 0 <= g(hi)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if g(mid) * np.sign(Di) < 0 else (lo, mid)
        d1 = 0.5 * (lo + hi)
    d2 = Di - d1
    lam = vA * vt * np.sin(d2) / dv2(d2) if abs(Di) > 1e-12 else 0.0
    return dict(d1_deg=np.degrees(d1), d2_deg=np.degrees(d2), dv_total_kms=(dv1(d1) + dv2(d2)) * P.VU,
                dv1_kms=dv1(d1) * P.VU, dv2_kms=dv2(d2) * P.VU, lam=lam, lam_kms_per_deg=lam * P.VU * np.pi / 180,
                curve=(dv1, dv2, Di))


# =====================================================================
# 4. Runners
# =====================================================================
def run_methods(P, x0, gd_max, tol=1e-6):
    out = {}
    for name, fn in (("GD", lambda: gradient_descent(P, x0, tol=tol, max_iter=gd_max)),
                     ("CG (FR)", lambda: conjugate_gradient(P, x0, "FR", tol=tol, max_iter=5000)),
                     ("CG (PR+)", lambda: conjugate_gradient(P, x0, "PR+", tol=tol, max_iter=5000))):
        t = time.time()
        r = fn()
        r["time_s"] = time.time() - t
        out[name] = r
    return out


def reference(P, x0):
    r = minimize(P.J_raw, x0, jac=P.grad_raw, method="BFGS", options=dict(gtol=1e-9, maxiter=5000))
    return r


def kappa_at(P, x):
    ev = np.linalg.eigvalsh(P.hessian(x))
    if ev.min() <= 0:
        print("  !! Hessian not positive definite at this point (min eigenvalue %.3g): not a strict minimum" % ev.min())
    return ev.max() / ev.min(), ev


# =====================================================================
# 5. Plots
# =====================================================================
def plot_convergence(res, title, path):
    cols = {"GD": "tab:red", "CG (FR)": "tab:green", "CG (PR+)": "tab:blue"}
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    Jmin = min(r["hist_J"].min() for r in res.values())
    for m, r in res.items():
        ax[0].semilogy(r["hist_J"] - Jmin + 1e-14, color=cols[m], label="%s (%d it)" % (m, r["iters"]))
        ax[1].semilogy(r["hist_g"], color=cols[m], label=m)
    ax[0].set_ylabel("J(x_k) - J_min"); ax[1].set_ylabel("|grad J(x_k)|")
    for a in ax:
        a.set_xlabel("iteration"); a.set_xscale("symlog", linthresh=10); a.grid(alpha=.3, which="both"); a.legend(fontsize=8)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_wsweep(df, gd_max, path):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    ax[0].loglog(df.W, df.kappa, "ko-"); ax[0].set_xlabel("penalty weight W"); ax[0].set_ylabel("condition number kappa")
    ax[0].set_title("kappa grows in proportion to W")
    gd = df.gd_iters.where(df.gd_conv, np.nan)
    ax[1].loglog(df.W, df.gd_iters, "o-", color="tab:red", label="GD")
    ax[1].loglog(df.W[~df.gd_conv], df.gd_iters[~df.gd_conv], "x", ms=12, mew=2, color="tab:red", label="GD hit the %d cap" % gd_max)
    ax[1].loglog(df.W, df.cg_iters, "o-", color="tab:blue", label="CG (PR+)")
    ax[1].set_xlabel("penalty weight W"); ax[1].set_ylabel("iterations"); ax[1].set_title("GD vs CG iterations"); ax[1].legend(fontsize=8)
    ax[2].loglog(df.W, df.radius_err_km.abs(), "o-", label="|radius error| (km)")
    ax[2].loglog(df.W, df.plane_err_deg.abs() * 1000, "s-", label="plane error (millideg)")
    ax[2].set_xlabel("penalty weight W"); ax[2].set_title("Orbit accuracy improves as 1/W"); ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_lagrange(P, lg, x_cg, path):
    dv1, dv2, Di = lg["curve"]
    d = np.linspace(0, Di, 400)
    tot = (dv1(d) + dv2(Di - d)) * P.VU
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(np.degrees(d), tot, "k-", label="total delta-v if burn 1 turns the plane by d1")
    ax.axvline(lg["d1_deg"], color="tab:green", ls="--", label="Lagrange: d1 = %.3f deg" % lg["d1_deg"])
    ax.plot(P.plane_change_burn1_deg(x_cg), P.describe(x_cg)["dv_total_kms"], "o", color="tab:blue", ms=9,
            label="6-variable CG result: d1 = %.3f deg" % P.plane_change_burn1_deg(x_cg))
    ax.set_xlabel("plane change done at burn 1, d1 (deg)"); ax.set_ylabel("total delta-v (km/s)")
    ax.set_title("Where to turn the orbit plane: Lagrange check"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_ylim(tot.min() - 0.1, tot.min() + 1.2)
    ax.set_xlim(0, min(np.degrees(Di), 15))
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def orbit_points(r, v, n=400, full=True):
    h, e, E = elements(r, v)
    a = -1 / (2 * E)
    en = np.linalg.norm(e)
    hhat = h / np.linalg.norm(h)
    p_hat = e / en if en > 1e-9 else r / np.linalg.norm(r)
    q_hat = np.cross(hhat, p_hat)
    nu = np.linspace(0, 2 * np.pi, n)
    p = a * (1 - en ** 2)
    rr = p / (1 + en * np.cos(nu))
    return (rr[:, None] * (np.cos(nu)[:, None] * p_hat + np.sin(nu)[:, None] * q_hat))


def plot_3d(P, x, title, path):
    L = P.L
    vb = P.v1 + P.F1.T @ x[:3]
    rA, vA = apoapsis_state(P.r1, vb)
    rf, vf = P.final_state(x)
    park = orbit_points(P.r1, P.v1) * L
    tr = orbit_points(P.r1, vb) * L
    # only the half of the transfer ellipse that is flown (from burn 1 to apoapsis)
    k = np.argmin(np.linalg.norm(tr - rA * L, axis=1))
    tr = tr[:k + 1] if k > 0 else tr
    fin = orbit_points(rf, vf) * L
    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(projection="3d")
    u, w = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
    ax.plot_surface(R_EARTH * np.cos(u) * np.sin(w), R_EARTH * np.sin(u) * np.sin(w), R_EARTH * np.cos(w), color="tab:blue", alpha=.25, lw=0)
    ax.plot(*park.T, color="gray", lw=1.2, label="parking orbit (i = %.1f deg)" % np.degrees(P.i0))
    ax.plot(*tr.T, color="tab:orange", lw=1.6, label="transfer orbit (after burn 1)")
    ax.plot(*fin.T, color="tab:green", lw=1.6, label="final orbit (i = %.2f deg)" % np.degrees(inclination(np.cross(rf, vf))))
    ax.scatter(*(P.r1 * L), color="red", s=40, label="burn 1")
    ax.scatter(*(rA * L), color="purple", s=40, label="burn 2")
    lim = 1.05 * L
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim); ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)"); ax.set_zlabel("z (km)")
    ax.set_title(title, fontsize=10); ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_sites(df, path):
    df = df.sort_values("site_lat_deg")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    lab = ["%s\n%.1f deg" % (s.replace(" ", "\n"), l) for s, l in zip(df.site, df.site_lat_deg)]
    xs = np.arange(len(df))
    ax[0].bar(xs, df.dv_total_kms, color="tab:blue")
    for xx, v, n in zip(xs, df.dv_total_kms, df.n_sats):
        ax[0].text(xx, v + 0.03, "%.2f" % v, ha="center", fontsize=8)
    ax[0].set_xticks(xs); ax[0].set_xticklabels(lab, fontsize=7.5); ax[0].set_ylabel("total delta-v (km/s)")
    ax[0].set_ylim(df.dv_total_kms.min() - 0.4, df.dv_total_kms.max() + 0.25)
    ax[0].set_title("Fuel cost to reach GEO depends on launch latitude")
    w = .38
    ax[1].bar(xs - w / 2, df.gd_iters, w, color="tab:red", label="GD")
    ax[1].bar(xs + w / 2, df.cg_iters, w, color="tab:blue", label="CG (PR+)")
    ax[1].set_yscale("log"); ax[1].set_xticks(xs); ax[1].set_xticklabels(lab, fontsize=7.5); ax[1].set_ylabel("iterations")
    ax[1].set_title("Iterations per mission (hatched = GD hit the cap)")
    for xx, c in zip(xs, df.gd_conv):
        if not c:
            ax[1].bar(xx - w / 2, df.gd_iters.iloc[list(xs).index(xx)], w, color="none", edgecolor="k", hatch="//")
    for a in ax:
        a.grid(alpha=.3, axis="y")
    ax[1].set_ylim(10, 6e4)
    ax[1].legend(fontsize=8, loc="upper right", ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# =====================================================================
# 6. Real data: one representative GEO mission per launch site
# =====================================================================
def load_geo_missions(path):
    raw = _read_table(path)
    cols = {c: str(c).lower() for c in raw.columns}

    def find(*keys):
        for c, lc in cols.items():
            if all(k in lc for k in keys):
                return c
        return None
    c_cls, c_site = find("class of orbit"), find("launch site")
    c_per, c_apo, c_inc, c_ecc = find("perigee"), find("apogee"), find("inclination"), find("eccentricity")
    if None in (c_cls, c_site, c_per, c_apo, c_inc):
        raise ValueError("needed columns not found (class of orbit, launch site, perigee, apogee, inclination)")
    d = pd.DataFrame(dict(cls=raw[c_cls].astype(str).str.strip(), site=raw[c_site].astype(str).str.strip(),
                          per=pd.to_numeric(raw[c_per], errors="coerce"), apo=pd.to_numeric(raw[c_apo], errors="coerce"),
                          inc=pd.to_numeric(raw[c_inc], errors="coerce"),
                          ecc=pd.to_numeric(raw[c_ecc], errors="coerce") if c_ecc is not None else 0.0))
    n_geo = int((d.cls == "GEO").sum())
    d = d[(d.cls == "GEO") & d.site.isin(SITE_LAT.keys()) & (d.ecc.fillna(0) < 0.01) & (d.inc < 20)].dropna(subset=["per", "apo", "inc"])
    d["alt"] = 0.5 * (d.per + d.apo)
    d["site_short"] = d.site.map(SITE_SHORT)
    rows = []
    for s, g in d.groupby("site_short"):
        lat = SITE_LAT[g.site.iloc[0]]
        rows.append(dict(site=s, site_lat_deg=lat, n_sats=len(g), target_alt_km=float(g.alt.median()),
                         target_incl_deg=float(g.inc.median())))
    return pd.DataFrame(rows), n_geo, len(d)


def clean_json(o):
    """numpy types -> Python types, NaN/inf -> None (browsers cannot parse NaN in JSON)."""
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


# =====================================================================
# 7. Main
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    O = lambda f: os.path.join(args.out, f)
    warnings.filterwarnings("ignore")
    gd_max = 2000 if args.quick else 10000
    summary = {}

    print("=" * 70)
    print("PART B, STEP 1: textbook case - 185 km parking orbit at 28.5 deg (Cape Canaveral) to GEO")
    P = TransferProblem(28.5, 35786.0, 0.0, W=1000.0)
    x0 = P.x_hohmann.copy()
    ref = reference(P, x0)
    P.x_star = ref.x
    res = run_methods(P, x0, gd_max)
    kap, ev = kappa_at(P, ref.x)
    rows = []
    for m, r in res.items():
        d = P.describe(r["x"])
        rows.append(dict(method=m, iters=r["iters"], f_evals=r["nf"], g_evals=r["ng"], converged=r["converged"],
                         time_s=round(r["time_s"], 2), dist_to_reference=r["err"], **{k: d[k] for k in
                         ("dv_total_kms", "radius_err_km", "ecc", "plane_err_deg", "plane_change_burn1_deg")}))
    dref = P.describe(ref.x)
    rows.append(dict(method="SciPy BFGS (reference)", iters=ref.nit, f_evals=ref.nfev, g_evals=ref.njev,
                     converged=bool(np.linalg.norm(P.grad_raw(ref.x)) < 1e-6),
                     time_s=np.nan, dist_to_reference=0.0, **{k: dref[k] for k in
                     ("dv_total_kms", "radius_err_km", "ecc", "plane_err_deg", "plane_change_burn1_deg")}))
    tab = pd.DataFrame(rows)
    tab.to_csv(O("partB_textbook_case.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.float_format", "{:.4g}".format):
        print(tab.to_string(index=False))
    print("  starting guess (Hohmann, no plane change): J = %.4g" % P.J_raw(x0))
    print("  CG solution, burn 1 (radial, along, normal) m/s:", dref["dv1_RTN_ms"])
    print("  CG solution, burn 2 (radial, along, normal) m/s:", dref["dv2_RTN_ms"])
    print("  Hessian eigenvalues at optimum:", np.array2string(ev, precision=4), "-> kappa = %.4g" % kap)
    tp = transfer_path(P, ref.x)
    print("  Path: 185 km parking orbit -> burn 1 -> transfer ellipse %.0f x %.0f km (e = %.3f) -> coast %.2f h -> burn 2 at the top -> GEO"
          % (tp["perigee_alt_km"], tp["apogee_alt_km"], tp["ecc"], tp["coast_hours"]))
    plot_convergence(res, "Part B: 6-variable transfer, 28.5 deg to GEO (W = 1000, kappa = %.3g)" % kap, O("figB1_convergence.png"))
    plot_3d(P, res["CG (PR+)"]["x"], "Two-burn transfer found by CG: 185 km at 28.5 deg to GEO", O("figB4_transfer_3d.png"))
    summary["textbook"] = dict(table=tab.drop(columns=["dist_to_reference"]).to_dict("records"), kappa=kap, path=tp,
                               dv1_RTN_ms=dref["dv1_RTN_ms"], dv2_RTN_ms=dref["dv2_RTN_ms"], J0=P.J_raw(x0))

    print("=" * 70)
    print("PART B, STEP 2: Lagrange-multiplier check of the plane-change split")
    lg = lagrange_split(P)
    xs = res["CG (PR+)"]["x"]
    ds = P.describe(xs)
    lam_pen = 2 * P.W * np.radians(ds["plane_err_deg"])
    print("  Lagrange: d1 = %.3f deg at burn 1, d2 = %.3f deg at burn 2, total dv = %.4f km/s, lambda = %.4f (%.4f km/s per deg)"
          % (lg["d1_deg"], lg["d2_deg"], lg["dv_total_kms"], lg["lam"], lg["lam_kms_per_deg"]))
    print("  CG 6-var: d1 = %.3f deg, total dv = %.4f km/s" % (ds["plane_change_burn1_deg"], ds["dv_total_kms"]))
    print("  penalty estimate of lambda: 2 W x (plane error in rad) = %.4f   (vs Lagrange %.4f)" % (abs(lam_pen), lg["lam"]))
    plot_lagrange(P, lg, xs, O("figB3_lagrange_check.png"))
    summary["lagrange"] = dict(d1_deg=lg["d1_deg"], d2_deg=lg["d2_deg"], dv_total_kms=lg["dv_total_kms"], lam=lg["lam"],
                               lam_kms_per_deg=lg["lam_kms_per_deg"], cg_d1_deg=ds["plane_change_burn1_deg"],
                               cg_dv_total_kms=ds["dv_total_kms"], lam_penalty=abs(lam_pen))

    print("=" * 70)
    print("PART B, STEP 3: penalty weight W vs condition number vs iterations")
    rows = []
    for W in ((10, 100, 1000) if args.quick else (10, 100, 1000, 10000)):
        Pw = TransferProblem(28.5, 35786.0, 0.0, W=W)
        x0 = Pw.x_hohmann.copy()
        rf = reference(Pw, x0)
        Pw.x_star = rf.x
        g = gradient_descent(Pw, x0, tol=1e-6, max_iter=gd_max)
        c = conjugate_gradient(Pw, x0, "PR+", tol=1e-6, max_iter=5000)
        k, _ = kappa_at(Pw, rf.x)
        d = Pw.describe(c["x"])
        rows.append(dict(W=W, kappa=k, gd_iters=g["iters"], gd_conv=g["converged"], gd_evals=g["nf"] + g["ng"],
                         cg_iters=c["iters"], cg_conv=c["converged"], cg_evals=c["nf"] + c["ng"],
                         dv_total_kms=d["dv_total_kms"], radius_err_km=d["radius_err_km"], ecc=d["ecc"],
                         plane_err_deg=d["plane_err_deg"], plane_change_burn1_deg=d["plane_change_burn1_deg"]))
        print("  W=%6g kappa=%9.4g | GD %5d it (%s) | CG %4d it (%s) | dv %.4f km/s | radius err %.3g km | plane err %.3g deg"
              % (W, k, g["iters"], "ok" if g["converged"] else "not converged", c["iters"], "ok" if c["converged"] else "not converged",
                 d["dv_total_kms"], d["radius_err_km"], d["plane_err_deg"]))
    wdf = pd.DataFrame(rows)
    wdf.to_csv(O("partB_W_sweep.csv"), index=False)
    plot_wsweep(wdf, gd_max, O("figB2_W_sweep.png"))
    summary["wsweep"] = wdf.to_dict("records")
    summary["gd_cap"] = gd_max

    print("=" * 70)
    print("PART B, STEP 4: real data - UCS GEO satellites, one representative mission per launch site")
    path = find_dataset(args.data)
    if path is None:
        print("  no dataset file found: skipping the real-data step")
    else:
        sites, n_geo, n_used = load_geo_missions(path)
        print("  GEO satellites in file: %d, used (known site, e < 0.01, i < 20 deg): %d" % (n_geo, n_used))
        rows = []
        for _, s in sites.iterrows():
            Ps = TransferProblem(s.site_lat_deg, s.target_alt_km, s.target_incl_deg, W=1000.0)
            x0 = Ps.x_hohmann.copy()
            c = conjugate_gradient(Ps, x0, "PR+", tol=1e-6, max_iter=5000)
            g = gradient_descent(Ps, x0, tol=1e-6, max_iter=gd_max)
            k, _ = kappa_at(Ps, c["x"])
            d = Ps.describe(c["x"])
            lgs = lagrange_split(Ps)
            rows.append(dict(site=s.site, site_lat_deg=s.site_lat_deg, n_sats=s.n_sats, target_alt_km=round(s.target_alt_km, 1),
                             target_incl_deg=s.target_incl_deg, kappa=k, gd_iters=g["iters"], gd_conv=g["converged"],
                             cg_iters=c["iters"], cg_conv=c["converged"], dv_total_kms=d["dv_total_kms"],
                             dv_lagrange_kms=lgs["dv_total_kms"], plane_change_burn1_deg=d["plane_change_burn1_deg"],
                             d1_lagrange_deg=lgs["d1_deg"], radius_err_km=d["radius_err_km"], plane_err_deg=d["plane_err_deg"]))
            print("  %-14s lat %4.1f | %3d sats | kappa %8.3g | GD %5d (%s) | CG %3d | dv %.3f km/s (Lagrange %.3f) | d1 %.2f deg (Lagrange %.2f)"
                  % (s.site, s.site_lat_deg, s.n_sats, k, g["iters"], "ok" if g["converged"] else "cap", c["iters"],
                     d["dv_total_kms"], lgs["dv_total_kms"], d["plane_change_burn1_deg"], lgs["d1_deg"]))
        sdf = pd.DataFrame(rows).sort_values("site_lat_deg")
        sdf.to_csv(O("partB_launch_sites.csv"), index=False)
        plot_sites(sdf, O("figB5_launch_sites.png"))
        summary["sites"] = sdf.to_dict("records")
        summary["n_geo"], summary["n_used"] = n_geo, n_used

    with open(O("partB_summary.json"), "w") as f:
        json.dump(clean_json(summary), f, indent=1, allow_nan=False)
    print("\nPart B outputs written to: %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
