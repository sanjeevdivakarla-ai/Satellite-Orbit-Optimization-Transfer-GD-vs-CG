#!/usr/bin/env python3
"""
Optimization of satellite initial velocity for a target orbit:
Gradient Descent (GD) vs Nonlinear Conjugate Gradient (CG: Fletcher-Reeves, Polak-Ribiere+)

22MAT220 Mathematics for Computing-III - End Semester Project

Run:   python satellite_opt.py                      (uses UCS file in ./data if present, else built-in sample)
       python satellite_opt.py --data data/UCS-Satellite-Database.xlsx
       python satellite_opt.py --quick               (fewer satellites / smaller grids, for a fast test)

------------------------------------------------------------------
MODEL (non-dimensional: mu = 1, launch radius r0 = 1, speed unit = sqrt(mu/r0))
------------------------------------------------------------------
Launch point: r = (1, 0).  Design variables x = (vr, vt)  (radial, tangential speed).
Orbit from two-body physics (all formulas are polynomials in vr, vt):
    specific energy   eps   = (vr^2 + vt^2)/2 - 1          (a = -1/(2 eps))
    eccentricity vec  e     = ( vt^2 - 1 ,  -vr*vt )
Target orbit: perigee at the launch point (radius 1), apogee radius rho = r_apo / r_peri.
    eps*  = -1/(1+rho)         e* = ((rho-1)/(rho+1), 0)
Objective (weights w1, w2):
    J(x) = w1*((eps-eps*)/|eps*|)^2 + w2*[ (vt^2-1-e*)^2 + (vr*vt)^2 ]
Exact answer (vis-viva at perigee):  vr = 0,  vt = sqrt(2 rho/(1+rho)).
Hessian at the optimum is diagonal:
    H = diag( 2 w2 V^2 ,  2 V^2 (w1 (1+rho)^2 + 4 w2) ),   V = vt*
so the condition number is   kappa = 4 + (w1/w2) (1+rho)^2     (analytic, checked numerically below)
"""
import argparse
import glob
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

MU = 398600.4418       # km^3/s^2   (Earth's gravitational parameter)
R_EARTH = 6378.137     # km         (Earth's equatorial radius)

# Approximate real-mission orbits (perigee alt, apogee alt in km). Used only if no dataset file is found.
SAMPLE_SATS = [
    ("ISS (ZARYA)", 408, 419),
    ("Hubble Space Telescope", 535, 540),
    ("Starlink (typical shell)", 548, 552),
    ("Sun-synchronous EO satellite", 786, 787),
    ("GPS Block IIF (typical)", 20180, 20200),
    ("Galileo FOC (typical)", 23222, 23230),
    ("GEO communications satellite", 35780, 35792),
    ("Molniya (typical)", 500, 39800),
    ("Tundra-type HEO (typical)", 24400, 47200),
]


# =====================================================================
# 1. Problem definition (objective, analytic gradient, analytic optimum)
# =====================================================================
class Problem:
    """Non-dimensional targeting problem for one target orbit (rho = apogee radius / perigee radius)."""

    def __init__(self, rho, w1=1.0, w2=1.0):
        self.rho, self.w1, self.w2 = float(rho), float(w1), float(w2)
        self.eps_star = -1.0 / (1.0 + self.rho)
        self.e_star = (self.rho - 1.0) / (self.rho + 1.0)
        self.V = np.sqrt(2.0 * self.rho / (1.0 + self.rho))
        self.x_star = np.array([0.0, self.V])
        self.nf = 0   # function evaluations
        self.ng = 0   # gradient evaluations

    def reset(self):
        self.nf = self.ng = 0

    # raw (uncounted) versions
    def J_raw(self, x):
        vr, vt = x
        f1 = (0.5 * (vr * vr + vt * vt) - 1.0 - self.eps_star) / abs(self.eps_star)
        f2 = vt * vt - 1.0 - self.e_star
        f3 = vr * vt
        return self.w1 * f1 ** 2 + self.w2 * (f2 ** 2 + f3 ** 2)

    def grad_raw(self, x):
        vr, vt = x
        s = abs(self.eps_star)
        f1 = (0.5 * (vr * vr + vt * vt) - 1.0 - self.eps_star) / s
        f2 = vt * vt - 1.0 - self.e_star
        f3 = vr * vt
        g1 = np.array([vr, vt]) / s          # grad f1
        g2 = np.array([0.0, 2.0 * vt])       # grad f2
        g3 = np.array([vt, vr])              # grad f3
        return 2 * self.w1 * f1 * g1 + 2 * self.w2 * (f2 * g2 + f3 * g3)

    # counted versions (used by the optimizers)
    def J(self, x):
        self.nf += 1
        return self.J_raw(x)

    def grad(self, x):
        self.ng += 1
        return self.grad_raw(x)

    # theory
    def hessian_star(self):
        V, w1, w2 = self.V, self.w1, self.w2
        return np.diag([2 * w2 * V ** 2, 2 * V ** 2 * (w1 * (1 + self.rho) ** 2 + 4 * w2)])

    def kappa(self):
        return 4.0 + (self.w1 / self.w2) * (1.0 + self.rho) ** 2


# =====================================================================
# 2. Line searches (written from scratch)
# =====================================================================
def armijo(P, x, d, fx, gd, a0=1.0, c1=1e-4, shrink=0.5):
    """Backtracking line search: shrink a until J(x+ad) <= J(x) + c1*a*g.d"""
    a = a0
    for _ in range(60):
        fn = P.J(x + a * d)
        if np.isfinite(fn) and fn <= fx + c1 * a * gd:
            return a, fn
        a *= shrink
    return a, fn


def wolfe(P, x, d, fx, gx, c1=1e-4, c2=0.1, a=1.0, a_max=100.0, max_it=30):
    """Strong-Wolfe line search (Nocedal & Wright, Alg. 3.5 bracketing + Alg. 3.6 zoom, quadratic interpolation):
         sufficient decrease:  J(x+ad) <= J(x) + c1*a*g.d
         strong curvature:     |grad(x+ad).d| <= c2*|g.d|
       Returns (step, J at new point, grad at new point)."""
    gd0 = gx @ d

    def ev(t):
        xn = x + t * d
        f = P.J(xn)
        g = P.grad(xn) if np.isfinite(f) else gx
        return f, g, g @ d

    def zoom(lo, f_lo, dp_lo, hi, f_hi):
        best = None
        for _ in range(max_it):
            # quadratic interpolation through (lo, f_lo, dp_lo) and (hi, f_hi), safeguarded by bisection
            denom = 2.0 * (f_hi - f_lo - dp_lo * (hi - lo))
            t = lo - dp_lo * (hi - lo) ** 2 / denom if denom != 0 and np.isfinite(denom) else 0.5 * (lo + hi)
            lo_b, hi_b = min(lo, hi), max(lo, hi)
            if not (lo_b + 0.1 * (hi_b - lo_b) < t < hi_b - 0.1 * (hi_b - lo_b)):
                t = 0.5 * (lo + hi)
            f, g, dp = ev(t)
            if (not np.isfinite(f)) or f > fx + c1 * t * gd0 or f >= f_lo:
                hi, f_hi = t, f
            else:
                best = (t, f, g)
                if abs(dp) <= -c2 * gd0:
                    return t, f, g
                if dp * (hi - lo) >= 0:
                    hi, f_hi = lo, f_lo
                lo, f_lo, dp_lo = t, f, dp
        if best is None:                     # fall back to a tiny safe step
            t = 1e-8 / max(1.0, np.linalg.norm(d))
            f, g, _ = ev(t)
            return t, f, g
        return best

    a_prev, f_prev, dp_prev = 0.0, fx, gd0
    for i in range(max_it):
        f, g, dp = ev(a)
        if (not np.isfinite(f)) or f > fx + c1 * a * gd0 or (i > 0 and f >= f_prev):
            return zoom(a_prev, f_prev, dp_prev, a, f)
        if abs(dp) <= -c2 * gd0:
            return a, f, g
        if dp >= 0:
            return zoom(a, f, dp, a_prev, f_prev)
        a_prev, f_prev, dp_prev = a, f, dp
        a = min(2.0 * a, a_max)
    return a_prev, f_prev, g


# =====================================================================
# 3. Optimizers (written from scratch)
# =====================================================================
def _result(P, x, k, tol, hx, hJ, hg, status):
    g = P.grad_raw(x)
    return dict(x=x, iters=k, nf=P.nf, ng=P.ng, gnorm=float(np.linalg.norm(g)),
                converged=(status == "ok" and np.linalg.norm(g) < tol), status=status,
                err=float(np.linalg.norm(x - P.x_star)),
                hist_x=np.array(hx), hist_J=np.array(hJ), hist_g=np.array(hg))


def gradient_descent(P, x0, tol=1e-8, max_iter=20000, step=None):
    """x_{k+1} = x_k - alpha_k grad J(x_k).  alpha_k from Armijo backtracking, or a fixed step if `step` is given."""
    P.reset()
    x = np.array(x0, float)
    fx, g = P.J(x), P.grad(x)
    hx, hJ, hg = [x.copy()], [fx], [np.linalg.norm(g)]
    status = "ok"
    for k in range(max_iter):
        if np.linalg.norm(g) < tol:
            return _result(P, x, k, tol, hx, hJ, hg, status)
        d = -g
        if step is None:
            a, fn = armijo(P, x, d, fx, g @ d)
        else:
            a = step
            fn = P.J(x + a * d)
        x = x + a * d
        if not np.isfinite(fn) or np.linalg.norm(x) > 1e8:
            status = "diverged"
            break
        fx, g = fn, P.grad(x)
        hx.append(x.copy()); hJ.append(fx); hg.append(np.linalg.norm(g))
    else:
        status = "max_iter"
    return _result(P, x, len(hx) - 1, tol, hx, hJ, hg, status)


def conjugate_gradient(P, x0, variant="PR+", tol=1e-8, max_iter=20000):
    """Nonlinear CG:  d_0 = -g_0,  d_{k+1} = -g_{k+1} + beta_k d_k
       variant 'FR'  : beta = |g_{k+1}|^2 / |g_k|^2                      (Fletcher-Reeves)
       variant 'PR+' : beta = max(0, g_{k+1}.(g_{k+1}-g_k) / |g_k|^2)     (Polak-Ribiere+, auto-restart when beta<0)
       Restart with steepest descent whenever d is not a descent direction."""
    P.reset()
    x = np.array(x0, float)
    fx, g = P.J(x), P.grad(x)
    d = -g
    hx, hJ, hg = [x.copy()], [fx], [np.linalg.norm(g)]
    status = "ok"
    for k in range(max_iter):
        if np.linalg.norm(g) < tol:
            return _result(P, x, k, tol, hx, hJ, hg, status)
        gd = g @ d
        if gd >= 0:                      # not a descent direction -> restart
            d, gd = -g, -(g @ g)
        a0 = 1.0 if k > 0 else min(1.0, 1.0 / np.linalg.norm(g))
        a, fn, gn = wolfe(P, x, d, fx, g, a=a0)
        x = x + a * d
        if not np.isfinite(fn) or np.linalg.norm(x) > 1e8:
            status = "diverged"
            break
        if variant == "FR":
            beta = (gn @ gn) / (g @ g)
        else:
            beta = max(0.0, gn @ (gn - g) / (g @ g))
        d = -gn + beta * d
        x, fx, g = x, fn, gn
        hx.append(x.copy()); hJ.append(fx); hg.append(np.linalg.norm(g))
    else:
        status = "max_iter"
    return _result(P, x, len(hx) - 1, tol, hx, hJ, hg, status)


# =====================================================================
# 4. Dataset handling
# =====================================================================
def orbit_class(perigee, apogee):
    ecc = (apogee - perigee) / (apogee + perigee + 2 * R_EARTH)
    if ecc > 0.25:
        return "Elliptical"
    if apogee < 2000:
        return "LEO"
    if abs(0.5 * (perigee + apogee) - 35786) < 1000:
        return "GEO"
    if apogee < 35000:
        return "MEO"
    return "Beyond-GEO"


def _read_table(path):
    """Read xlsx/xls, or a delimited text file (the UCS .txt is tab-separated with stray quote characters)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path)
    import csv
    attempts = []
    for enc in ("utf-8", "latin-1"):
        attempts += [dict(sep="\t", quoting=csv.QUOTE_NONE), dict(sep="\t"), dict(sep=","), dict(sep=None, engine="python")]
        attempts = [dict(at, encoding=enc) for at in attempts]
    last = None
    for kw in attempts:
        try:
            df = pd.read_csv(path, on_bad_lines="skip", **kw)
            if any("perigee" in str(c).lower() for c in df.columns):
                return df
        except Exception as e:          # try the next combination
            last = e
    raise ValueError("could not read %s as a table with perigee/apogee columns (%s)" % (path, last))


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def load_dataset(path):
    """Load the UCS Satellite Database (xlsx/xls/csv/txt). Column names are matched flexibly."""
    raw = _read_table(path)
    cols = {c: str(c).lower() for c in raw.columns}

    def find(*keys):
        for c, lc in cols.items():
            if all(k in lc for k in keys):
                return c
        return None

    c_per, c_apo = find("perigee"), find("apogee")
    if c_per is None or c_apo is None:
        raise ValueError("Could not find perigee/apogee columns. Columns found: %s" % list(raw.columns)[:30])
    c_name = find("name", "satellite") or find("name") or raw.columns[0]
    c_purp = find("purpose")
    c_ucs = find("class", "orbit")
    c_ctry = find("country", "operator") or find("country")
    c_oper = next((c for c, lc in cols.items() if "operator" in lc and "country" not in lc), None)
    df = pd.DataFrame({
        "name": raw[c_name].astype(str),
        "perigee_km": _num(raw[c_per]),
        "apogee_km": _num(raw[c_apo]),
        "purpose": raw[c_purp].astype(str) if c_purp is not None else "n/a",
        "ucs_class": raw[c_ucs].astype(str) if c_ucs is not None else "n/a",
        "country": raw[c_ctry].astype(str) if c_ctry is not None else "n/a",
        "operator": raw[c_oper].astype(str) if c_oper is not None else "n/a",
    })
    n0 = len(df)
    df = df.dropna(subset=["perigee_km", "apogee_km"])
    df = df[(df.perigee_km > 100) & (df.apogee_km > 100)]
    lo = np.minimum(df.perigee_km, df.apogee_km)
    hi = np.maximum(df.perigee_km, df.apogee_km)
    df["perigee_km"], df["apogee_km"] = lo, hi
    df = df.reset_index(drop=True)
    print("Dataset: %s | %d rows read, %d usable after cleaning" % (os.path.basename(path), n0, len(df)))
    return df


def sample_dataset():
    df = pd.DataFrame(SAMPLE_SATS, columns=["name", "perigee_km", "apogee_km"])
    df["purpose"], df["ucs_class"], df["country"], df["operator"] = "n/a", "n/a", "n/a", "n/a"
    print("No dataset file found -> using built-in approximate sample of %d real orbits." % len(df))
    return df


def find_dataset(arg):
    if arg:
        return arg if os.path.exists(arg) else None
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (os.path.join(here, "data"), here):
        files = []
        for pat in ("*UCS*", "*ucs*", "*atellite*"):
            files += [f for f in glob.glob(os.path.join(folder, pat))
                      if f.lower().endswith((".xlsx", ".xls", ".csv", ".txt"))
                      and not os.path.basename(f).upper().startswith(("PUT_", "README", "READ_ME"))
                      and "requirements" not in f.lower() and "results" not in f.lower()]
        if files:
            return sorted(set(files))[0]
    return None


def add_orbit_columns(df):
    rp = R_EARTH + df.perigee_km
    ra = R_EARTH + df.apogee_km
    df["r_peri_km"] = rp
    df["rho"] = ra / rp
    df["ecc"] = (ra - rp) / (ra + rp)
    df["class"] = [orbit_class(p, a) for p, a in zip(df.perigee_km, df.apogee_km)]
    df["v_scale_kms"] = np.sqrt(MU / rp)
    df["v_exact_kms"] = df.v_scale_kms * np.sqrt(2 * df.rho / (1 + df.rho))   # vis-viva at perigee
    return df


# =====================================================================
# 5. Checks (gradient, Hessian/kappa, SciPy)
# =====================================================================
def check_gradient(n=200, seed=0):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n):
        P = Problem(rng.uniform(1, 20), rng.uniform(0.1, 10), rng.uniform(0.1, 10))
        x = rng.uniform(-1.5, 1.5, 2)
        h = 1e-6
        fd = np.array([(P.J_raw(x + h * e) - P.J_raw(x - h * e)) / (2 * h) for e in np.eye(2)])
        an = P.grad_raw(x)
        worst = max(worst, np.linalg.norm(fd - an) / max(1.0, np.linalg.norm(an)))
    return worst


def check_hessian(P, h=1e-4):
    H = np.zeros((2, 2))
    for i, ei in enumerate(np.eye(2)):
        for j, ej in enumerate(np.eye(2)):
            H[i, j] = (P.J_raw(P.x_star + h * ei + h * ej) - P.J_raw(P.x_star + h * ei - h * ej)
                       - P.J_raw(P.x_star - h * ei + h * ej) + P.J_raw(P.x_star - h * ei - h * ej)) / (4 * h * h)
    ev = np.linalg.eigvalsh(H)
    return ev.max() / ev.min()


# =====================================================================
# 6. Experiments
# =====================================================================
def run_all_methods(P, x0, tol=1e-8, max_iter=20000):
    return {
        "GD (Armijo)": gradient_descent(P, x0, tol, max_iter),
        "CG (FR)": conjugate_gradient(P, x0, "FR", tol, max_iter),
        "CG (PR+)": conjugate_gradient(P, x0, "PR+", tol, max_iter),
    }


def scipy_reference(P, x0):
    r = minimize(P.J_raw, x0, jac=P.grad_raw, method="CG", options=dict(gtol=1e-8, maxiter=20000))
    return r


COLORS = {"GD (Armijo)": "tab:red", "CG (FR)": "tab:orange", "CG (PR+)": "tab:blue"}


def plot_convergence(results, title, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, r in results.items():
        ax[0].semilogy(r["hist_J"] + 1e-30, label="%s (%d it)" % (name, r["iters"]), color=COLORS[name])
        ax[1].semilogy(r["hist_g"] + 1e-30, label=name, color=COLORS[name])
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel("J(x)"); ax[0].set_title("Objective vs iteration")
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel("||grad J||"); ax[1].set_title("Gradient norm vs iteration")
    for a in ax:
        a.grid(alpha=.3, which="both"); a.legend()
    fig.suptitle(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_contour(P, results, title, path):
    pts = np.vstack([r["hist_x"] for r in results.values()] + [P.x_star])
    pad = 0.15
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    vr = np.linspace(lo[0], hi[0], 300)
    vt = np.linspace(lo[1], hi[1], 300)
    VR, VT = np.meshgrid(vr, vt)
    Z = np.array([[P.J_raw((a, b)) for a in vr] for b in vt])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    cs = ax.contour(VR, VT, np.log10(Z + 1e-12), levels=25, cmap="Greys", linewidths=.7)
    ax.clabel(cs, fontsize=6, fmt="1e%d")
    for name in ("GD (Armijo)", "CG (PR+)"):
        r = results[name]
        ax.plot(r["hist_x"][:, 0], r["hist_x"][:, 1], "-o", ms=3, lw=1.2, color=COLORS[name],
                label="%s: %d iterations" % (name, r["iters"]))
    ax.plot(*P.x_star, "k*", ms=14, label="exact optimum (vis-viva)")
    ax.plot(*results["GD (Armijo)"]["hist_x"][0], "ks", label="start")
    ax.set_xlabel("v_r (radial speed, non-dim.)"); ax.set_ylabel("v_t (tangential speed, non-dim.)")
    ax.set_title(title + "\ncontours = log10 J"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_fixed_step(P, x0, path):
    lam = np.diag(P.hessian_star())
    lmax, lmin = lam.max(), lam.min()
    a_crit = 2.0 / lmax
    a_opt = 2.0 / (lmax + lmin)
    steps = np.geomspace(a_crit * 0.003, a_crit * 1.3, 40)
    its, ok = [], []
    for a in steps:
        with np.errstate(all="ignore"):
            r = gradient_descent(P, x0, tol=1e-8, max_iter=20000, step=a)
        its.append(r["iters"]); ok.append(r["converged"])
    its, ok = np.array(its), np.array(ok)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.loglog(steps[ok], its[ok], "o-", color="tab:red", label="GD fixed step: converged")
    if (~ok).any():
        ax.loglog(steps[~ok], its[~ok], "x", color="k", label="did not converge (diverged / max iter)")
    ax.axvline(a_crit, color="gray", ls="--", label="stability limit 2/lambda_max")
    ax.axvline(a_opt, color="green", ls=":", label="best fixed step 2/(lmax+lmin)")
    ax.set_xlabel("fixed step size alpha"); ax.set_ylabel("iterations to ||grad|| < 1e-8")
    ax.set_title("Fixed-step GD is very sensitive to alpha (rho=%.2f, kappa=%.0f)" % (P.rho, P.kappa()))
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def kappa_study(path_png, path_csv, quick=False):
    rhos = np.geomspace(1.0, 25, 8 if quick else 14)
    weight_ratios = [0.1, 1.0, 10.0]
    x0 = np.array([0.3, 0.6])
    rows = []
    for wr in weight_ratios:
        for rho in rhos:
            P = Problem(rho, w1=wr, w2=1.0)
            g = gradient_descent(P, x0)
            c = conjugate_gradient(P, x0, "PR+")
            rows.append(dict(w1_over_w2=wr, rho=rho, kappa=P.kappa(), kappa_numeric=check_hessian(P),
                             gd_iters=g["iters"], gd_conv=g["converged"], gd_evals=g["nf"] + g["ng"],
                             cg_iters=c["iters"], cg_conv=c["converged"], cg_evals=c["nf"] + c["ng"]))
    df = pd.DataFrame(rows)
    df.to_csv(path_csv, index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for wr, mk in zip(weight_ratios, "osd"):
        s = df[df.w1_over_w2 == wr]
        ax[0].loglog(s.kappa, s.gd_iters, mk + "-", color="tab:red", alpha=.8, label="GD, w1/w2=%g" % wr)
        ax[0].loglog(s.kappa, s.cg_iters, mk + "-", color="tab:blue", alpha=.8, label="CG PR+, w1/w2=%g" % wr)
    ax[0].set_xlabel("condition number kappa = 4 + (w1/w2)(1+rho)^2")
    ax[0].set_ylabel("iterations"); ax[0].set_title("Iterations vs condition number")
    ax[0].grid(alpha=.3, which="both"); ax[0].legend(fontsize=7)
    ax[1].loglog(df.kappa, df.kappa_numeric, "k.", label="finite-difference Hessian")
    k = np.geomspace(df.kappa.min(), df.kappa.max(), 50)
    ax[1].loglog(k, k, "r-", lw=1, label="analytic formula")
    ax[1].set_xlabel("kappa (analytic)"); ax[1].set_ylabel("kappa (numerical Hessian)")
    ax[1].set_title("Check: analytic kappa matches numerical"); ax[1].grid(alpha=.3, which="both"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path_png, dpi=150); plt.close(fig)
    return df


def basin_map(rho, path, n=31, tol=1e-8, max_iter=5000):
    """Run GD and CG from an n x n grid of starting guesses and classify where each run ends:
       prograde optimum (the intended answer), retrograde optimum (mirror solution (0,-V): same orbit shape flown
       the opposite way), or not converged."""
    from matplotlib.colors import ListedColormap
    P = Problem(rho)
    vr = np.linspace(-1.0, 1.0, n)
    vt = np.linspace(0.1, 2.0, n)
    iters = {m: np.full((n, n), np.nan) for m in ("GD", "CG")}
    cat = {m: np.zeros((n, n), int) for m in ("GD", "CG")}      # 0 prograde, 1 retrograde, 2 not converged
    for i, b in enumerate(vt):
        for j, a in enumerate(vr):
            with np.errstate(all="ignore"):
                runs = (("GD", gradient_descent(P, (a, b), tol, max_iter)),
                        ("CG", conjugate_gradient(P, (a, b), "PR+", tol, max_iter)))
            for m, r in runs:
                if r["converged"] and r["err"] < 1e-4:
                    iters[m][i, j] = r["iters"]
                elif r["converged"] and np.linalg.norm(r["x"] - np.array([0.0, -P.V])) < 1e-4:
                    cat[m][i, j] = 1
                else:
                    cat[m][i, j] = 2
    ext = [vr[0], vr[-1], vt[0], vt[-1]]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8))
    vmax = np.nanmax([np.nanmax(iters["GD"]), np.nanmax(iters["CG"])])
    for a, m in zip(ax, ("GD", "CG")):
        a.imshow(np.where(cat[m] == 1, 1.0, np.nan), extent=ext, origin="lower", aspect="auto",
                 cmap=ListedColormap(["#ffb347"]), vmin=0, vmax=1)
        a.imshow(np.where(cat[m] == 2, 1.0, np.nan), extent=ext, origin="lower", aspect="auto",
                 cmap=ListedColormap(["black"]), vmin=0, vmax=1)
        im = a.imshow(iters[m], extent=ext, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
        a.plot(*P.x_star, "r*", ms=13)
        a.set_title("%s: prograde optimum %d | retrograde (orange) %d | not converged (black) %d  (of %d)" %
                    (m, (cat[m] == 0).sum(), (cat[m] == 1).sum(), (cat[m] == 2).sum(), n * n), fontsize=8)
        a.set_xlabel("initial v_r"); a.set_ylabel("initial v_t")
        fig.colorbar(im, ax=a, label="iterations (colour = prograde runs)")
    fig.suptitle("Basin-of-convergence map, rho=%.2f (kappa=%.0f); red star = intended optimum" % (rho, P.kappa()))
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return {m: dict(prograde=int((cat[m] == 0).sum()), retrograde=int((cat[m] == 1).sum()),
                    not_converged=int((cat[m] == 2).sum())) for m in cat}, n * n


def dataset_experiment(df, x0, out, quick=False):
    """Run GD, CG-FR and CG-PR+ on the target orbit of every satellite (results cached per rounded rho)."""
    cache = {}
    rows = []
    t0 = time.time()
    for i, row in df.iterrows():
        key = round(row.rho, 3)
        if key not in cache:
            P = Problem(key)
            with np.errstate(all="ignore"):
                res = run_all_methods(P, x0)
            cache[key] = (P, res)
        P, res = cache[key]
        rec = dict(name=row["name"], purpose=row["purpose"], cls=row["class"], perigee_km=row.perigee_km,
                   apogee_km=row.apogee_km, rho=row.rho, ecc=row.ecc, kappa=P.kappa())
        for m, r in res.items():
            tag = {"GD (Armijo)": "gd", "CG (FR)": "fr", "CG (PR+)": "pr"}[m]
            rec[tag + "_iters"] = r["iters"]
            rec[tag + "_evals"] = r["nf"] + r["ng"]
            rec[tag + "_conv"] = r["converged"]
            rec[tag + "_err"] = r["err"]
        # physical accuracy: launch-speed error of the CG(PR+) solution (km/s -> m/s) w.r.t. the exact vis-viva answer
        # (exact answer of the cached, rounded-rho problem, so this isolates the optimizer error)
        sol = res["CG (PR+)"]["x"]
        rec["v_exact_kms"] = row.v_exact_kms
        rec["v_cg_kms"] = sol[1] * row.v_scale_kms
        rec["dv_error_ms"] = float(np.linalg.norm(sol - P.x_star)) * row.v_scale_kms * 1000
        rows.append(rec)
    print("  dataset loop: %d satellites, %d unique target shapes, %.1f s" % (len(df), len(cache), time.time() - t0))
    return pd.DataFrame(rows)


def plot_boxplot(res, path):
    classes = [c for c in ("LEO", "MEO", "GEO", "Elliptical", "Beyond-GEO") if (res.cls == c).any()]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for k, (col, ttl) in enumerate((("iters", "Iterations to converge"), ("evals", "Function + gradient evaluations"))):
        data, pos, colr = [], [], []
        for i, c in enumerate(classes):
            s = res[res.cls == c]
            data += [s["gd_" + col], s["pr_" + col]]
            pos += [i * 3, i * 3 + 1]
            colr += ["tab:red", "tab:blue"]
        bp = ax[k].boxplot(data, positions=pos, widths=.8, patch_artist=True)
        for patch, c in zip(bp["boxes"], colr):
            patch.set_facecolor(c); patch.set_alpha(.6)
        ax[k].set_xticks([i * 3 + .5 for i in range(len(classes))])
        ax[k].set_xticklabels(["%s\n(n=%d)" % (c, (res.cls == c).sum()) for c in classes])
        ax[k].set_yscale("log"); ax[k].set_title(ttl); ax[k].grid(alpha=.3, which="both")
    ax[0].legend([plt.Rectangle((0, 0), 1, 1, color="tab:red", alpha=.6), plt.Rectangle((0, 0), 1, 1, color="tab:blue", alpha=.6)],
                 ["GD (Armijo)", "CG (PR+)"])
    fig.suptitle("GD vs CG over real satellite target orbits, by orbit class")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)



def plot_required_speed(res, path):
    """Part D: the answer itself - required launch speed at perigee (km/s) for every satellite."""
    classes = [c for c in ("LEO", "MEO", "GEO", "Elliptical", "Beyond-GEO") if (res.cls == c).any()]
    cols = dict(zip(("LEO", "MEO", "GEO", "Elliptical", "Beyond-GEO"), ("tab:blue", "tab:green", "tab:orange", "tab:red", "tab:purple")))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for c in classes:
        s_ = res[res.cls == c]
        ax[0].scatter(s_.perigee_km, s_.v_cg_kms, s=12, alpha=.6, color=cols[c], label="%s (n=%d)" % (c, len(s_)))
    h = np.geomspace(max(100, res.perigee_km.min()), res.perigee_km.max() * 1.05, 200)
    ax[0].plot(h, np.sqrt(MU / (R_EARTH + h)), "k--", lw=1, label="circular speed at that altitude")
    ax[0].set_xscale("log"); ax[0].set_xlabel("perigee altitude (km)"); ax[0].set_ylabel("required launch speed at perigee (km/s)")
    ax[0].set_title("Speed found by CG for each real satellite orbit"); ax[0].grid(alpha=.3, which="both"); ax[0].legend(fontsize=8)
    data = [res[res.cls == c].v_cg_kms for c in classes]
    bp = ax[1].boxplot(data, patch_artist=True)
    for patch, c in zip(bp["boxes"], classes):
        patch.set_facecolor(cols[c]); patch.set_alpha(.6)
    ax[1].set_xticklabels(["%s\n(median %.2f)" % (c, np.median(d)) for c, d in zip(classes, data)])
    ax[1].set_ylabel("km/s"); ax[1].set_title("Required speed by orbit class"); ax[1].grid(alpha=.3)
    fig.suptitle("The answer: launch speed at perigee needed to reach each real satellite's orbit")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def orbit_from_velocity(x, rp_km):
    """Dimensional perigee altitude, apogee altitude (km) and eccentricity of the orbit produced by the launch
    velocity x=(vr,vt) (non-dimensional) at the launch point r=(1,0)."""
    vr, vt = x
    e = float(np.hypot(vt * vt - 1.0, -vr * vt))
    p = vt * vt
    peri = p / (1 + e) * rp_km - R_EARTH
    apo = p / (1 - e) * rp_km - R_EARTH if e < 1 else np.inf
    return peri, apo, e


SENS_CASES = [("ISS (LEO)", 408, 419), ("GPS (MEO)", 20180, 20200), ("GEO", 35780, 35792), ("Molniya", 500, 39800)]


def sensitivity_study(out_png, out_csv, tol_km=10.0):
    """Part C: how wrong is the orbit if the launch speed is slightly wrong?  (first-order: 1/2 d^T H d)"""
    rows = []
    for name, hp, ha in SENS_CASES:
        rp = R_EARTH + hp
        rho = (R_EARTH + ha) / rp
        P = Problem(rho)
        sc = np.sqrt(MU / rp)                    # km/s per non-dimensional speed unit
        peri0, apo0, e0 = orbit_from_velocity(P.x_star, rp)
        H = P.hessian_star()
        for label, d in (("tangential", np.array([0.0, 1.0])), ("radial", np.array([1.0, 0.0]))):
            delta = d * (1e-3 / sc)              # a 1 m/s error, non-dimensional
            x = P.x_star + delta
            peri, apo, e = orbit_from_velocity(x, rp)

            def size_err(m):                     # orbit-size error (km) for an m m/s speed error
                pp, aa, ee = orbit_from_velocity(P.x_star + d * (m * 1e-3 / sc), rp)
                return max(abs(pp - peri0), abs(aa - apo0)) if ee < 1 else np.inf
            if size_err(500.0) < tol_km:
                tol = np.inf                     # tolerance beyond 500 m/s
            else:
                lo, hi = 0.0, 500.0
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if size_err(mid) < tol_km else (lo, mid)
                tol = 0.5 * (lo + hi)
            rows.append(dict(orbit=name, kappa=P.kappa(), error_type=label, d_perigee_km=peri - peri0, d_apogee_km=apo - apo0,
                             d_ecc=e - e0, new_ecc=e, J_exact=P.J_raw(x), J_hessian=0.5 * delta @ H @ delta,
                             tolerance_ms=tol))
    df = pd.DataFrame(rows)
    df["J_ratio"] = df.J_exact / df.J_hessian
    df.to_csv(out_csv, index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    names = [n for n, _, _ in SENS_CASES]
    xs = np.arange(len(names)); w = .38
    for k, (lab, col) in enumerate((("tangential", "tab:red"), ("radial", "tab:blue"))):
        s_ = df[df.error_type == lab]
        size = np.maximum(s_.d_perigee_km.abs(), s_.d_apogee_km.abs().replace(np.inf, np.nan)).values
        ax[0].bar(xs + (k - .5) * w, size, w, color=col, label="%s error" % lab)
        tol = s_.tolerance_ms.replace(np.inf, 500).values
        b = ax[1].bar(xs + (k - .5) * w, tol, w, color=col, label="%s error" % lab)
        for rect, t in zip(b, s_.tolerance_ms.values):
            if not np.isfinite(t):
                rect.set_hatch("//")
    ax[0].set_yscale("log"); ax[0].set_xticks(xs); ax[0].set_xticklabels(names)
    ax[0].set_ylabel("change in perigee/apogee altitude (km)"); ax[0].set_title("Effect of a 1 m/s launch-speed error")
    for a in ax:                                           # value labels on every bar
        for rect in a.patches:
            hgt = rect.get_height()
            if hgt > 0:
                a.text(rect.get_x() + rect.get_width() / 2, hgt * 1.08, "%.3g" % hgt, ha="center", va="bottom", fontsize=7)
    ax[1].set_xticks(xs); ax[1].set_xticklabels(names); ax[1].set_yscale("log"); ax[1].set_ylim(0.05, 1500)
    ax[1].set_ylabel("m/s"); ax[1].set_title("Speed error that moves perigee or apogee by %g km" % tol_km)
    for a in ax:
        a.grid(alpha=.3, which="both"); a.legend(fontsize=8)
    fig.suptitle("Sensitivity of the orbit to launch-speed errors (from the Hessian / exact orbit formulas)")
    fig.tight_layout(); fig.savefig(out_png, dpi=150); plt.close(fig)
    return df



def india_subset(df, res_df, out_csv, out_png):
    """Indian satellites (country column) and the ISRO subset (operator column) from the real-data run."""
    res_df = res_df.copy()
    res_df["country"] = df["country"].values
    res_df["operator"] = df["operator"].values
    ind = res_df[res_df.country.str.contains("India", case=False, na=False)]
    if ind.empty:
        print("  (no country information / no Indian satellites found in this dataset: skipping India analysis)")
        return None
    isro = ind.operator.str.contains("ISRO|Indian Space Research", case=False, na=False)
    ind = ind.assign(isro=isro.values)
    ind[["name", "operator", "cls", "perigee_km", "apogee_km", "rho", "kappa", "gd_iters", "pr_iters", "v_cg_kms", "dv_error_ms"]].to_csv(out_csv, index=False)
    g = ind.groupby("cls").agg(n=("name", "count"), median_v_kms=("v_cg_kms", "median"), gd_iters=("gd_iters", "median"), cg_iters=("pr_iters", "median"))
    print("  Indian satellites: %d (of which operator contains ISRO: %d)" % (len(ind), int(isro.sum())))
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(g.to_string())
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.scatter(res_df.perigee_km, res_df.v_cg_kms, s=8, color="lightgray", label="all satellites (UCS)")
    ax.scatter(ind.perigee_km, ind.v_cg_kms, s=26, color="tab:orange", edgecolor="k", linewidth=.4, label="Indian satellites (n=%d)" % len(ind))
    ax.scatter(ind[ind.isro].perigee_km, ind[ind.isro].v_cg_kms, s=60, facecolors="none", edgecolors="tab:green", linewidth=1.4, label="operator ISRO (n=%d)" % int(isro.sum()))
    h = np.geomspace(max(100, res_df.perigee_km.min()), res_df.perigee_km.max() * 1.05, 200)
    ax.plot(h, np.sqrt(MU / (R_EARTH + h)), "k--", lw=1, label="circular speed")
    ax.set_xscale("log"); ax.set_xlabel("perigee altitude (km)"); ax.set_ylabel("required launch speed at perigee (km/s)")
    ax.set_title("Indian / ISRO satellite orbits among all UCS satellites"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_png, dpi=150); plt.close(fig)
    return ind

# =====================================================================
# 7. Main
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="path to UCS Satellite Database (xlsx/xls/csv/txt)")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--quick", action="store_true", help="fast test run")
    ap.add_argument("--max-sats", type=int, default=None, help="randomly subsample this many satellites")
    ap.add_argument("--country", default=None, help="run the whole real-data experiment only for satellites of this country, e.g. India")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    O = lambda f: os.path.join(args.out, f)
    x0 = np.array([0.3, 0.6])      # same non-dimensional starting guess for every satellite
    warnings.filterwarnings("ignore")

    print("=" * 70)
    print("STEP 1: correctness checks")
    err = check_gradient()
    print("  analytic gradient vs finite differences, worst relative error over 200 random cases: %.2e" % err)
    for rho, w in ((1.0, (1, 1)), (6.7, (1, 1)), (6.7, (10, 1)), (20, (1, 1))):
        P = Problem(rho, *w)
        print("  rho=%5.1f w=%s : kappa analytic = %8.2f | kappa from numerical Hessian = %8.2f" %
              (rho, w, P.kappa(), check_hessian(P)))

    print("=" * 70)
    print("STEP 2: sample missions (also checked against scipy.optimize CG)")
    sample = add_orbit_columns(pd.DataFrame(SAMPLE_SATS, columns=["name", "perigee_km", "apogee_km"]))
    rows = []
    showcase = None
    for _, s in sample.iterrows():
        P = Problem(s.rho)
        res = run_all_methods(P, x0)
        sp = scipy_reference(P, x0)
        for m, r in res.items():
            rows.append(dict(satellite=s["name"], class_=s["class"], rho=round(s.rho, 3), kappa=round(P.kappa(), 1), method=m,
                             iters=r["iters"], f_evals=r["nf"], g_evals=r["ng"], converged=r["converged"],
                             err_vs_exact=r["err"], v_launch_kms=r["x"][1] * s.v_scale_kms, v_exact_kms=s.v_exact_kms))
        rows.append(dict(satellite=s["name"], class_=s["class"], rho=round(s.rho, 3), kappa=round(P.kappa(), 1), method="SciPy CG (reference)",
                         iters=sp.nit, f_evals=sp.nfev, g_evals=sp.njev, converged=bool(sp.success),
                         err_vs_exact=float(np.linalg.norm(sp.x - P.x_star)), v_launch_kms=sp.x[1] * s.v_scale_kms,
                         v_exact_kms=s.v_exact_kms))
        if s["name"].startswith("Molniya"):
            showcase = (s, P, res)
    tab = pd.DataFrame(rows)
    tab.to_csv(O("sample_missions_results.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3g}".format):
        print(tab[["satellite", "rho", "kappa", "method", "iters", "f_evals", "g_evals", "converged", "err_vs_exact"]].to_string(index=False))

    s, P, res = showcase
    plot_convergence(res, "Convergence - %s target orbit (rho=%.2f, kappa=%.0f)" % (s["name"], s.rho, P.kappa()), O("fig1_convergence.png"))
    plot_contour(P, res, "Optimizer paths - %s (rho=%.2f)" % (s["name"], s.rho), O("fig2_contour_paths.png"))
    plot_fixed_step(P, x0, O("fig3_fixed_step_sensitivity.png"))

    print("=" * 70)
    print("STEP 3: kappa study (iterations vs condition number)")
    kdf = kappa_study(O("fig4_kappa_study.png"), O("kappa_study.csv"), args.quick)
    print("  saved fig4_kappa_study.png ; max |kappa_analytic - kappa_numeric|/kappa = %.1e" %
          (abs(kdf.kappa - kdf.kappa_numeric) / kdf.kappa).max())

    print("=" * 70)
    print("STEP 4: basin-of-convergence map")
    nb = 15 if args.quick else 31
    fails, total = basin_map(6.7, O("fig5_basin_map.png"), n=nb)
    print("  starts: %d | GD: %s | CG: %s" % (total, fails["GD"], fails["CG"]))

    print("=" * 70)
    print("STEP 5: real-data experiment")
    path = find_dataset(args.data)
    try:
        df = load_dataset(path) if path else sample_dataset()
    except Exception as e:
        print("\n  !! Could not use dataset file %s\n  !! reason: %s\n  !! Falling back to the built-in sample.\n" % (path, e))
        df = sample_dataset()
    if args.country:
        keep = df.country.str.contains(args.country, case=False, na=False)
        print("  --country %s: keeping %d of %d satellites" % (args.country, keep.sum(), len(df)))
        df = df[keep].reset_index(drop=True)
    if args.max_sats and len(df) > args.max_sats:
        df = df.sample(args.max_sats, random_state=0).reset_index(drop=True)
    elif args.quick and len(df) > 300:
        df = df.sample(300, random_state=0).reset_index(drop=True)
    df = add_orbit_columns(df)
    res_df = dataset_experiment(df, x0, args.out, args.quick)
    res_df.to_csv(O("dataset_results.csv"), index=False)
    plot_boxplot(res_df, O("fig6_dataset_boxplot.png"))
    plot_required_speed(res_df, O("fig7_required_speed.png"))
    print("  India / ISRO subset:")
    india_subset(df, res_df, O("india_satellites.csv"), O("fig9_india_isro.png"))

    g = res_df.groupby("cls").agg(n=("name", "count"), median_rho=("rho", "median"),
                                  gd_iters=("gd_iters", "median"), fr_iters=("fr_iters", "median"), pr_iters=("pr_iters", "median"),
                                  gd_evals=("gd_evals", "median"), pr_evals=("pr_evals", "median"),
                                  gd_conv=("gd_conv", "mean"), pr_conv=("pr_conv", "mean"),
                                  median_v_kms=("v_cg_kms", "median"), max_dv_err_ms=("dv_error_ms", "max"))
    g["speedup_iters(GD/CG)"] = g.gd_iters / g.pr_iters
    g["speedup_evals(GD/CG)"] = g.gd_evals / g.pr_evals
    g.to_csv(O("summary_by_class.csv"))
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.3g}".format):
        print(g.to_string())
    print("\n  overall: GD converged for %.1f%% of satellites, CG(PR+) for %.1f%%; "
          "worst launch-speed error of CG(PR+) = %.2e m/s" %
          (100 * res_df.gd_conv.mean(), 100 * res_df.pr_conv.mean(), res_df.dv_error_ms.max()))
    print("=" * 70)
    print("STEP 6: sensitivity of the orbit to launch-speed errors")
    sdf = sensitivity_study(O("fig8_sensitivity.png"), O("sensitivity.csv"))
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.3g}".format):
        print(sdf[["orbit", "kappa", "error_type", "d_perigee_km", "d_apogee_km", "new_ecc", "J_ratio", "tolerance_ms"]].to_string(index=False))
    print("\nAll outputs written to: %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
