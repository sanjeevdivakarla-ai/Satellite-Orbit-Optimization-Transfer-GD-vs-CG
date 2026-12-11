/* Part B live solver: the same mathematics as transfer_opt.py, written in JavaScript so the
   dashboard can solve the 6-variable two-burn transfer in the browser.
   Units: mu = 1, length = target radius r_t, speed = sqrt(mu/r_t), time = sqrt(r_t^3/mu). */
(function (root) {
  "use strict";
  const MU = 398600.4418, RE = 6378.137, PARK = 185.0, EPS_FUEL = 1e-10;

  // ---------- vectors ----------
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => Math.sqrt(dot(a, a));
  const vdot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const vnorm = (a) => Math.sqrt(vdot(a, a));
  const vaxpy = (x, t, d) => x.map((v, i) => v + t * d[i]);

  // ---------- orbit algebra ----------
  function elements(r, v) {
    const h = cross(r, v), rn = norm(r);
    const e = sub(cross(v, h), mul(r, 1 / rn));
    const E = 0.5 * dot(v, v) - 1 / rn;
    return { h, e, E };
  }
  const inclination = (h) => Math.atan2(Math.hypot(h[0], h[1]), h[2]);
  function frame(r, v) {                       // rows R, T, N
    const R = mul(r, 1 / norm(r)), h = cross(r, v), N = mul(h, 1 / norm(h));
    return [R, cross(N, R), N];
  }
  const fromLocal = (F, x) => add(add(mul(F[0], x[0]), mul(F[1], x[1])), mul(F[2], x[2]));
  function apoapsis(r, v) {
    const { h, e, E } = elements(r, v);
    if (E >= 0) return null;
    const a = -1 / (2 * E), en = norm(e);
    const eh = en > 1e-12 ? mul(e, 1 / en) : mul(r, 1 / norm(r));
    const rA = mul(eh, -a * (1 + en)), rAn = norm(rA), hn = norm(h);
    const vA = mul(cross(mul(h, 1 / hn), mul(rA, 1 / rAn)), hn / rAn);
    return { rA, vA };
  }

  // ---------- problem (mirrors TransferProblem in transfer_opt.py) ----------
  function Problem(i0Deg, targetAltKm, itDeg, W, parkAltKm) {
    const P = {};
    P.L = RE + targetAltKm; P.VU = Math.sqrt(MU / P.L); P.TU = Math.sqrt(P.L ** 3 / MU);
    P.r0 = (RE + (parkAltKm || PARK)) / P.L;
    P.i0 = i0Deg * Math.PI / 180; P.it = itDeg * Math.PI / 180; P.W = W;
    const v0 = Math.sqrt(1 / P.r0);
    P.r1 = [P.r0, 0, 0];
    P.v1 = mul([0, Math.cos(P.i0), Math.sin(P.i0)], v0);
    P.F1 = frame(P.r1, P.v1);
    P.ht = [0, -Math.sin(P.it), Math.cos(P.it)];
    const aT = 0.5 * (P.r0 + 1);
    P.xHohmann = [0, Math.sqrt(2 / P.r0 - 1 / aT) - v0, 0, 0, 1 - Math.sqrt(2 - 1 / aT), 0];
    P.nf = 0; P.ng = 0;
    P.afterBurn1 = (x) => add(P.v1, fromLocal(P.F1, x.slice(0, 3)));
    P.finalState = (x) => {
      const s = apoapsis(P.r1, P.afterBurn1(x));
      if (!s) return null;
      return { r: s.rA, v: add(s.vA, fromLocal(frame(s.rA, s.vA), x.slice(3))), rA: s.rA, vA: s.vA };
    };
    P.fuel = (x) => Math.sqrt(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + EPS_FUEL) + Math.sqrt(x[3] ** 2 + x[4] ** 2 + x[5] ** 2 + EPS_FUEL);
    P.Jraw = (x) => {
      const s = P.finalState(x);
      if (!s) return Infinity;
      const { h, e, E } = elements(s.r, s.v);
      if (!(E < 0)) return Infinity;
      const a = -1 / (2 * E), hh = mul(h, 1 / norm(h)), dh = sub(hh, P.ht);
      const v = P.W * ((a - 1) ** 2 + dot(e, e) + dot(dh, dh)) + P.fuel(x);
      return Number.isFinite(v) ? v : Infinity;
    };
    P.gradRaw = (x, hstep) => {
      const h = hstep || 1e-7, g = new Array(6);
      for (let k = 0; k < 6; k++) {
        const xp = x.slice(), xm = x.slice(); xp[k] += h; xm[k] -= h;
        g[k] = (P.Jraw(xp) - P.Jraw(xm)) / (2 * h);
      }
      return g;
    };
    P.J = (x) => { P.nf++; return P.Jraw(x); };
    P.grad = (x) => { P.ng++; return P.gradRaw(x); };
    P.describe = (x) => {
      const s = P.finalState(x);
      const { h, e, E } = elements(s.r, s.v);
      const a = -1 / (2 * E), hh = mul(h, 1 / norm(h));
      const hb = cross(P.r1, P.afterBurn1(x));
      const t = transferInfo(P, x);
      return {
        dv1: Math.hypot(x[0], x[1], x[2]) * P.VU, dv2: Math.hypot(x[3], x[4], x[5]) * P.VU,
        dvTotal: (Math.hypot(x[0], x[1], x[2]) + Math.hypot(x[3], x[4], x[5])) * P.VU,
        radiusErrKm: (a - 1) * P.L, ecc: norm(e),
        planeErrDeg: Math.acos(Math.max(-1, Math.min(1, dot(hh, P.ht)))) * 180 / Math.PI,
        inclDeg: inclination(h) * 180 / Math.PI,
        planeChange1Deg: (P.i0 - inclination(hb)) * 180 / Math.PI,
        burn1ms: x.slice(0, 3).map((v) => v * P.VU * 1000), burn2ms: x.slice(3).map((v) => v * P.VU * 1000),
        transfer: t,
      };
    };
    return P;
  }

  // transfer orbit: perigee / apogee altitude and coast time from burn 1 to burn 2 (Kepler's equation)
  function transferInfo(P, x) {
    const vb = P.afterBurn1(x);
    const { h, e, E } = elements(P.r1, vb);
    const a = -1 / (2 * E), en = norm(e);
    const rp = a * (1 - en), ra = a * (1 + en);
    let nu = en > 1e-12 ? Math.acos(Math.max(-1, Math.min(1, dot(e, P.r1) / (en * norm(P.r1))))) : 0;
    if (dot(P.r1, vb) < 0) nu = 2 * Math.PI - nu;
    let tof = 0;
    if (en > 1e-9) {
      const Ea = 2 * Math.atan(Math.sqrt((1 - en) / (1 + en)) * Math.tan(nu / 2));
      const M1 = Ea - en * Math.sin(Ea);
      tof = (Math.PI - M1) * Math.sqrt(a ** 3);
    } else tof = Math.PI * Math.sqrt(a ** 3);
    return { perigeeAltKm: rp * P.L - RE, apogeeAltKm: ra * P.L - RE, ecc: en, coastHours: tof * P.TU / 3600, a, en, nu1: nu };
  }

  // ---------- line searches and optimizers (ported from satellite_opt.py) ----------
  function armijo(P, x, d, fx, gd, a0 = 1.0, c1 = 1e-4, shrink = 0.5) {
    let a = a0, fn = Infinity;
    for (let i = 0; i < 60; i++) {
      fn = P.J(vaxpy(x, a, d));
      if (Number.isFinite(fn) && fn <= fx + c1 * a * gd) return [a, fn];
      a *= shrink;
    }
    return [a, fn];
  }

  function wolfe(P, x, d, fx, gx, c1 = 1e-4, c2 = 0.1, a = 1.0, aMax = 100.0, maxIt = 30) {
    const gd0 = vdot(gx, d);
    const ev = (t) => {
      const xn = vaxpy(x, t, d), f = P.J(xn);
      const g = Number.isFinite(f) ? P.grad(xn) : gx;
      return [f, g, vdot(g, d)];
    };
    const zoom = (lo, fLo, dpLo, hi, fHi) => {
      let best = null;
      for (let it = 0; it < maxIt; it++) {
        const denom = 2.0 * (fHi - fLo - dpLo * (hi - lo));
        let t = (denom !== 0 && Number.isFinite(denom)) ? lo - dpLo * (hi - lo) ** 2 / denom : 0.5 * (lo + hi);
        const loB = Math.min(lo, hi), hiB = Math.max(lo, hi);
        if (!(loB + 0.1 * (hiB - loB) < t && t < hiB - 0.1 * (hiB - loB))) t = 0.5 * (lo + hi);
        const [f, g, dp] = ev(t);
        if (!Number.isFinite(f) || f > fx + c1 * t * gd0 || f >= fLo) { hi = t; fHi = f; }
        else {
          best = [t, f, g];
          if (Math.abs(dp) <= -c2 * gd0) return [t, f, g];
          if (dp * (hi - lo) >= 0) { hi = lo; fHi = fLo; }
          lo = t; fLo = f; dpLo = dp;
        }
      }
      if (best === null) {
        const t = 1e-8 / Math.max(1.0, vnorm(d));
        const [f, g] = ev(t);
        return [t, f, g];
      }
      return best;
    };
    let aPrev = 0.0, fPrev = fx, dpPrev = gd0, g = gx;
    for (let i = 0; i < maxIt; i++) {
      const r = ev(a); const f = r[0], dp = r[2]; g = r[1];
      if (!Number.isFinite(f) || f > fx + c1 * a * gd0 || (i > 0 && f >= fPrev)) return zoom(aPrev, fPrev, dpPrev, a, f);
      if (Math.abs(dp) <= -c2 * gd0) return [a, f, g];
      if (dp >= 0) return zoom(a, f, dp, aPrev, fPrev);
      aPrev = a; fPrev = f; dpPrev = dp;
      a = Math.min(2.0 * a, aMax);
    }
    return [aPrev, fPrev, g];
  }

  function result(P, x, hx, hJ, hg, status, tol) {
    const g = P.gradRaw(x), gn = vnorm(g);
    return { x, iters: hx.length - 1, nf: P.nf, ng: P.ng, gnorm: gn, converged: status === "ok" && gn < tol, status, histX: hx, histJ: hJ, histG: hg };
  }

  function gradientDescent(P, x0, tol = 1e-6, maxIter = 10000) {
    P.nf = 0; P.ng = 0;
    let x = x0.slice(), fx = P.J(x), g = P.grad(x);
    const hx = [x.slice()], hJ = [fx], hg = [vnorm(g)];
    let status = "ok";
    for (let k = 0; k < maxIter; k++) {
      if (vnorm(g) < tol) return result(P, x, hx, hJ, hg, status, tol);
      const d = g.map((v) => -v);
      const [a, fn] = armijo(P, x, d, fx, vdot(g, d));
      x = vaxpy(x, a, d);
      if (!Number.isFinite(fn) || vnorm(x) > 1e8) { status = "diverged"; break; }
      fx = fn; g = P.grad(x);
      hx.push(x.slice()); hJ.push(fx); hg.push(vnorm(g));
      if (k === maxIter - 1) status = "max_iter";
    }
    return result(P, x, hx, hJ, hg, status, tol);
  }

  function conjugateGradient(P, x0, variant = "PR+", tol = 1e-6, maxIter = 5000) {
    P.nf = 0; P.ng = 0;
    let x = x0.slice(), fx = P.J(x), g = P.grad(x), d = g.map((v) => -v);
    const hx = [x.slice()], hJ = [fx], hg = [vnorm(g)];
    let status = "ok";
    for (let k = 0; k < maxIter; k++) {
      if (vnorm(g) < tol) return result(P, x, hx, hJ, hg, status, tol);
      let gd = vdot(g, d);
      if (gd >= 0) { d = g.map((v) => -v); gd = -vdot(g, g); }
      const a0 = k > 0 ? 1.0 : Math.min(1.0, 1.0 / vnorm(g));
      const [a, fn, gn] = wolfe(P, x, d, fx, g, 1e-4, 0.1, a0);
      x = vaxpy(x, a, d);
      if (!Number.isFinite(fn) || vnorm(x) > 1e8) { status = "diverged"; break; }
      const beta = variant === "FR" ? vdot(gn, gn) / vdot(g, g) : Math.max(0, vdot(gn, gn.map((v, i) => v - g[i])) / vdot(g, g));
      d = gn.map((v, i) => -v + beta * d[i]);
      fx = fn; g = gn;
      hx.push(x.slice()); hJ.push(fx); hg.push(vnorm(g));
      if (k === maxIter - 1) status = "max_iter";
    }
    return result(P, x, hx, hJ, hg, status, tol);
  }

  // ---------- condition number: numerical Hessian + Jacobi eigenvalues ----------
  function hessian(P, x, h = 1e-5) {
    const H = [...Array(6)].map(() => new Array(6).fill(0));
    for (let k = 0; k < 6; k++) {
      const xp = x.slice(), xm = x.slice(); xp[k] += h; xm[k] -= h;
      const gp = P.gradRaw(xp), gm = P.gradRaw(xm);
      for (let i = 0; i < 6; i++) H[i][k] = (gp[i] - gm[i]) / (2 * h);
    }
    for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) { const m = 0.5 * (H[i][j] + H[j][i]); H[i][j] = m; H[j][i] = m; }
    return H;
  }
  function eigSym(A0) {
    const n = A0.length, A = A0.map((r) => r.slice());
    for (let sweep = 0; sweep < 100; sweep++) {
      let off = 0;
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] ** 2;
      if (off < 1e-22) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk;
        }
      }
    }
    return A.map((r, i) => r[i]).sort((a, b) => a - b);
  }
  function kappa(P, x) { const ev = eigSym(hessian(P, x)); return { kappa: ev[5] / ev[0], ev }; }

  // ---------- Lagrange split (independent check) ----------
  function lagrange(P) {
    const r0 = P.r0, Di = P.i0 - P.it, v0 = Math.sqrt(1 / r0), aT = 0.5 * (r0 + 1);
    const vp = Math.sqrt(2 / r0 - 1 / aT), vA = Math.sqrt(2 - 1 / aT), vt = 1.0;
    const dv1 = (d) => Math.sqrt(v0 ** 2 + vp ** 2 - 2 * v0 * vp * Math.cos(d));
    const dv2 = (d) => Math.sqrt(vA ** 2 + vt ** 2 - 2 * vA * vt * Math.cos(d));
    const g = (d1) => v0 * vp * Math.sin(d1) / dv1(d1) - vA * vt * Math.sin(Di - d1) / dv2(Di - d1);
    let d1 = 0;
    if (Math.abs(Di) > 1e-12) {
      let lo = 0, hi = Di;
      for (let i = 0; i < 200; i++) { const mid = 0.5 * (lo + hi); if (g(mid) * Math.sign(Di) < 0) lo = mid; else hi = mid; }
      d1 = 0.5 * (lo + hi);
    }
    const d2 = Di - d1;
    const lam = Math.abs(Di) > 1e-12 ? vA * vt * Math.sin(d2) / dv2(d2) : 0;
    return { d1Deg: d1 * 180 / Math.PI, d2Deg: d2 * 180 / Math.PI, dvTotal: (dv1(d1) + dv2(d2)) * P.VU, lam, lamKmsPerDeg: lam * P.VU * Math.PI / 180 };
  }

  // ---------- path geometry for drawing ----------
  function orbitPoints(r, v, n = 360, nuFrom = 0, nuTo = 2 * Math.PI) {
    const { h, e, E } = elements(r, v);
    const a = -1 / (2 * E), en = norm(e), hh = mul(h, 1 / norm(h));
    const p = en > 1e-9 ? mul(e, 1 / en) : mul(r, 1 / norm(r));
    const q = cross(hh, p), sl = a * (1 - en * en), pts = [];
    for (let i = 0; i <= n; i++) {
      const nu = nuFrom + (nuTo - nuFrom) * i / n, rr = sl / (1 + en * Math.cos(nu));
      pts.push(add(mul(p, rr * Math.cos(nu)), mul(q, rr * Math.sin(nu))));
    }
    return pts;
  }
  // position at time t (non-dim) after a state (r, v), by Kepler's equation
  function propagate(r, v, t) {
    const { h, e, E } = elements(r, v);
    const a = -1 / (2 * E), en = norm(e), hh = mul(h, 1 / norm(h));
    const p = en > 1e-9 ? mul(e, 1 / en) : mul(r, 1 / norm(r)), q = cross(hh, p);
    let nu0 = Math.atan2(dot(r, q), dot(r, p));
    const E0 = 2 * Math.atan(Math.sqrt((1 - en) / (1 + en)) * Math.tan(nu0 / 2));
    let M = E0 - en * Math.sin(E0) + t / Math.sqrt(a ** 3), Ek = M;
    for (let i = 0; i < 30; i++) Ek -= (Ek - en * Math.sin(Ek) - M) / (1 - en * Math.cos(Ek));
    const nu = 2 * Math.atan2(Math.sqrt(1 + en) * Math.sin(Ek / 2), Math.sqrt(1 - en) * Math.cos(Ek / 2));
    const rr = a * (1 - en * Math.cos(Ek));
    return add(mul(p, rr * Math.cos(nu)), mul(q, rr * Math.sin(nu)));
  }
  function path(P, x) {
    const vb = P.afterBurn1(x);
    const s = apoapsis(P.r1, vb);
    if (!s) return null;
    const fs = P.finalState(x);
    const ti = transferInfo(P, x);
    return {
      park: orbitPoints(P.r1, P.v1, 240),
      transfer: (() => { const T = ti.coastHours * 3600 / P.TU, pts = []; for (let k = 0; k <= 240; k++) pts.push(propagate(P.r1, vb, T * k / 240)); return pts; })(),
      final: orbitPoints(fs.r, fs.v, 360),
      target: orbitPoints([1, 0, 0], mul([0, Math.cos(P.it), Math.sin(P.it)], 1), 360),
      burn1: P.r1, burn2: s.rA, vb, rA: s.rA, vf: fs.v, coastT: ti.coastHours * 3600 / P.TU,
    };
  }

  const api = { Problem, gradientDescent, conjugateGradient, kappa, lagrange, path, propagate, transferInfo, RE, MU };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.PartB = api;
})(typeof window !== "undefined" ? window : globalThis);
