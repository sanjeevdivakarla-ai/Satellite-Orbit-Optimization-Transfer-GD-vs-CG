# Satellite initial-velocity optimization: Gradient Descent vs Conjugate Gradient
22MAT220 Mathematics for Computing-III, End Semester Project (Theme A: Optimization)

## Run it
```
pip install -r requirements.txt
# put the UCS Satellite Database file (xlsx / xls / csv / txt) in the data/ folder
python satellite_opt.py                  # full run, ~1-3 min (more for the full UCS file)
python satellite_opt.py --quick          # fast test
python satellite_opt.py --data path/to/file.xlsx --max-sats 1500
```
If no dataset file is found, it runs on a built-in sample of 9 approximate real orbits (ISS, Hubble, Starlink,
GPS, Galileo, GEO, Molniya, ...), so it always works. Results go to `results/`. A ready-made run on the built-in
sample is in `results_sample/`.

## What the project does
* Launch point: perigee of the target orbit. Unknowns: radial and tangential launch speed x = (v_r, v_t).
* Physics gives the orbit from x: specific energy (size) and eccentricity vector (shape and orientation).
* Objective J(x) = w1*(energy error)^2 + w2*|eccentricity-vector error|^2. J = 0 exactly when the orbit is the target.
* Exact answer (vis-viva): v_r = 0, v_t = sqrt(2*rho/(1+rho)) in units of sqrt(mu/r_perigee), rho = apogee radius / perigee radius.
* GD (Armijo backtracking) and nonlinear CG (Fletcher-Reeves and Polak-Ribiere+, strong-Wolfe line search) are written
  from scratch; SciPy's CG is used only as an outside check.
* Real data: each satellite's perigee/apogee from the UCS database is a target orbit; both methods must recover the launch speed.

## Key theory (what to explain in the viva)
Near the optimum the Hessian is diagonal: H = diag(2 w2 V^2, 2 V^2 (w1 (1+rho)^2 + 4 w2)), V = v_t*.
So kappa = 4 + (w1/w2)(1+rho)^2. It depends on the orbit shape rho, not on altitude, so LEO, MEO and GEO circular
orbits all have kappa = 8 with equal weights, and elliptical orbits (Molniya, rho ~ 6.7) have kappa ~ 63.
GD error shrinks by about (kappa-1)/(kappa+1) per step; CG by about (sqrt(kappa)-1)/(sqrt(kappa)+1).
The script checks the analytic gradient (finite differences, error ~1e-10) and the analytic kappa (numerical Hessian, matches).

## Files in results/
| File | Shows |
|---|---|
| fig1_convergence.png | J and gradient norm vs iteration (Molniya orbit) |
| fig2_contour_paths.png | GD zig-zag vs CG path on the contours of J |
| fig3_fixed_step_sensitivity.png | fixed-step GD works only below the stability limit 2/lambda_max |
| fig4_kappa_study.png | iterations vs kappa, and analytic vs numerical kappa |
| fig5_basin_map.png | where GD and CG end when started from a grid of guesses |
| fig6_dataset_boxplot.png | iterations and evaluations by orbit class over the dataset |
| sample_missions_results.csv, dataset_results.csv, summary_by_class.csv, kappa_study.csv | all numbers |

## Results on the built-in sample (rerun on the UCS file for your final numbers)
* Circular orbits (kappa = 8): GD ~18-21 iterations, CG(PR+) 8. All three methods recover the exact speed to ~1e-9.
* Molniya (kappa ~ 63): GD 577 iterations, CG(PR+) 11, CG(FR) 22. SciPy's CG: 11.
* Condition-number sweep: GD iterations grow roughly in proportion to kappa and hit the 20,000-iteration cap
  (plateau in fig4, counted as "not converged"); CG grows only slowly, as the sqrt(kappa) theory predicts.
* Basin map (rho = 6.7): from 961 starting guesses CG always reaches the intended prograde optimum; GD reaches it
  from 695 and ends at the mirror (retrograde) optimum (0, -V) from 266, because its large first steps jump
  across v_t = 0. That mirror solution is the same orbit shape flown backwards, so it is a valid minimum but not the intended one.

## Honest limitations (say these before the examiner does)
1. Built-in sample orbits are approximate values typed from memory. The numbers for your report must come from the UCS file.
2. The code was tested on the built-in sample and on a synthetic file with UCS-style headers, not on the real UCS download.
   Column matching is by keywords ("perigee", "apogee", "name", "class of orbit"). If it fails it prints the columns it found.
3. For speed, satellites with the same rho (rounded to 3 decimals) share one optimizer run. The result depends only on rho.
4. Two-body physics, impulsive burn, launch at perigee, single burn. No drag, J2, or multi-burn transfer (future work).
5. CG's first trial step is scaled by 1/|g| and GD's is 1; this contributes to the basin-map difference, so don't over-claim it.
6. The objective (energy + eccentricity vector) is our own choice of "distance to the target orbit". Other choices change kappa.
7. The condition-number formula is exact only at the optimum; far away J is nonquadratic (quartic), which is why CG needs ~8-20 iterations and not 2.

## Likely viva questions
* Why does GD zig-zag? Elongated contours (large kappa): the negative gradient points across the valley, not along it.
* Why is CG faster? Directions are conjugate with respect to the Hessian, so progress along one direction is not undone; theory rate uses sqrt(kappa).
* What is kappa here and where does it come from? Ratio of the Hessian's largest and smallest eigenvalues, kappa = 4 + (w1/w2)(1+rho)^2.
* Why not 2 iterations for CG in 2 variables? That holds only for an exact quadratic with exact line search; J is quartic.
* How do you know the answer is right? Matches the analytic vis-viva speed (error ~1e-9) and SciPy's CG.

---

# Part B: multivariable version (6 variables), two-burn transfer with a plane change

Ma'am asked for a multivariate input instead of just the two velocity components at perigee. Part A has a
closed-form answer (vis-viva), so it now serves as the validation case. Part B is a problem with no formula for the answer.

## Run it
```
python transfer_opt.py                 # full run, about 7 minutes (GD is allowed 10,000 iterations)
python transfer_opt.py --quick         # about 1.5 minutes (GD cap 2,000), good for a live demo
python transfer_opt.py --quick --out results_live    # live demo without overwriting the full results
python serve_dashboard.py              # opens the dashboard; Part B is the 4th tab
```
The full run's results are already in `results/` (figB1 to figB5, partB_*.csv, partB_summary.json, partB_run_log.txt).
If you rerun with `--quick` into `results/`, the dashboard will show the 2,000-iteration cap instead of 10,000.

## The problem
A satellite starts in a 185 km circular parking orbit. Its tilt equals the launch-site latitude (a due-east launch
cannot give less). It has to reach a circular GEO orbit with the target inclination. Two burns: burn 1 in the parking
orbit, burn 2 at the highest point of the transfer orbit.

Variables: x = (dv1_R, dv1_T, dv1_N, dv2_R, dv2_T, dv2_N), each burn split into radial, along-track and out-of-plane parts.

Objective (penalty form of "least fuel such that the final orbit is the target"):

    J(x) = W [ ((a - r_t)/r_t)^2 + |e|^2 + |h_hat - h_t|^2 ] + |dv1| + |dv2|

* a, e and the plane normal h_hat come from r and v by vector algebra: h = r x v, e = v x h / mu - r/|r|, E = v^2/2 - mu/r, a = -mu/(2E).
* Position and velocity at the transfer orbit's apoapsis come from the ellipse formulas, so no numerical integration is used.
* |dv1| + |dv2| is the total delta-v, which is what the fuel depends on (rocket equation).
* The gradient is computed by central differences (12 evaluations of J per gradient). GD and CG are the same
  from-scratch functions as in Part A; SciPy BFGS is only an outside reference.

Why |h_hat - h_t|^2 and not (i - i_t)^2: a plane tilted "the other way" also has inclination i_t. With (i - i_t)^2,
the Xichang case converged to that other plane, which costs 12 m/s more, and the Hessian there had a negative
eigenvalue. Fixing the target plane (same node line as the parking orbit) gives a smooth term with one minimum.

## Lagrange check (independent of the optimizer)
For tangential burns at the two apsides, only the split of the plane change is unknown:

    minimise dv1(d1) + dv2(d2)  subject to  d1 + d2 = Di
    L = dv1(d1) + dv2(d2) - lambda (d1 + d2 - Di)
    dv1'(d1) = dv2'(d2) = lambda,   with  dv1 = sqrt(v0^2 + vp^2 - 2 v0 vp cos d1)  (same form for burn 2)

Solved by bisection. lambda is the extra delta-v per radian of extra plane change.
At the penalty optimum, 2 W x (remaining plane error) estimates the same lambda.

## Results (full run, 28.5 deg to GEO, W = 1000)
| Method | Iterations | J evaluations | Converged | Total delta-v (km/s) | Plane change at burn 1 |
|---|---|---|---|---|---|
| GD (Armijo) | 10,000 (cap) | 159,493 | no | 4.2723 | 2.419 deg (wrong) |
| CG Fletcher-Reeves | 126 | 1,735 | yes | 4.2720 | 2.164 deg |
| CG Polak-Ribiere+ | 101 | 1,591 | yes | 4.2720 | 2.164 deg |
| SciPy BFGS (reference) | 33 | 62 | yes | 4.2720 | 2.164 deg |
| Lagrange (exact constraint) | - | - | - | 4.2724 | 2.165 deg |

* Optimal burns: burn 1 = (0, 2451.8, -387.1) m/s, burn 2 = (0, 1159.7, 1363.3) m/s in (radial, along, normal).
  The radial parts come out as 0 on their own: radial thrust wastes fuel.
* Doing about 2.2 deg of the 28.5 deg turn at burn 1 is cheaper than doing it all at GEO. That is not obvious,
  and both the optimizer and the Lagrange condition agree on it.
* lambda: Lagrange 0.3954, penalty estimate 0.3953 (0.0212 km/s per degree of plane change).
* The penalty answer is 0.5 m/s cheaper than Lagrange because it misses the target by 1.6 km and 0.011 deg.
  With W = 10,000 the gap shrinks to 0.05 m/s.

Penalty weight sweep:
| W | kappa | GD iterations | CG (PR+) iterations | Radius error | Plane error |
|---|---|---|---|---|---|
| 10 | 689 | 1,917 | 25 | 183 km | 1.09 deg |
| 100 | 7,156 | over 10,000 | 45 | 16.5 km | 0.11 deg |
| 1,000 | 71,817 | over 10,000 | 101 | 1.6 km | 0.011 deg |
| 10,000 | 718,193 | over 10,000 | 95 | 0.16 km | 0.0011 deg |

kappa grows 10 times when W grows 10 times, and the orbit error falls 10 times. That is the trade-off of the penalty
method: accuracy costs conditioning, and conditioning is what separates GD (rate set by kappa) from CG (rate set by sqrt(kappa)).

Real data: 558 of the 590 GEO satellites in the UCS file (known launch site, e < 0.01, i < 20 deg), one
representative mission per launch site (median target altitude and inclination of that site's satellites):
| Site | Latitude | GEO sats | Total delta-v (km/s) | Lagrange | Plane change at burn 1 | CG iterations | GD |
|---|---|---|---|---|---|---|---|
| Sea Launch | 0.0 | 25 | 3.938 | 3.938 | 0.00 deg | 31 | cap |
| Kourou | 5.2 | 175 | 3.950 | 3.950 | 0.47 deg | 34 | cap |
| Sriharikota | 13.7 | 12 | 4.020 | 4.021 | 1.20 deg | 52 | cap |
| Wenchang | 19.6 | 5 | 4.096 | 4.096 | 1.61 deg | 53 | cap |
| Xichang | 28.2 | 67 | 4.259 | 4.260 | 2.13 deg | 42 | cap |
| Cape Canaveral | 28.5 | 153 | 4.271 | 4.272 | 2.16 deg | 173 | cap |
| Tanegashima | 30.4 | 7 | 4.312 | 4.313 | 2.25 deg | 143 | cap |
| Baikonur | 45.9 | 114 | 4.694 | 4.695 | 2.73 deg | 80 | cap |

Every site matches Lagrange to within 1 m/s. A satellite launched from Baikonur needs about 0.76 km/s more than one
launched from the equator, which is why equatorial sites are preferred for GEO missions.

## Honest limitations for Part B
1. Launch-site latitudes are approximate, and the parking-orbit tilt is set to the latitude (the best case). Real
   launches often use a higher tilt because of range-safety limits (for example, Proton from Baikonur).
2. Impulsive burns, two-body physics, no J2, drag or Sun pressure. Over one transfer these effects are small.
3. Burn 2 is placed at the apoapsis of the transfer orbit by construction; it is not a free variable.
4. The gradient is numerical (central differences), not analytic. It agrees with SciPy's result, but it costs 12 J evaluations.
5. The penalty answer approaches the exact constrained answer only as W grows; we report the gap (0.5 m/s at W = 1000).
6. One representative mission per launch site, not every satellite, to keep the GD runs (10,000 iterations each) affordable.

## Likely viva questions for Part B
* Why 6 variables? Two burns, each a 3-D vector. That is the full freedom of two impulsive manoeuvres.
* Why does GD fail here when it worked in Part A? kappa is about 72,000 here and 8 to 63 in Part A. GD's error shrinks
  by about (kappa-1)/(kappa+1) per step, which is 0.99997 here.
* Why a penalty instead of Lagrange directly? The 6-variable problem with 3 equality constraints is non-convex; the
  penalty turns it into an unconstrained problem that GD and CG can solve. Lagrange is used on the reduced 1-D
  problem as an exact check, and 2W x residual approximates the multiplier.
* What does lambda mean? The extra fuel (delta-v) for one more radian of plane change at the optimum: 0.021 km/s per degree.
* Why is some plane change done at burn 1? Changing the direction of a velocity costs less when it is combined with a
  large speed change, and burn 1 is already a large burn, so a small turn there is cheap.


---

# Part B live tab: 6 variables + the path (dashboard tab "Part B live")

`partb_live.js` is the same Part B mathematics and the same GD / CG code as `transfer_opt.py`, written in JavaScript
so the dashboard can solve the 6-variable problem in the browser.

Controls: launch site (or any latitude), target inclination, penalty weight W, CG formula, GD iteration limit, and the
6 starting-guess sliders (burn 1 and burn 2: radial, along-track, out-of-plane, in m/s). "Solve with GD and CG" runs both.

What it shows:
* the path in 3-D: parking orbit (grey), transfer ellipse (orange), final orbit (green), target GEO (dashed), the two
  burns with arrows in the direction of thrust; drag to rotate, scroll to zoom;
* "Fly the path": the satellite moves along the path with real Kepler timing (fast near perigee, slow near apogee) and a clock;
* "Step through iterations": the path at any GD or CG iterate, so you can watch the plan improve;
* the 6 variables at the start, for GD and for CG; total delta-v vs the Lagrange answer; kappa; transfer orbit; coast time.

The path is the least-fuel path, not the shortest distance: fire once, coast about 5.3 hours along a 185 x 35,792 km
transfer ellipse, fire again at the highest point while turning the orbit plane. transfer_opt.py now prints the same path.

Iteration counts in the browser can differ a little from the Python run (rounding changes the line-search path, and the
sliders round the start to 10 m/s); the final burns and delta-v agree with Python to the digits shown.
