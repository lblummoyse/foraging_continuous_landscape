"""Bayesian recovery of the decision parameters (theta, D) from simulated tracks.

Produces the figure ``parameter_recovery.pdf`` of the paper (Fig. "recovery").
Pure Python (numpy, scipy, matplotlib); run

    python parameter_recovery.py            # simulate, infer, plot (under a minute)
    python parameter_recovery.py --plot     # re-plot from the cached results
    python parameter_recovery.py --calibrate  # coverage over 20 replicate datasets per animal

Model: the decision variable x obeys  dx = phi'(Y + x) dt + sqrt(2 D) dW  until
|x| = theta, then the animal steps to Y +- h and x is reset (Eq. 2).  The
landscape is phi(y) = 2 + cos y + b cos 4y (Eq. 1), on the lattice
Y = -0.8, -0.7, ..., 3.8 with reflecting ends.

Experiment
  * arena tracks: every decision is recorded as (site, direction, duration);
  * inference: grid posterior over (theta, D) with the step h and the landscape
    known (Appendix "Bayesian inference of the decision parameters");
  * held-out test: the mean time to reach the richest site in the channel
    (release at Y = 1.5, absorbed at Y = 0, reflecting wall at Y = 3), predicted
    from the posterior and compared with simulations of the channel.
"""
import argparse
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "recovery_results.npz")
trapz = getattr(np, "trapezoid", None) or np.trapz

# ------------------------------------------------------------------ settings
H, B = 0.1, 0.7                           # step length, valley depth
YMIN, NSITES = -0.8, 47                   # lattice Y = -0.8 ... 3.8
SITES = YMIN + H * np.arange(NSITES)
LEFT_ABS = int(round((0.0 - YMIN) / H))   # richest site (absorbing in the channel)
START = int(round((1.5 - YMIN) / H))      # release at the second peak
WALL = int(round((3.0 - YMIN) / H))       # reflecting wall of the channel

D_TRUE = (0.25, 0.5, 1.0)                 # true evidence noise
BETA_TRUE = (1.5, 2.5, 3.0)               # true selectivity, theta = beta D h
N_LARVAE, CYCLES = 20, 500                # arena: 20 x 500 = 10^4 decisions
N_CHANNEL, N_POST = 400, 400
DT_FACTOR = 320.0                         # time step = tau_free / DT_FACTOR
SHAPE = 1.5                               # gamma shape of the duration (CV^2 = 2/3)
THETA_GRID = np.geomspace(0.02, 0.5, 240)
D_GRID = np.geomspace(0.1, 3.0, 240)


def phi(y, b=B):
    return 2.0 + np.cos(y) + b * np.cos(4.0 * y)


def dphi(y, b=B):
    return -np.sin(y) - 4.0 * b * np.sin(4.0 * y)


# ----------------------------------------------------------------- simulator
def simulate(theta, D, start, rng, n_cycles=None, absorb=None, t_max=5000.0, b=B,
             wall=NSITES - 1):
    """Run independent foragers in lockstep (vectorised over foragers).

    theta, D, start : arrays, one entry per forager.
    n_cycles        : record (site, direction, duration) of this many decisions
                      per forager (arena tracks), or
    absorb          : site index at which a forager stops (channel); the reflecting
                      wall is at the site `wall` (the arena end by default; WALL for the
                      channel) and the function returns the absorption time.
    """
    theta, D = np.asarray(theta, float), np.asarray(D, float)
    n = theta.size
    dt = theta ** 2 / (2.0 * D) / DT_FACTOR           # exit time of a free diffusion / factor
    sq = np.sqrt(2.0 * D * dt)
    site = np.asarray(start, int).copy()
    x = np.zeros(n)
    tcyc = np.zeros(n)                                # time since the cycle started
    idx = np.arange(n)                                # original index of active foragers
    if n_cycles is not None:
        rec_site = np.zeros((n, n_cycles), np.int16)
        rec_dir = np.zeros((n, n_cycles), np.int8)
        rec_dur = np.zeros((n, n_cycles))
        count = np.zeros(n, int)
    else:
        t_abs = np.full(n, np.nan)
        clock = np.zeros(n)
    th, DD, dtt, sqq = theta, D, dt, sq               # views for the active set
    while idx.size:
        y = YMIN + site * H
        xn = x + dphi(y + x, b) * dtt + sqq * rng.standard_normal(idx.size)
        tcyc += dtt
        up, dn = xn >= th, xn <= -th
        inside = ~(up | dn)
        # Brownian-bridge probability of a crossing inside the step
        pu = np.exp(-(th - x) * (th - xn) / (DD * dtt))
        pd = np.exp(-(th + x) * (th + xn) / (DD * dtt))
        bu = inside & (rng.random(idx.size) < pu)
        bd = inside & ~bu & (rng.random(idx.size) < pd)
        up, dn = up | bu, dn | bd
        done = up | dn
        x = np.where(done, 0.0, xn)
        if done.any():
            k = np.nonzero(done)[0]
            step = np.where(up[k], 1, -1)
            if n_cycles is not None:
                g = idx[k]
                rec_site[g, count[g]] = site[k]
                rec_dir[g, count[g]] = step
                rec_dur[g, count[g]] = tcyc[k]
                count[g] += 1
            else:
                clock[idx[k]] += tcyc[k]
            new = site[k] + step
            new = np.where((new < 0) | (new > wall), site[k], new)   # stay at the walls
            site[k] = new
            tcyc[k] = 0.0
            if n_cycles is not None:
                fin = count[idx] >= n_cycles
            else:
                fin = np.zeros(idx.size, bool)
                hit = done & (site <= absorb)
                t_abs[idx[hit]] = clock[idx[hit]]
                fin = hit | (clock[idx] >= t_max)
                t_abs[idx[fin & ~hit]] = t_max
            if fin.any():                                  # drop finished foragers
                keep = ~fin
                idx, site, x, tcyc = idx[keep], site[keep], x[keep], tcyc[keep]
                th, DD, dtt, sqq = th[keep], DD[keep], dtt[keep], sqq[keep]
    if n_cycles is not None:
        return rec_site, rec_dir, rec_dur
    return t_abs


def summarise_tracks(rec_site, rec_dir, rec_dur):
    """Per-site sufficient statistics of a set of recorded decisions."""
    s, d, t = rec_site.ravel(), rec_dir.ravel(), rec_dur.ravel()
    return dict(nplus=np.bincount(s[d > 0], minlength=NSITES).astype(float),
                nminus=np.bincount(s[d < 0], minlength=NSITES).astype(float),
                count=np.bincount(s, minlength=NSITES).astype(float),
                dursum=np.bincount(s, weights=t, minlength=NSITES))


# ---------------------------------------------------- exact decision quantities
def decision_tables(theta_grid=THETA_GRID, d_grid=D_GRID, nu=129, b=B):
    """pi_+(site) and mean decision time T(site) on the (theta, D) grid (Eqs. 5-7)."""
    pi = np.empty((len(theta_grid), len(d_grid), NSITES))
    T = np.empty_like(pi)
    ph0 = phi(SITES, b)[:, None]
    mid = nu // 2
    for a, th in enumerate(theta_grid):
        u = np.linspace(-th, th, nu)
        du = u[1] - u[0]
        ph = phi(SITES[:, None] + u[None, :], b)
        s = np.exp(-(ph - ph0)[None] / d_grid[:, None, None])        # scale density
        m = 1.0 / (d_grid[:, None, None] * s)                         # speed density
        cs = np.concatenate([np.zeros(s.shape[:2] + (1,)),
                             np.cumsum(0.5 * (s[..., 1:] + s[..., :-1]) * du, axis=-1)], axis=-1)
        stot = cs[..., -1]
        s_plus, s_minus = cs, stot[..., None] - cs                    # S_+(u), S_-(u)
        pi[a] = s_plus[..., mid] / stot
        jm = trapz((s_plus * m)[..., :mid + 1], dx=du, axis=-1)
        jp = trapz((s_minus * m)[..., mid:], dx=du, axis=-1)
        T[a] = (s_minus[..., mid] * jm + s_plus[..., mid] * jp) / stot
    return pi, T


def chain_mean_passage(pi_row, T_row):
    """Exact mean time from START to the richest site of the decision chain."""
    idx = np.arange(LEFT_ABS + 1, WALL + 1)
    A = np.zeros((idx.size, idx.size))
    for r, i in enumerate(idx):
        up = pi_row[i]
        A[r, r] += 1.0
        A[r, r if i == WALL else r + 1] -= up                       # outward step: stay
        if i - 1 > LEFT_ABS:
            A[r, r - 1] -= 1.0 - up
    return np.linalg.solve(A, T_row[idx])[START - (LEFT_ABS + 1)]


# ------------------------------------------------------------------ posterior
def log_posterior(stats, pi, T):
    """Log-posterior on the grid; prior uniform in log theta and log D."""
    inner = slice(1, NSITES - 1)                                    # omit the reflecting ends
    npl, nmi = stats["nplus"][inner], stats["nminus"][inner]
    n, S = stats["count"][inner], stats["dursum"][inner]
    p = np.clip(pi[..., inner], 1e-12, 1 - 1e-12)
    Tm = T[..., inner]
    ll = (npl * np.log(p) + nmi * np.log1p(-p)).sum(-1)             # direction (exact)
    ll += (-SHAPE * n * np.log(Tm) - SHAPE * S / Tm).sum(-1)        # duration (gamma)
    return ll - ll.max()


def marginal(post, grid, axis):
    """Median and 95% credible interval of the marginal along the given grid."""
    w = post.sum(axis=1 - axis)
    w = w / w.sum()
    c = np.cumsum(w) - 0.5 * w                       # CDF at the cell midpoints
    return tuple(float(np.interp(p, c, grid)) for p in (0.5, 0.025, 0.975))


# ---------------------------------------------------------------- experiment
def run_experiment(seed=1):
    rng = np.random.default_rng(seed)
    pi, T = decision_tables()
    combos = [(D, beta, beta * D * H) for D in D_TRUE for beta in BETA_TRUE]
    th = np.repeat([c[2] for c in combos], N_LARVAE)
    Dd = np.repeat([c[0] for c in combos], N_LARVAE)
    start = np.tile([int(round((0.0 - YMIN) / H)) if k % 2 == 0 else START
                     for k in range(N_LARVAE)], len(combos))
    print("arena tracks ...", flush=True)
    rs, rd, rt = simulate(th, Dd, start, rng, n_cycles=CYCLES)
    thc = np.repeat([c[2] for c in combos], N_CHANNEL)
    Dc = np.repeat([c[0] for c in combos], N_CHANNEL)
    print("channel ...", flush=True)
    tch = simulate(thc, Dc, np.full(thc.size, START), rng, absorb=LEFT_ABS, wall=WALL)

    rows, posts = [], {}
    for k, (D, beta, theta) in enumerate(combos):
        sl = slice(k * N_LARVAE, (k + 1) * N_LARVAE)
        stats = summarise_tracks(rs[sl], rd[sl], rt[sl])
        post = np.exp(log_posterior(stats, pi, T))
        post /= post.sum()
        t_med, t_lo, t_hi = marginal(post, THETA_GRID, 0)
        d_med, d_lo, d_hi = marginal(post, D_GRID, 1)
        ch = tch[k * N_CHANNEL:(k + 1) * N_CHANNEL]
        flat = rng.choice(post.size, size=N_POST, p=post.ravel())
        pred = np.array([chain_mean_passage(pi[a, c], T[a, c])
                         for a, c in zip(*np.unravel_index(flat, post.shape))])
        rows.append([theta, D, beta, 1.0 / (D * beta ** 2), t_med, t_lo, t_hi,
                     d_med, d_lo, d_hi, ch.mean(), ch.std(ddof=1) / np.sqrt(ch.size),
                     np.median(pred), *np.percentile(pred, [2.5, 97.5])])
        if beta == 2.5:
            posts[f"post_D{D}"] = post
        print(f"D={D:<5} beta={beta:<4} theta={theta:.4f} | theta^ {t_med:.4f} "
              f"[{t_lo:.4f},{t_hi:.4f}]  D^ {d_med:.3f} [{d_lo:.3f},{d_hi:.3f}] | "
              f"T channel {ch.mean():.2f}+-{ch.std(ddof=1)/np.sqrt(ch.size):.2f}  "
              f"predicted {np.median(pred):.2f}", flush=True)
    np.savez(CACHE, rows=np.array(rows), theta_grid=THETA_GRID, d_grid=D_GRID, **posts)


def calibrate(reps=20, seed=2):
    """Coverage of the 95% credible intervals over independent replicate datasets."""
    rng = np.random.default_rng(seed)
    pi, T = decision_tables()
    combos = [(D, beta, beta * D * H) for D in D_TRUE for beta in BETA_TRUE]
    hit_t = np.zeros(len(combos)); hit_d = np.zeros(len(combos))
    rt_, rd_ = [[] for _ in combos], [[] for _ in combos]
    th = np.repeat([c[2] for c in combos], N_LARVAE)
    Dd = np.repeat([c[0] for c in combos], N_LARVAE)
    start = np.tile([int(round((0.0 - YMIN) / H)) if k % 2 == 0 else START
                     for k in range(N_LARVAE)], len(combos))
    for rep in range(reps):
        rs, rd, rt = simulate(th, Dd, start, rng, n_cycles=CYCLES)
        for k, (D, beta, theta) in enumerate(combos):
            sl = slice(k * N_LARVAE, (k + 1) * N_LARVAE)
            post = np.exp(log_posterior(summarise_tracks(rs[sl], rd[sl], rt[sl]), pi, T))
            post /= post.sum()
            tm, tl, tu = marginal(post, THETA_GRID, 0)
            dm, dl, du = marginal(post, D_GRID, 1)
            hit_t[k] += tl <= theta <= tu
            hit_d[k] += dl <= D <= du
            rt_[k].append(tm / theta); rd_[k].append(dm / D)
        print(f"replicate {rep + 1}/{reps}", flush=True)
    print("\n   D  beta |  theta: coverage  mean(est/true) |  D: coverage  mean(est/true)")
    for k, (D, beta, theta) in enumerate(combos):
        print(f"{D:5} {beta:4} |   {hit_t[k] / reps:6.2f}   {np.mean(rt_[k]):8.3f}    |"
              f"   {hit_d[k] / reps:6.2f}   {np.mean(rd_[k]):8.3f}")
    print(f"\noverall coverage: theta {hit_t.sum() / (reps * len(combos)):.3f}, "
          f"D {hit_d.sum() / (reps * len(combos)):.3f}  ({reps * len(combos)} datasets)")


# ------------------------------------------------------------------- figure
def make_figure(labels="abc", out="parameter_recovery"):
    """Three panels in the style of the other figures (Okabe-Ito colours, CM text,
    the native size of Fig. 6 so that the fonts scale like those of the paper)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FormatStrFormatter
    from scipy.ndimage import gaussian_filter

    res = np.load(CACHE)
    rows, tg, dg = res["rows"], res["theta_grid"], res["d_grid"]
    col = {0.25: "#0072B2", 0.5: "#E69F00", 1.0: "#009E73"}     # colour = true D
    mk = {0.25: "D", 0.5: "s", 1.0: "^"}                         # as for theta in Figs. 2, 3, 6
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"],
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False, "font.size": 9, "axes.labelsize": 10,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
                         "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
                         "xtick.major.size": 3, "ytick.major.size": 3})
    lw, ms, ew = 2.0, 6.0, 1.6
    W, Hh = 6.8, 2.5                       # width of Fig. 6, so that the fonts match
    fig = plt.figure(figsize=(W, Hh))
    ax1, ax2, ax3 = [fig.add_axes([x / W, 0.52 / Hh, 1.5 / W, 1.5 / Hh]) for x in (0.78, 3.0, 5.22)]
    fmt = FormatStrFormatter("%g")

    def level(z, mass):
        v = np.sort(z.ravel())[::-1]
        return v[np.searchsorted(np.cumsum(v) / v.sum(), mass)]

    # (a) posterior in the identified combinations beta and D_eff
    rng = np.random.default_rng(11)
    dlt, dld = np.log(tg[1] / tg[0]), np.log(dg[1] / dg[0])
    bx = np.linspace(np.log(1.9), np.log(3.4), 140)
    by = np.linspace(np.log(0.09), np.log(1.2), 140)
    for D in D_TRUE:
        post = res[f"post_D{D}"]
        it, idd = np.unravel_index(rng.choice(post.size, size=400000, p=post.ravel()), post.shape)
        lt = np.log(tg[it]) + (rng.random(it.size) - 0.5) * dlt
        ld = np.log(dg[idd]) + (rng.random(it.size) - 0.5) * dld
        hist, _, _ = np.histogram2d(lt - ld - np.log(H), ld + 2 * np.log(H) - 2 * lt, bins=[bx, by])
        z = gaussian_filter(hist, 1.6).T
        z /= z.sum()
        X, Y = np.exp(0.5 * (bx[1:] + bx[:-1])), np.exp(0.5 * (by[1:] + by[:-1]))
        l95, l68 = level(z, 0.95), level(z, 0.68)
        ax1.contourf(X, Y, z, levels=[l95, z.max() * 1.01], colors=[col[D]], alpha=0.22)
        ax1.contourf(X, Y, z, levels=[l68, z.max() * 1.01], colors=[col[D]], alpha=0.40)
        ax1.contour(X, Y, z, levels=[l95], colors=[col[D]], linewidths=1.4)
        r = rows[np.isclose(rows[:, 1], D) & np.isclose(rows[:, 2], 2.5)][0]
        ax1.plot(r[2], r[3], "*", ms=12, color="k", mec="w", mew=0.6, zorder=5)
    ax1.set(xscale="log", yscale="log", xlim=(1.9, 3.4), ylim=(0.09, 3.2),
            xlabel=r"$\beta$ (selectivity)", ylabel=r"$D_{\rm eff}$ (diffusivity)")
    ax1.set_xticks([2, 2.5, 3]); ax1.set_yticks([0.1, 0.2, 0.5, 1.0, 2.0])
    ax1.xaxis.set_major_formatter(fmt); ax1.yaxis.set_major_formatter(fmt); ax1.minorticks_off()
    ax1.legend(handles=[Line2D([], [], marker="*", color="w", mfc="k", ms=11, label="truth"),
                        Patch(fc="0.55", alpha=0.45, label="68% region"),
                        Patch(fc="0.55", alpha=0.22, label="95% region")],
               frameon=False, loc="upper right", handlelength=1.2, borderaxespad=0.2,
               labelspacing=0.3)

    # (b) recovery: posterior median and 95% interval against the true value
    for r in rows:
        th, D, c = r[0], r[1], col[r[1]]
        jit = 1.0 + 0.045 * {3.0: 1, 1.5: -1}.get(r[2], 0)       # separate animals with equal D
        ax2.errorbar(th, r[4], yerr=[[r[4] - r[5]], [r[6] - r[4]]],
                     fmt="o", ms=ms - 1, color=c, elinewidth=ew)
        ax2.errorbar(D * jit, r[7], yerr=[[r[7] - r[8]], [r[9] - r[7]]],
                     fmt="o", ms=ms - 1, color=c, mfc="w", mew=1.1, elinewidth=ew)
    ax2.plot([0.02, 2.0], [0.02, 2.0], color="0.35", lw=1.4, ls=(0, (4, 2)), zorder=0)
    ax2.set(xscale="log", yscale="log", xlim=(0.03, 1.5), ylim=(0.03, 1.5),
            xlabel=r"true $\theta$ or $D$", ylabel=r"estimated $\theta$ or $D$")
    ax2.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0]); ax2.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0])
    ax2.xaxis.set_major_formatter(fmt); ax2.yaxis.set_major_formatter(fmt); ax2.minorticks_off()
    ax2.legend(handles=[Line2D([], [], marker="o", color="0.25", ls="", ms=ms - 1, label=r"$\theta$"),
                        Line2D([], [], marker="o", color="0.25", ls="", mfc="w", mew=1.1,
                               ms=ms - 1, label=r"$D$")],
               frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.2,
               labelspacing=0.3)

    # (c) held-out channel prediction
    for r in rows:
        D = r[1]
        ax3.errorbar(r[12], r[10], xerr=[[r[12] - r[13]], [r[14] - r[12]]], yerr=r[11],
                     fmt=mk[D], ms=ms, color=col[D], elinewidth=ew)
    ax3.plot([0.8, 30], [0.8, 30], color="0.35", lw=1.4, ls=(0, (4, 2)), zorder=0)
    ax3.set(xscale="log", yscale="log", xlim=(0.8, 30), ylim=(0.8, 30),
            xlabel=r"predicted $\mathcal{T}$", ylabel=r"simulated $\mathcal{T}$")
    ax3.set_xticks([1, 3, 10, 30]); ax3.set_yticks([1, 3, 10, 30])
    ax3.xaxis.set_major_formatter(fmt); ax3.yaxis.set_major_formatter(fmt); ax3.minorticks_off()
    ax3.legend(handles=[Line2D([], [], marker=mk[D], color=col[D], ls="", ms=ms, label=f"$D={D}$")
                        for D in D_TRUE], frameon=False, loc="upper left",
               handletextpad=0.2, borderaxespad=0.2, labelspacing=0.3)

    for ax, lab in zip((ax1, ax2, ax3), labels):
        ax.text(-0.30, 1.07, rf"$({lab})$", transform=ax.transAxes, fontsize=11,
                va="bottom", ha="right")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{out}.{ext}"), dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="only re-plot from the cached results")
    ap.add_argument("--labels", default="abc", help="panel letters, e.g. def for a bottom row")
    ap.add_argument("--out", default="parameter_recovery", help="output file name stem")
    ap.add_argument("--calibrate", action="store_true", help="coverage over replicate datasets")
    args = ap.parse_args()
    if args.calibrate:
        calibrate()
        raise SystemExit
    if not args.plot:
        run_experiment()
    make_figure(args.labels, args.out)
