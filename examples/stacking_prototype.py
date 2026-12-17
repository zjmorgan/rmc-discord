"""
Prototype: model-free refinement of layer stacking correlations from
diffuse rods (synthetic known-answer test).

Layers are identical rigid units with structure factor F_L(h). Layer n
sits at n c + D_n, where the lateral offset D_n = (i a + j b) / 3 is taken
modulo the C-centred layer lattice (9 classes; i, j in Z_3). For C2/m
RuCl3-type crystals, +-b/3 are deformation faults and a constant a/3
drift per layer is R-3 stacking (c_r = a_m + 3 c_m). On a rod (H, K):

    I(H, K, l) / N = |F_L(h)|^2 sum_Delta sum_D P_Delta(D)
                     exp(2 pi i [(H i + K j) / 3 + l Delta])

P_Delta(D) is the probability that two layers Delta apart are offset by D.
The intensity is linear in P. Rods with H = K = 0 (mod 3) are sharp
(every phase is 1). On the other rods a uniform P adds nothing, so the
diffuse part is carried by a_Delta(D) = P_Delta(D) - P_inf(D), with
sum_D a_Delta(D) = 0 (eliminating D = 0):

    I / |F_L|^2 = sum_{D != 0} a_0(D) [cos 2 pi phi_D - 1]
                + 2 sum_{Delta >= 1} sinc(Delta w) sum_{D != 0} a_Delta(D)
                  [cos 2 pi (phi_D + l Delta) - cos 2 pi l Delta]

Here a_0(D) = -P_inf(D) for D != 0, and sinc(Delta w) averages over l bins
of width w exactly. With no long-range stacking order (P_inf = 1/9) the
Delta = 0 term is exactly 1, which fixes the absolute scale, like the
self term of pair correlations. Otherwise P_inf must come from the Bragg
peaks, or the scale must be known (--free-pinf).

Symmetry (2/m average): inversion (Delta, i, j) -> (-Delta, -i, -j) is
used by the cos pairing, and m perpendicular to b gives
(Delta, i, j) -> (Delta, i, -j).

The script:
1. builds a RuCl3-like C2/m layer (approximate coordinates, neutron b);
2. generates a Markov stacking chain (states = last increment: 0, +-b/3
   faults, a/3 R-3 drift with persistence rho) and its exact P_Delta(D);
3. checks the rod formula against an atom-by-atom stack simulation;
4. simulates Poisson rod profiles (exact l-bin averages) with a flat
   background, fits them with Poisson IRLS for Delta_max = 1..M, and picks
   Delta_max by held-out Pearson chi^2;
5. compares the refined a_Delta(D) with the truth and plots the result.

Usage:
    python stacking_prototype.py [--alpha 0.08 --gamma 0.05 --rho 0.7
        --counts 30 --qmax 6 --width 0.02 --scan 40 --out fig.png]
"""

import argparse

import numpy as np

# RuCl3-like C2/m cell and layer (approximate; neutron scattering lengths, fm)
CELL = (5.976, 10.342, 6.013, 90.0, 108.87, 90.0)
SITES = [(7.03, (0.0, 0.3326, 0.0)),        # Ru 4g
         (9.577, (0.2270, 0.0, 0.7350)),    # Cl 4i
         (9.577, (0.2507, 0.1743, 0.7672))]  # Cl 8j
B_ISO = 1.0  # A^2
OPS = np.array([[1, 1, 1], [-1, 1, -1], [-1, -1, -1], [1, -1, 1]], float)
CENTRING = np.array([[0, 0, 0], [0.5, 0.5, 0]])

OFFSETS = [(i, j) for i in range(3) for j in range(3)]  # D = (i a + j b) / 3
INCREMENTS = [(0, 0), (0, 1), (0, 2), (1, 0)]           # Markov states


def layer_atoms():
    """Atoms of one layer (z wrapped to [-1/2, 1/2)): lengths and fractional positions."""
    lengths, positions = [], []
    for b, x in SITES:
        orbit = set()
        for s in OPS:
            for t in CENTRING:
                p = np.round(s * np.array(x) + t, 6)
                p[:2] = np.round(p[:2] % 1.0, 6) % 1.0
                p[2] = np.round((p[2] + 0.5) % 1.0 - 0.5, 6)
                orbit.add(tuple(p))
        for p in sorted(orbit):
            lengths.append(b)
            positions.append(np.array(p))
    return np.array(lengths), np.array(positions)


def reciprocal_metric(a, b, c, alpha, beta, gamma):
    al, be, ga = np.radians([alpha, beta, gamma])
    G = np.array([[a * a, a * b * np.cos(ga), a * c * np.cos(be)],
                  [a * b * np.cos(ga), b * b, b * c * np.cos(al)],
                  [a * c * np.cos(be), b * c * np.cos(al), c * c]])
    return np.linalg.inv(G)


def q_norm(h, Gstar):
    return 2 * np.pi * np.sqrt(np.einsum("ni,ij,nj->n", h, Gstar, h))


def layer_factor(h, lengths, positions, Gstar):
    """F_L(h) with an isotropic Debye-Waller factor."""
    Q = q_norm(h, Gstar)
    F = (lengths * np.exp(2j * np.pi * h @ positions.T)).sum(1)
    return F * np.exp(-B_ISO * Q**2 / (16 * np.pi**2))


# ----------------------------------------------------------------- Markov chain
def transition(alpha, gamma, rho):
    """Rows: previous increment; columns: next (0, +b/3, -b/3, a/3)."""
    base = [1 - 2 * alpha - gamma, alpha, alpha, gamma]
    return np.array([base, base, base, [1 - rho, 0, 0, rho]])


def stationary(T):
    w, v = np.linalg.eig(T.T)
    p = np.real(v[:, np.argmin(abs(w - 1))])
    return p / p.sum()


def exact_correlations(T, tol=1e-12, cap=20000):
    """P_Delta(D) for Delta = 0, 1, ... until it is uniform within tol; shape (L, 3, 3)."""
    pi = stationary(T)
    p = np.zeros((len(T), 3, 3))
    p[:, 0, 0] = pi
    out = [p.sum(0)]
    while len(out) < cap:
        q = np.zeros_like(p)
        for s2, (di, dj) in enumerate(INCREMENTS):
            moved = np.einsum("s,sij->ij", T[:, s2], p)
            q[s2] = np.roll(np.roll(moved, di, 0), dj, 1)
        p = q
        out.append(p.sum(0))
        if np.abs(out[-1] - 1 / 9).max() < tol:
            break
    return np.array(out)


def simulate_chain(T, n_layers, rng):
    """Unwrapped offsets (i, j) in thirds for a column of n_layers."""
    pi = stationary(T)
    s = rng.choice(len(T), p=pi)
    D = np.zeros((n_layers, 2), int)
    for n in range(1, n_layers):
        s = rng.choice(len(T), p=T[s])
        D[n] = D[n - 1] + INCREMENTS[s]
    return D


def phases(h):
    """phi_D = (H i + K j) / 3 for each of the 9 offsets: shape (n, 9)."""
    off = np.array(OFFSETS, float)
    return (h[:, :1] * off[:, 0] + h[:, 1:2] * off[:, 1]) / 3.0


def brute_force_check(T, lengths, positions, Gstar, rng, columns=40, n_layers=30):
    """Atom-by-atom stacks vs the P_Delta(D) expansion with empirical pair counts."""
    h = np.array([[1, 1, 0.37], [0, 2, -1.23], [2, 0, 2.71], [1, -1, 0.5], [3, 1, -3.3], [3, 3, 1.1]])
    F = layer_factor(h, lengths, positions, Gstar)
    dw = np.abs(F) / np.abs((lengths * np.exp(2j * np.pi * h @ positions.T)).sum(1))
    brute = np.zeros(len(h))
    counts = np.zeros((2 * n_layers - 1, 3, 3))
    for _ in range(columns):
        D = simulate_chain(T, n_layers, rng)
        r = (np.concatenate([D / 3.0, np.arange(n_layers)[:, None]], 1)[:, None, :] + positions[None]).reshape(-1, 3)
        b = np.tile(lengths, n_layers)
        A = (b * np.exp(2j * np.pi * h @ r.T)).sum(1) * dw
        brute += np.abs(A) ** 2 / n_layers
        for n in range(n_layers):
            for m in range(n_layers):
                d = (D[m] - D[n]) % 3
                counts[m - n + n_layers - 1, d[0], d[1]] += 1
    brute /= columns
    counts /= columns * n_layers
    delta = np.arange(-(n_layers - 1), n_layers)
    phi = phases(h)
    formula = np.zeros(len(h), complex)
    for k, d in enumerate(delta):
        formula += (counts[k].reshape(-1) * np.exp(2j * np.pi * (phi + h[:, 2:3] * d))).sum(1)
    formula = np.real(formula) * np.abs(F) ** 2
    return np.abs(brute - formula).max() / brute.max()


# ----------------------------------------------------------------- model
def orbits(dmax):
    """Parameter orbits: (Delta, [offsets]) for Delta = 0..dmax, D != 0, under m (and inversion at Delta = 0)."""
    out = []
    for d in range(dmax + 1):
        seen = set()
        for i, j in OFFSETS:
            if (i, j) == (0, 0) or (i, j) in seen:
                continue
            members = {(i, j), (i, -j % 3)}
            if d == 0:
                members |= {(-i % 3, -j % 3), (-i % 3, j % 3)}
            seen |= members
            out.append((d, sorted(members)))
    return out


def design(h, F2, width, dmax, free_pinf):
    """Columns: stacking terms (times |F_L|^2) and the fixed Delta = 0 term (uniform P_inf)."""
    phi = phases(h)
    l = h[:, 2]
    idx = {o: k for k, o in enumerate(OFFSETS)}
    cols, labels = [], []
    for d, members in orbits(dmax):
        if d == 0 and not free_pinf:
            continue
        sel = [idx[m] for m in members]
        if d == 0:
            c = (np.cos(2 * np.pi * phi[:, sel]) - 1).sum(1)
        else:
            c = 2 * np.sinc(d * width) * (np.cos(2 * np.pi * (phi[:, sel] + l[:, None] * d))
                                          - np.cos(2 * np.pi * l * d)[:, None]).sum(1)
        cols.append(F2 * c)
        labels.append((d, members))
    fixed = F2 * (np.cos(2 * np.pi * phi[:, 1:]) - 1).sum(1) * (-1 / 9)  # a_0(D) = -1/9: equals F2 on diffuse rods
    return np.array(cols).T, labels, fixed


def deviance(lam, N):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(N > 0, N * np.log(N / lam), 0.0)
    return 2 * (t - (N - lam)).sum()


def irls(X, N, E, iters=50, floor=0.1):
    """Poisson fit of N ~ Pois(E X x), starting from Gaussian weights, with step halving."""
    w = E**2 / np.maximum(N, 1)
    y = N / E
    x, dev = None, np.inf
    for _ in range(iters):
        mu = X @ x if x is not None else y
        z = mu + (N / E - np.maximum(mu, floor / E)) if x is not None else y
        A = X.T @ (X * w[:, None])
        step = np.linalg.solve(A, X.T @ (w * z))
        for _ in range(30):
            new_dev = deviance(np.maximum(E * (X @ step), floor), N)
            if x is None or new_dev <= dev * (1 + 1e-12):
                break
            step = 0.5 * (step + x)
        converged = x is not None and abs(dev - new_dev) <= 1e-10 * abs(new_dev)
        x, dev = step, new_dev
        w = E / np.maximum(X @ x, floor / E)
        if converged:
            break
    cov = np.linalg.pinv(X.T @ (X * w[:, None]))
    return x, cov


def pearson(X, x, N, E, floor=0.1):
    lam = np.maximum(E * (X @ x), floor)
    return ((N - lam) ** 2 / lam).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--alpha", type=float, default=0.08, help="+-b/3 fault probability (each)")
    p.add_argument("--gamma", type=float, default=0.05, help="probability to start an a/3 (R-3) drift")
    p.add_argument("--rho", type=float, default=0.7, help="persistence of the a/3 drift")
    p.add_argument("--counts", type=float, default=30.0, help="mean counts per bin")
    p.add_argument("--background", type=float, default=0.3, help="flat background / mean signal")
    p.add_argument("--qmax", type=float, default=6.0)
    p.add_argument("--width", type=float, default=0.02, help="l bin width (rlu)")
    p.add_argument("--scan", type=int, default=40, help="largest Delta_max scanned")
    p.add_argument("--held-out", type=float, default=0.2)
    p.add_argument("--free-pinf", action="store_true", help="refine P_inf with the scale known")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="stacking_prototype.png")
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    lengths, positions = layer_atoms()
    Gstar = reciprocal_metric(*CELL)
    T = transition(args.alpha, args.gamma, args.rho)
    P = exact_correlations(T)
    print(f"layer: {len(lengths)} atoms; stationary increments (0, +b/3, -b/3, a/3) = {np.round(stationary(T), 4)}")
    print(f"P_Delta(D) uniform within 1e-12 after Delta = {len(P) - 1}")
    print(f"brute-force stack vs P_Delta(D) expansion: max relative difference {brute_force_check(T, lengths, positions, Gstar, rng):.2e}")

    # rods: C-centred (H + K even), not sharp (H, K not both 0 mod 3), |Q| <= qmax
    hk = [(H, K) for H in range(-8, 9) for K in range(-15, 16)
          if (H + K) % 2 == 0 and (H % 3, K % 3) != (0, 0)]
    lgrid = np.arange(-10, 10, args.width) + args.width / 2
    h = np.array([(H, K, l) for H, K in hk for l in lgrid], float)
    h = h[q_norm(h, Gstar) <= args.qmax]
    F2 = np.abs(layer_factor(h, lengths, positions, Gstar)) ** 2
    rods = sorted({(int(a), int(b)) for a, b in h[:, :2]})
    print(f"{len(rods)} diffuse rods, {len(h)} l bins of width {args.width}")

    # truth: exact bin-averaged intensity per layer
    phi = phases(h)
    a_true = P - 1 / 9
    S = np.ones(len(h))
    for d in range(1, len(P)):
        S += 2 * np.sinc(d * args.width) * (a_true[d].reshape(-1) * np.cos(2 * np.pi * (phi + h[:, 2:3] * d))).sum(1)
    I = F2 * S
    scale_true = 1.0 / I.mean()
    bkg_true = args.background
    E = np.full(len(h), args.counts / (1 + bkg_true))
    N = rng.poisson(E * (scale_true * I + bkg_true)).astype(float)
    print(f"mean counts {N.mean():.1f}, median {np.median(N):.0f}, zeros {np.mean(N == 0):.3f}")

    nyquist = int(0.5 / args.width)
    if args.scan >= nyquist:
        print(f"Delta_max capped at {nyquist - 1}: l bins of width {args.width} alias Delta and {2 * nyquist} - Delta")
        args.scan = nyquist - 1
    test = rng.random(len(h)) < args.held_out
    train = ~test

    def build(dmax):
        X, labels, fixed = design(h, F2, args.width, dmax, args.free_pinf)
        if args.free_pinf:  # scale known (e.g. from Bragg peaks): columns carry it
            return np.column_stack([scale_true * X, np.ones(len(h))]), labels, scale_true * fixed * 0
        return np.column_stack([fixed, X, np.ones(len(h))]), labels, None

    print(f"\n{'Dmax':>5s} {'k':>4s} {'chi2_train':>11s} {'chi2_test':>10s}")
    scan = []
    for dmax in range(1, args.scan + 1):
        X, labels, _ = build(dmax)
        x, _ = irls(X[train], N[train], E[train])
        scan.append((dmax, X.shape[1], pearson(X[train], x, N[train], E[train]), pearson(X[test], x, N[test], E[test])))
        print(f"{scan[-1][0]:5d} {scan[-1][1]:4d} {scan[-1][2]:11.4f} {scan[-1][3]:10.4f}")
    best = min(scan, key=lambda r: r[3])[0]
    print(f"held-out minimum at Delta_max = {best}")

    X, labels, _ = build(best)
    x, cov = irls(X, N, E)
    if args.free_pinf:
        a, a_cov, s = x[:-1], cov[:-1, :-1], scale_true
    else:
        s = x[0]
        J = np.zeros((len(x) - 2, len(x)))
        J[:, 0] = -x[1:-1] / s**2
        J[:, 1:-1] = np.eye(len(x) - 2) / s
        a, a_cov = x[1:-1] / s, J @ cov @ J.T
        print(f"scale {s:.6g} +- {np.sqrt(cov[0, 0]):.2g} (true {scale_true:.6g}); "
              f"background {x[-1]:.4f} +- {np.sqrt(cov[-1, -1]):.2g} (true {bkg_true})")
    esd = np.sqrt(np.diag(a_cov))
    truth = np.array([np.mean([a_true[d][m] if d > 0 else -1 / 9 for m in members]) if d < len(P) else 0.0
                      for d, members in labels])
    z = (a - truth) / esd
    print(f"\n{'Delta':>5s} {'offsets (i,j)/3':>28s} {'true a':>9s} {'refined':>9s} {'esd':>8s} {'z':>6s}")
    for (d, members), t, r, e, zz in zip(labels, truth, a, esd, z):
        if d <= 6 or abs(zz) > 3:
            print(f"{d:5d} {str(members):>28s} {t:9.5f} {r:9.5f} {e:8.5f} {zz:6.2f}")
    print(f"... {len(a)} parameters: z rms {np.sqrt(np.mean(z**2)):.2f}, |z| max {np.abs(z).max():.2f}")
    tail = np.abs(a_true[best + 1:]).max() if best + 1 < len(P) else 0.0
    print(f"largest true |a_Delta(D)| beyond Delta_max: {tail:.2e}")

    plot(args, P, labels, a, esd, scan, best, h, N, E, X, x, rods)


def plot(args, P, labels, a, esd, scan, best, h, N, E, X, x, rods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    colors = plt.cm.Set2.colors
    groups = {}
    for (d, members), r, e in zip(labels, a, esd):
        if d == 0:
            continue
        groups.setdefault(tuple(members), []).append((d, r, e))
    deltas = np.arange(1, min(len(P), best + 15))
    for k, (members, rows) in enumerate(groups.items()):
        rows = np.array(rows)
        true = [np.mean([P[d][m] for m in members]) for d in deltas]
        ax[0].plot(deltas, true, "-", color=colors[k % 8], lw=1)
        ax[0].errorbar(rows[:, 0], rows[:, 1] + 1 / 9, rows[:, 2], fmt="o", ms=3, color=colors[k % 8],
                       label=" ".join(f"({i},{j})" for i, j in members))
    ax[0].plot(deltas, [P[d][0, 0] for d in deltas], "k-", lw=1, label="(0,0) true")
    ax[0].axhline(1 / 9, color="0.6", lw=0.5, ls=":")
    ax[0].set(xlabel=r"$\Delta$ (layers)", ylabel=r"$P_\Delta(D)$ per offset", title="stacking correlations")
    ax[0].legend(fontsize=7)

    scan = np.array(scan)
    ax[1].plot(scan[:, 0], scan[:, 2], "o-", ms=3, label="train")
    ax[1].plot(scan[:, 0], scan[:, 3], "s-", ms=3, label="held-out")
    ax[1].axvline(best, color="0.5", ls=":")
    ax[1].set(xlabel=r"$\Delta_{\max}$", ylabel=r"Pearson $\chi^2/N$", title="model selection")
    ax[1].legend()

    for k, (H, K) in enumerate([r for r in [(1, 1), (0, 2), (2, 0)] if r in rods]):
        sel = (h[:, 0] == H) & (h[:, 1] == K)
        calc = X[sel] @ x
        norm, off = calc.max(), 1.1 * k
        ax[2].plot(h[sel, 2], N[sel] / E[sel] / norm + off, ".", ms=2, color=colors[k])
        ax[2].plot(h[sel, 2], calc / norm + off, "-", lw=0.8, color="k")
        ax[2].text(h[sel, 2].min(), off + 0.85, f"({H},{K},l)", fontsize=8)
    ax[2].set(xlabel="l (rlu)", ylabel="intensity / rod maximum (offset)", title="rod profiles")
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
