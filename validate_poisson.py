"""Validation and diagnostics for the Poisson significance test.

Run this to demonstrate, from first principles and with no real data required,
that the Poisson branch is statistically sound. It produces the numbers and the
figure you need to defend the method:

  1. FALSE POSITIVE CONTROL.
     On pure-Poisson background frames (no sources at all), count how many nodes
     each candidate significance rule declares significant. Compares:
       (a) the original Gaussian rejection polynomial fed with G/area
       (b) the exact Poisson tail probability at a naive alpha
       (c) the exact Poisson tail probability at the Monte-Carlo calibrated p_crit
     Only (c) hits the design target.

  2. DETECTION POWER.
     Inject Gaussian spots of known peak brightness and measure the faintest
     spot that is reliably recovered.

  3. THE NULL DISTRIBUTION OF THE DEVIANCE.
     Exact mean and variance of the single-bin Poisson deviance versus the
     asymptotic (1, 2) that a chi-square-style threshold assumes. This is the
     quantitative statement of Dolphin (2002) Sec. 2.5's caveat.

Usage:
    python validate_poisson.py --bg_mean 0.2 --shape 200 200 --out validation.png

No microscope data and no external simulator are needed: pure-Poisson noise is
generated internally, which is exactly the null hypothesis the threshold must be
calibrated against.
"""

import argparse

import numpy as np
from scipy import ndimage, special, stats

from mtolib.poisson_calibration import (relevant_nodes, node_pvalues,
                                        calibrate_p_crit, _STRUCT4)


# --------------------------------------------------------------------------
# The original Gaussian rejection polynomial, for comparison only.
# --------------------------------------------------------------------------
_P = (1.683355084690155e-01, 3.770229379757511e+02,
      1.176722049258011e+05, 6.239836661965291e+06)
_Q = (1.354265276841128e+03, 2.091126298053044e+05, 1.424803575269314e+06)
_MAX_AREA = 4087


def gaussian_boundary(area):
    a = np.minimum(np.asarray(area, dtype=float), _MAX_AREA)
    num = _P[0] * a**3 + _P[1] * a**2 + _P[2] * a + _P[3]
    den = a**3 + _Q[0] * a**2 + _Q[1] * a + _Q[2]
    return num / den


def deviance_moments(m):
    """Exact E[d] and Var[d] for d(n,m) = 2(m - n + n ln(n/m)), n ~ Poisson(m)."""
    kmax = int(max(60, m + 12 * np.sqrt(m) + 20))
    k = np.arange(0, kmax + 1)
    pk = stats.poisson.pmf(k, m)
    with np.errstate(divide='ignore', invalid='ignore'):
        d = 2.0 * (m - k + np.where(k > 0, k * np.log(np.where(k > 0, k, 1) / m), 0.0))
    e1 = float(np.sum(pk * d))
    e2 = float(np.sum(pk * d * d))
    return e1, e2 - e1 ** 2


def node_table(img, bg_mean):
    """(area, O, E, p, G_over_area) for every tested node."""
    area, level, volume = relevant_nodes(img)
    if area.size == 0:
        z = np.array([], dtype=float)
        return z, z, z, z, z
    O = np.round(volume + area * (level + bg_mean))
    E = area * bg_mean
    p = special.gammainc(O, E)
    G = 2.0 * (E - O + O * np.log(np.maximum(O, 1e-300) / E))
    return area, O, E, p, G / area


def significant_mask(img, bg_mean, p_crit):
    """Pixels belonging to any node declared significant. For detection scoring."""
    mask = np.zeros(img.shape, dtype=bool)
    levels = np.unique(img)
    levels = levels[levels > 0]
    ones = np.ones_like(img, dtype=float)
    for t in levels:
        lab, n = ndimage.label(img >= t, structure=_STRUCT4)
        if n == 0:
            continue
        idx = np.arange(1, n + 1)
        area = ndimage.sum_labels(ones, lab, idx)
        total = ndimage.sum_labels(img, lab, idx)
        at_t = ndimage.sum_labels((img == t).astype(float), lab, idx)
        O = np.round(total + area * bg_mean)
        E = area * bg_mean
        p = special.gammainc(O, E)
        hit = (at_t > 0) & (p < p_crit)
        if np.any(hit):
            mask |= np.isin(lab, idx[hit])
    return mask


def make_spots(shape, bg_mean, centres, peak, fwhm=3.0, rng=None):
    rng = rng or np.random.default_rng(0)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    mu = np.full(shape, float(bg_mean))
    truth = np.zeros(shape, dtype=bool)
    s = fwhm / 2.3548
    for cy, cx in centres:
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        mu += peak * np.exp(-r2 / (2 * s * s))
        truth |= r2 <= (fwhm) ** 2
    return rng.poisson(mu).astype(float), truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bg_mean', type=float, default=0.2)
    ap.add_argument('--shape', type=int, nargs=2, default=[200, 200])
    ap.add_argument('--n_cal', type=int, default=80)
    ap.add_argument('--n_val', type=int, default=60)
    ap.add_argument('--target_fp', type=float, default=1.0)
    ap.add_argument('--out', type=str, default=None)
    args = ap.parse_args()

    lam = args.bg_mean
    shape = tuple(args.shape)

    print("=" * 78)
    print("POISSON SIGNIFICANCE TEST - VALIDATION")
    print("  background rate lambda = %.4g photons/pixel" % lam)
    print("  frame size             = %dx%d" % shape)
    print("=" * 78)

    # ---- 3. Deviance moments -------------------------------------------------
    print("\n[3] Exact moments of the single-bin Poisson deviance")
    print("    (a chi-square-style threshold assumes mean 1, variance 2)")
    print("    %10s %10s %10s" % ("m", "E[d]", "Var[d]"))
    for m in [0.05, 0.1, lam, 0.5, 1.0, 5.0, 50.0]:
        e, v = deviance_moments(m)
        print("    %10.3g %10.4f %10.4f" % (m, e, v))
    e, v = deviance_moments(lam)
    print("    At your background m=%.3g the deviance has mean %.3f and variance %.3f." % (lam, e, v))
    print("    The asymptotic (1, 2) is simply wrong here. Dolphin (2002) Sec 2.5.")

    # ---- 1. False positives --------------------------------------------------
    print("\n[1] Calibrating on pure-Poisson background ...")
    p_crit = calibrate_p_crit(shape, lam, args.target_fp,
                              n_images=args.n_cal, seed=1, verbosity=1)

    print("\n    Held-out pure-noise frames (every detection is a false positive):")
    rng = np.random.default_rng(12345)
    fp_poly = fp_naive = fp_cal = 0
    for _ in range(args.n_val):
        raw = rng.poisson(lam, size=shape).astype(float)
        img = np.clip(raw - lam, 0.0, None)
        area, O, E, p, g_over_a = node_table(img, lam)
        if area.size == 0:
            continue
        fp_poly += int((g_over_a > gaussian_boundary(area)).sum())
        fp_naive += int((p < 1e-6).sum())
        fp_cal += int((p < p_crit).sum())

    n = float(args.n_val)
    print("      (a) Gaussian polynomial fed with G/area : %9.2f FP/frame" % (fp_poly / n))
    print("      (b) exact Poisson p-value at alpha=1e-6 : %9.2f FP/frame" % (fp_naive / n))
    print("      (c) exact Poisson p-value at p_crit     : %9.2f FP/frame   <-- target %.2f"
          % (fp_cal / n, args.target_fp))
    print("\n    (a) fails because the polynomial is a Monte-Carlo fit to the alpha=1e-6")
    print("        quantile of a GAUSSIAN statistic on SMOOTHED noise (Teeninga et al. 2016).")
    print("    (b) fails because the max-tree only tests nodes whose pixels all exceed the")
    print("        node level, so the photon count is conditioned upward (selection bias).")

    # ---- 2. Detection power --------------------------------------------------
    print("\n[2] Detection power: two Gaussian spots, FWHM 3 px")
    cy, cx = shape[0] // 3, shape[1] // 3
    centres = [(cy, cx), (2 * cy, 2 * cx)]
    print("    %12s %10s %10s %10s" % ("peak ph/px", "recall", "precision", "spots found"))
    for peak in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]:
        r = np.random.default_rng(101)
        raw, truth = make_spots(shape, lam, centres, peak, rng=r)
        img = np.clip(raw - lam, 0.0, None)
        det = significant_mask(img, lam, p_crit)
        tp = int((det & truth).sum())
        recall = tp / max(1, int(truth.sum()))
        precision = tp / max(1, int(det.sum())) if det.any() else 0.0
        lab, nspots = ndimage.label(det, structure=_STRUCT4)
        print("    %12.2f %10.3f %10.3f %10d" % (peak, recall, precision, nspots))
    print("\n    'spots found' should approach 2. Precision ~1 means no background specks.")

    # ---- optional figure -----------------------------------------------------
    if args.out:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            print("\n(matplotlib not installed; skipping figure)")
            return

        rng = np.random.default_rng(7)
        raw = rng.poisson(lam, size=shape).astype(float)
        img = np.clip(raw - lam, 0.0, None)
        area, O, E, p, g_over_a = node_table(img, lam)

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))

        a_grid = np.unique(area)
        ax[0].scatter(area, g_over_a, s=3, alpha=.15, label='pure-noise nodes')
        ax[0].plot(a_grid, gaussian_boundary(a_grid), 'r-', lw=2,
                   label='MTO Gaussian boundary (alpha=1e-6)')
        ax[0].set_xscale('log'); ax[0].set_yscale('log')
        ax[0].set_xlabel('node area (pixels)')
        ax[0].set_ylabel('G / area')
        ax[0].set_title('Poisson deviance vs. the Gaussian boundary\n'
                        'everything above the line is a FALSE POSITIVE')
        ax[0].legend(fontsize=8)

        ax[1].hist(-np.log10(np.maximum(p, 1e-300)), bins=80, log=True,
                   color='0.6', label='pure-noise nodes')
        ax[1].axvline(-np.log10(p_crit), color='g', lw=2,
                      label='calibrated p_crit (%.2e)' % p_crit)
        ax[1].axvline(6, color='r', ls='--', lw=2, label='naive alpha=1e-6')
        ax[1].set_xlabel(r'$-\log_{10} p$  (exact Poisson tail)')
        ax[1].set_ylabel('nodes')
        ax[1].set_title('Null distribution of the exact p-value\n'
                        'selection bias shifts it right of uniform')
        ax[1].legend(fontsize=8)

        fig.suptitle('Poisson significance calibration, lambda = %.3g ph/px, %dx%d'
                     % (lam, shape[0], shape[1]))
        fig.tight_layout()
        fig.savefig(args.out, dpi=140)
        print("\nSaved figure to", args.out)


if __name__ == '__main__':
    main()