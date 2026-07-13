"""Monte-Carlo calibration of the Poisson significance threshold.

WHY THIS EXISTS
---------------
MTO's original significance test compares  powerAlt / variance / area  against a
rejection boundary that is a rational function of node area. Those coefficients
are an empirical fit to a Monte-Carlo estimate of the alpha=1e-6 quantile of
that statistic, measured on *smoothed Gaussian white-noise images*
(Teeninga, Moschini, Trager & Wilkinson 2016). The boundary was simulated, not
derived, and it is specific to the Gaussian statistic.

It cannot be reused for a Poisson statistic. Direct measurement: with the raw
photon counts reconstructed correctly and the Poisson deviance G fed into that
curve as G/area, a pure-Poisson background at 0.2 photons/pixel produces on the
order of 700 false positives per 200x200 image, against MTO's design target of
about 1.

Nor can we simply threshold an exact Poisson p-value at alpha. The max-tree only
ever tests nodes all of whose pixels lie above the node's own grey level, so the
node's photon count is conditioned upward. This selection bias inflates the
exact p-value badly: at lambda = 0.2, the fraction of pure-noise nodes with
p < 1e-6 is about 3.9e-4, roughly 390x the nominal rate.

The fix is the same procedure Teeninga used, applied to the correct null.
Simulate pure-Poisson background images, push them through the identical
clipping and the identical max-tree node-selection rule, compute the exact
Poisson tail probability of every node, and choose p_crit so that the expected
number of surviving nodes per image equals a target (default 1.0). The selection
bias is absorbed automatically, because the simulated nodes are selected the
same way the real ones are.

WHAT THE TEST STATISTIC IS
--------------------------
For a node of area A holding O raw photons, against a background rate lambda:

    E = A * lambda                       expected photons if pure background
    p = P( N >= O | N ~ Poisson(E) )     exact upper-tail probability
      = regularised lower incomplete gamma P(O, E)

This is exact at any photon count. It replaces the Poisson deviance
G = 2(E - O + O ln(O/E)), whose null distribution at sub-photon backgrounds is
nothing like chi-square (at E = 0.2: mean 0.70, variance 0.73, versus the
asymptotic 1 and 2). Dolphin (2002) MNRAS 332, 91, Sec. 2.5 notes that the
(1, 2) moments hold only "at large values of m_i".

NODE ENUMERATION
----------------
`relevant_nodes` reproduces exactly the set of nodes that the C routine
`mt_relevant_nodes` tests: level-root nodes, 4-connectivity, excluding the root
and excluding nodes whose parent shares their grey level. Equivalently, for
every grey level t > 0 and every 4-connected component C of {I >= t} that
contains at least one pixel exactly at level t, (C, t) is a tested node with

    area   = |C|
    level  = t
    volume = sum_{p in C} ( I(p) - t )     (relative, as mt_merge_nodes stores it)

Because low-photon images have very few distinct grey levels, enumerating by
level with scipy.ndimage.label is fast.
"""

import numpy as np
from scipy import ndimage, special

# 4-connectivity, matching mt_conn_4 in maxtree.c
_STRUCT4 = np.array([[0, 1, 0],
                     [1, 1, 1],
                     [0, 1, 0]], dtype=bool)


def relevant_nodes(img):
    """Enumerate the max-tree nodes that the C significance test would examine.

    Returns (area, level, volume) as float arrays. See module docstring.
    """
    levels = np.unique(img)
    levels = levels[levels > 0]          # background floor is 0; root excluded

    areas, lvls, vols = [], [], []
    ones = np.ones_like(img, dtype=float)

    for t in levels:
        mask = img >= t
        lab, n = ndimage.label(mask, structure=_STRUCT4)
        if n == 0:
            continue
        idx = np.arange(1, n + 1)

        area = ndimage.sum_labels(ones, lab, idx)
        total = ndimage.sum_labels(img, lab, idx)
        # Is this component a level root at t, i.e. does it own a pixel at t?
        at_t = ndimage.sum_labels((img == t).astype(float), lab, idx)

        keep = at_t > 0
        if not np.any(keep):
            continue

        area = area[keep]
        total = total[keep]
        vol = total - area * t           # sum(I - t) over the component

        areas.append(area)
        lvls.append(np.full(area.shape, float(t)))
        vols.append(vol)

    if not areas:
        empty = np.array([], dtype=float)
        return empty, empty, empty

    return (np.concatenate(areas),
            np.concatenate(lvls),
            np.concatenate(vols))


def node_pvalues(img, bg_mean):
    """Exact Poisson upper-tail p-value for every tested node of `img`.

    `img` must be the preprocessed image: max(raw - bg_mean, 0).
    """
    area, level, volume = relevant_nodes(img)
    if area.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    # Exact raw photon count. Identical to mt_poisson_raw_counts() in C.
    O = np.round(volume + area * (level + bg_mean))
    E = area * bg_mean

    # P(N >= O | Poisson(E)) == regularised lower incomplete gamma P(O, E)
    p = special.gammainc(O, E)
    return area, p


def calibrate_p_crit(shape, bg_mean, target_false_positives=1.0,
                     n_images=80, seed=0, verbosity=0):
    """Choose p_crit so that pure-Poisson noise yields `target_false_positives`
    detections per image, on average.

    Simulates `n_images` pure-background frames of the given shape at rate
    `bg_mean`, applies the same subtract-and-clip as preprocessing.py, builds
    the same node set, and returns the k-th smallest null p-value where
    k = round(target_false_positives * n_images).
    """
    if not (bg_mean > 0):
        raise ValueError("calibrate_p_crit requires bg_mean > 0, got %r" % (bg_mean,))
    if not (target_false_positives > 0):
        raise ValueError("target_false_positives must be positive")

    rng = np.random.default_rng(seed)
    all_p = []
    n_nodes = 0

    for _ in range(int(n_images)):
        raw = rng.poisson(bg_mean, size=shape).astype(np.float64)
        img = np.clip(raw - bg_mean, 0.0, None)
        _, p = node_pvalues(img, bg_mean)
        if p.size:
            all_p.append(p)
            n_nodes += p.size

    if not all_p:
        raise RuntimeError("Calibration produced no max-tree nodes. "
                           "Is bg_mean far too large for this image?")

    all_p = np.concatenate(all_p)

    k = int(round(target_false_positives * n_images))
    k = max(1, min(k, all_p.size))

    p_crit = float(np.partition(all_p, k - 1)[k - 1])

    # A p_crit of exactly 0 would reject everything. Can happen if the target is
    # so small that the k-th smallest null p-value underflows.
    if not (p_crit > 0.0):
        p_crit = float(np.nextafter(0.0, 1.0))

    if verbosity:
        print("\n---Poisson threshold calibration---")
        print("  simulated frames        :", int(n_images))
        print("  background rate (lambda):", bg_mean)
        print("  nodes tested per frame  : %.0f" % (n_nodes / float(n_images)))
        print("  target false positives  : %.3f per frame" % target_false_positives)
        print("  calibrated p_crit       : %.4e" % p_crit)

    return p_crit


def minimum_counts_table(bg_mean, p_crit, max_area=64):
    """Diagnostic: smallest photon count that makes a node of each area significant.

    Purely informational -- the C code evaluates the p-value directly. Useful for
    a sanity check and for a thesis figure.
    """
    rows = []
    for a in range(1, int(max_area) + 1):
        E = a * bg_mean
        k = 1
        while special.gammainc(k, E) >= p_crit:
            k += 1
            if k > 10000:
                break
        rows.append((a, k))
    return rows


def calibrate_if_needed(processed_image, p):
    """Populate `p.poisson_p_crit` before the tree is filtered.

    No-op on the Gaussian branch. Call after preprocess_image() (which sets
    p.is_poisson and p.bg_mean) and before filter_tree().
    """
    if getattr(p, 'is_poisson', 0.0) <= 0.5:
        p.poisson_p_crit = 0.0
        return p.poisson_p_crit

    # Explicit override wins; lets the user reuse a calibration across frames.
    existing = getattr(p, 'poisson_p_crit', None)
    if existing is not None and 0.0 < existing < 1.0:
        if p.verbosity:
            print("\n---Poisson threshold calibration---")
            print("  using supplied p_crit   : %.4e" % existing)
        return existing

    p.poisson_p_crit = calibrate_p_crit(
        shape=processed_image.shape,
        bg_mean=p.bg_mean,
        target_false_positives=getattr(p, 'poisson_target_fp', 1.0),
        n_images=getattr(p, 'poisson_cal_images', 80),
        seed=getattr(p, 'poisson_cal_seed', 0),
        verbosity=p.verbosity,
    )

    if p.verbosity > 1:
        print("  minimum photons for significance, by node area:")
        for a, k in minimum_counts_table(p.bg_mean, p.poisson_p_crit, max_area=10):
            print("    area %2d -> needs >= %d photons" % (a, k))

    return p.poisson_p_crit