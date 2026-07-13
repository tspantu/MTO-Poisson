"""Monte-Carlo calibration of the Poisson Likelihood Ratio significance threshold."""

import numpy as np
from scipy import ndimage

_STRUCT4 = np.array([[0, 1, 0],
                     [1, 1, 1],
                     [0, 1, 0]], dtype=bool)


def relevant_nodes(img):
    """Enumerate the max-tree nodes that the C significance test would examine."""
    levels = np.unique(img)
    levels = levels[levels > 0]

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
        at_t = ndimage.sum_labels((img == t).astype(float), lab, idx)

        keep = at_t > 0
        if not np.any(keep):
            continue

        area = area[keep]
        total = total[keep]
        vol = total - area * t

        areas.append(area)
        lvls.append(np.full(area.shape, float(t)))
        vols.append(vol)

    if not areas:
        empty = np.array([], dtype=float)
        return empty, empty, empty

    return (np.concatenate(areas),
            np.concatenate(lvls),
            np.concatenate(vols))


def node_test_statistics(img, bg_mean):
    """Calculates the Poisson Likelihood Ratio (PLR) for every tested node."""
    area, level, volume = relevant_nodes(img)
    if area.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    O = np.round(volume + area * (level + bg_mean))
    E = area * bg_mean

    TS = np.zeros_like(O)
    mask = O > E

    if np.any(mask):
        Om = O[mask]
        Em = E[mask]
        # Dolphin 2002: Poisson Likelihood Ratio (Cash Statistic)
        TS[mask] = 2.0 * (Om * np.log(Om / Em) - (Om - Em))

    return area, TS


def calibrate_p_crit(shape, bg_mean, target_false_positives=1.0,
                     n_images=80, seed=0, verbosity=0):
    """
    Simulates noise frames to find the exact Test Statistic critical value (TS_crit)
    needed to achieve the target false positive rate.
    """
    if not (bg_mean > 0):
        raise ValueError("calibrate_p_crit requires bg_mean > 0, got %r" % (bg_mean,))
    if not (target_false_positives > 0):
        raise ValueError("target_false_positives must be positive")

    rng = np.random.default_rng(seed)
    all_ts = []
    n_nodes = 0

    for _ in range(int(n_images)):
        raw = rng.poisson(bg_mean, size=shape).astype(np.float64)
        img = np.clip(raw - bg_mean, 0.0, None)
        _, ts = node_test_statistics(img, bg_mean)
        if ts.size:
            all_ts.append(ts)
            n_nodes += ts.size

    if not all_ts:
        raise RuntimeError("Calibration produced no max-tree nodes. "
                           "Is bg_mean far too large for this image?")

    all_ts = np.concatenate(all_ts)

    # We want the k-th LARGEST Test Statistic to set our threshold.
    k = int(round(target_false_positives * n_images))
    k = max(1, min(k, all_ts.size))

    # np.partition with a negative index efficiently finds the k-th largest value
    ts_crit = float(np.partition(all_ts, -k)[-k])

    if not (ts_crit > 0.0):
        ts_crit = float(np.nextafter(0.0, 1.0))

    if verbosity:
        print("\n---Poisson threshold calibration (PLR Engine)---")
        print("Simulated frames:", int(n_images))
        print("Background rate (lambda):", bg_mean)
        print("Nodes tested per frame: %.0f" % (n_nodes / float(n_images)))
        print("Target false positives: %.3f per frame" % target_false_positives)
        print("Calibrated TS_crit: %.4f" % ts_crit)

    return ts_crit


def minimum_counts_table(bg_mean, ts_crit, max_area=64):
    """Diagnostic: smallest photon count that pushes the PLR above the critical threshold."""
    rows = []
    for a in range(1, int(max_area) + 1):
        E = a * bg_mean
        k = max(1, int(E) + 1)

        while True:
            ts = 2.0 * (k * np.log(k / E) - (k - E))
            if ts > ts_crit:
                break
            k += 1
            if k > 10000:
                break

        rows.append((a, k))
    return rows


def calibrate_if_needed(processed_image, p):
    """Populate p.poisson_p_crit with the Test Statistic threshold before filtering."""
    if getattr(p, 'is_poisson', 0.0) <= 0.5:
        p.poisson_p_crit = 0.0
        return p.poisson_p_crit

    existing = getattr(p, 'poisson_p_crit', None)

    if existing is not None and existing > 0.0:
        if p.verbosity:
            print("\n---Poisson threshold calibration---")
            print("Using supplied TS_crit  : %.4f" % existing)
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
        print("Minimum photons to exceed PLR significance threshold:")
        for a, k in minimum_counts_table(p.bg_mean, p.poisson_p_crit, max_area=10):
            print("  Area %2d -> needs >= %d photons" % (a, k))

    return p.poisson_p_crit