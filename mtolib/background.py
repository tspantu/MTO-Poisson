"""Background estimation methods."""

import numpy as np
from scipy import stats
from mtolib.utils import time_function

_REJECT_TILE = False
_ACCEPT_TILE = True

rejection_rate_1 = 0
rejection_rate_2 = 0

# A tile of pure Poisson background with rate lambda is all zeros with
# probability exp(-lambda * N). For a 16x16 tile at lambda = 0.2 that is ~1e-22
# (never happens by chance), but for a 4x4 tile it is ~4% -- so a meaningful
# fraction of genuine background tiles at small tile sizes are all-zero.
#
# Accepting them biases bg_mean DOWNWARD. That matters a great deal here: the
# Poisson significance test compares each node's photon count against
# E = area * bg_mean, so an underestimated bg_mean makes every node look more
# significant than it is, and manufactures background detections. Reject
# all-zero tiles unless they are large enough that an all-zero draw from any
# plausible background is effectively impossible (in which case the tile is a
# masked or dead region and is legitimately flat).
_MIN_PIXELS_FOR_ALL_ZERO_TILE = 64


def estimate_bg(img, verbosity=1, rejection_rate=0.05):
    """Estimate the background mean and variance of an (image) array."""
    global rejection_rate_1, rejection_rate_2

    if verbosity:
        print("\n---Estimating background---")

    rejection_rate_1 = 1 - pow(1 - rejection_rate, 0.5)
    rejection_rate_2 = 1 - pow(1 - rejection_rate, 0.25)

    tile_size = largest_flat_tile(img, rejection_rate)

    if tile_size == 0:
        raise ValueError(
            "No usable background tiles. Every tile was rejected as non-flat. "
            "Try supplying -bg_mean and -bg_variance explicitly.")

    if verbosity > 0:
        print("Using a tile size of", tile_size, "in the background")

    return collect_info(img, tile_size, rejection_rate, verbosity)


def largest_flat_tile(img, sig_level, tile_size_start=4, tile_size_min=2, tile_size_max=7):
    """Find an image's largest flat tile.

    tile_size values are exponents: the actual side length is 2**tile_size.
    Start and min sizes are tuned for low-resolution (e.g. 40x40) images.
    """
    current_size = 2 ** tile_size_start
    max_size = 2 ** tile_size_max
    min_size = 2 ** tile_size_min

    if available_tiles(img, current_size, sig_level):
        while current_size < max_size:
            current_size *= 2
            if not available_tiles(img, current_size, sig_level):
                return int(current_size / 2)
        return max_size
    else:
        while current_size > min_size:
            current_size = int(current_size / 2)
            if available_tiles(img, current_size, sig_level):
                # BUGFIX: original code mistakenly returned min_size here.
                return current_size

    return 0


def available_tiles(img, tile_length, sig_level):
    """Check if at least one background tile is available at this scale."""
    for y in range(0, img.shape[0] - tile_length, tile_length):
        for x in range(0, img.shape[1] - tile_length, tile_length):
            if check_tile_is_flat(img[y:y+tile_length, x:x+tile_length], sig_level):
                return True
    return False


def collect_info(img, tile_length, rejection_rate, verbosity=1):
    """Find all flat tiles of the largest usable tile size."""
    flat_tiles = []

    for y in range(0, img.shape[0] - tile_length, tile_length):
        for x in range(0, img.shape[1] - tile_length, tile_length):
            if check_tile_is_flat(img[y:y+tile_length, x:x+tile_length], rejection_rate):
                flat_tiles.append([x, y])

    if verbosity:
        print("Number of usable tiles:", len(flat_tiles))

    if not flat_tiles:
        raise ValueError("No usable background tiles at the selected tile size")

    return est_mean_and_variance(img, tile_length, flat_tiles)


def check_tile_is_flat(tile, rejection_rate):
    """Test if a tile is flat: check dispersion/normality and equal halves."""

    # In STED a true background tile can legitimately contain zero photons, so
    # all-zero tiles are not blanket-rejected here. See test_normality(), which
    # rejects only SMALL all-zero tiles.
    if np.count_nonzero(~np.isnan(tile)) == 0:
        return _REJECT_TILE

    if test_normality(tile, rejection_rate_1) is False:
        return _REJECT_TILE

    if check_tile_means(tile, rejection_rate_2) is False:
        return _REJECT_TILE

    return _ACCEPT_TILE


def check_tile_means(tile, sig_level):
    """Check if tile halves have equal means."""
    half_height = int(tile.shape[0] / 2)
    half_width = int(tile.shape[1] / 2)

    if not test_mean_equality(tile[:half_height, :], tile[half_height:, :], sig_level):
        return _REJECT_TILE

    if not test_mean_equality(tile[:, :half_width], tile[:, half_width:], sig_level):
        return _REJECT_TILE

    return _ACCEPT_TILE


def test_normality(array, test_statistic):
    """Test that an array's values come from a pure background distribution.

    Bridges the Poisson index of dispersion (low photon counts) and the standard
    Gaussian normality test (processed, non-count astronomical data).

    CAVEAT: the chi-square null for the dispersion statistic
    D = (N-1) * s^2 / xbar is asymptotic in the Poisson rate lambda, NOT in the
    number of pixels N. At lambda << 1 the statistic is discrete and skewed and
    the chi-square p-value is only approximate. That is acceptable for a tile
    flatness screen; it is not an exact test and should not be reported as one.
    """
    arr = array.ravel()
    arr = arr[~np.isnan(arr)]

    if len(arr) <= 1:
        return _REJECT_TILE

    # Bridge: fallback for background-subtracted Gaussian data
    if np.any(arr < 0):
        if len(arr) >= 8:
            _, p = stats.normaltest(arr)
            return _REJECT_TILE if p < test_statistic else _ACCEPT_TILE
        return _REJECT_TILE

    mean = np.mean(arr)

    # All-zero tile. See _MIN_PIXELS_FOR_ALL_ZERO_TILE above.
    if mean == 0:
        if len(arr) >= _MIN_PIXELS_FOR_ALL_ZERO_TILE:
            return _ACCEPT_TILE
        return _REJECT_TILE

    # Poisson index of dispersion (variance-to-mean ratio)
    variance = np.var(arr, ddof=1)
    dof = len(arr) - 1

    d_stat = dof * variance / mean

    p = stats.chi2.sf(d_stat, dof)      # tests for overdispersion (i.e. sources)

    return _REJECT_TILE if p < test_statistic else _ACCEPT_TILE


def test_mean_equality(array_a, array_b, test_statistic):
    """Test that two arrays have equal means.

    Bridges the Poisson rate test (two-sample G-test) for count data and the
    t-test for Gaussian data.
    """
    a = array_a.ravel()
    b = array_b.ravel()
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]

    if len(a) == 0 or len(b) == 0:
        return _REJECT_TILE

    # Bridge: fallback for Gaussian data
    if np.any(a < 0) or np.any(b < 0):
        _, p = stats.ttest_ind(a, b, nan_policy='omit')
        if np.isnan(p):
            return _REJECT_TILE
        return _REJECT_TILE if p < test_statistic else _ACCEPT_TILE

    # Poisson likelihood-ratio rate test (two-sample G-test)
    k_a = np.sum(a)
    k_b = np.sum(b)
    n_a = len(a)
    n_b = len(b)

    if k_a == 0 and k_b == 0:
        return _ACCEPT_TILE

    lambda_pool = (k_a + k_b) / (n_a + n_b)
    e_a = lambda_pool * n_a
    e_b = lambda_pool * n_b

    g_stat = 0.0
    if k_a > 0:
        g_stat += k_a * np.log(k_a / e_a)
    if k_b > 0:
        g_stat += k_b * np.log(k_b / e_b)
    g_stat *= 2.0

    p = stats.chi2.sf(g_stat, 1)        # 1 dof for comparing two Poisson rates

    return _REJECT_TILE if p < test_statistic else _ACCEPT_TILE


def est_mean_and_variance(img, tile_length, usable):
    """Calculate a mean and variance from a list of array indices."""
    total_bg = np.vstack([img[u[1]:u[1]+tile_length,
                              u[0]:u[0]+tile_length] for u in usable])

    return np.nanmean(total_bg, axis=None), np.nanvar(total_bg, axis=None)