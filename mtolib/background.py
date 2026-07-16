"""Background estimation methods."""

import math
import numpy as np
from scipy import stats
from mtolib.utils import time_function

_REJECT_TILE = False
_ACCEPT_TILE = True

rejection_rate_1 = 0
rejection_rate_2 = 0

_MIN_PIXELS_FOR_ALL_ZERO_TILE = 64

def test_mean_equality(array_a, array_b, test_statistic):
    """Test that two arrays have equal means (2-sample G-test)."""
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

    # Poisson rate test (two-sample G-test)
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

    p = stats.chi2.sf(g_stat, 1)

    return _REJECT_TILE if p < test_statistic else _ACCEPT_TILE


def cstat_test(mu):
    """
    Calculates the expected mean (Ce) and variance (Cv) of the C-statistic
    for a single Poisson bin with expected value mu, using the numerical
    approximations from Kaastra (2017).
    """
    # Expected Mean (Ce)
    if mu <= 0.5:
        Ce = -0.25 * mu**3 + 1.38 * mu**2 - 2 * mu * np.log(mu)
    elif mu <= 2.0:
        Ce = -0.00335 * mu**5 + 0.04259 * mu**4 - 0.27331 * mu**3 + 1.381 * mu**2 - 2 * mu * np.log(mu)
    elif mu <= 5.0:
        Ce = 1.019275 + 0.1345 * mu**(0.461 - 0.9 * np.log(mu))
    elif mu <= 10.0:
        Ce = 1.00624 + 0.604 / mu**1.68
    else:
        Ce = 1.0 + 0.1649 / mu + 0.226 / mu**2

    # Expected Variance (Cv)
    if mu <= 0.1:
        Cv = 0.0
        for k in range(5):
            Pk = np.exp(-mu) * (mu**k) / math.factorial(k)
            term = mu if k == 0 else (mu - k + k * np.log(k / mu))
            Cv += 4.0 * Pk * (term**2)
    elif mu <= 0.2:
        Cv = -262 * mu**4 + 195 * mu**3 - 51.24 * mu**2 + 4.34 * mu + 0.77005
    elif mu <= 0.3:
        Cv = 4.23 * mu**2 - 2.8254 * mu + 1.12522
    elif mu <= 0.5:
        Cv = -3.7 * mu**3 + 7.328 * mu**2 - 3.6926 * mu + 1.20641
    elif mu <= 1.0:
        Cv = 1.28 * mu**4 - 5.191 * mu**3 + 7.666 * mu**2 - 3.5446 * mu + 1.15431
    elif mu <= 2.0:
        Cv = 0.1125 * mu**4 - 0.641 * mu**3 + 0.859 * mu**2 + 1.0914 * mu - 0.05748
    elif mu <= 3.0:
        Cv = 0.089 * mu**3 - 0.872 * mu**2 + 2.8422 * mu - 0.67539
    elif mu <= 5.0:
        Cv = 2.12336 + 0.012202 * mu**(5.717 - 2.6 * np.log(mu))
    elif mu <= 10.0:
        Cv = 2.05159 + 0.331 * mu**(1.343 - np.log(mu))
    else:
        Cv = 12.0 / mu**3 + 0.79 / mu**2 + 0.6747 / mu + 2.0

    return Ce, Cv


def test_normality(array, test_statistic):
    """
    Test that an array's values come from a pure background distribution.
    Uses the C-statistic Goodness-of-Fit test for Poisson data (Kaastra 2017).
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

    # All-zero tile check
    if mean == 0:
        if len(arr) >= _MIN_PIXELS_FOR_ALL_ZERO_TILE:
            return _ACCEPT_TILE
        return _REJECT_TILE

    # 1. Calculate Expected C-stat and Variance per pixel
    Ce, Cv = cstat_test(mean)

    N = len(arr)
    E_C_total = N * Ce
    Var_C_total = N * Cv

    # 2. Calculate Observed C-statistic for the tile
    nonzero = arr > 0
    c_terms = mean - arr
    c_terms[nonzero] += arr[nonzero] * np.log(arr[nonzero] / mean)
    C_obs = 2.0 * np.sum(c_terms)

    # 3. Calculate Z-score based on the Central Limit Theorem
    Z = (C_obs - E_C_total) / np.sqrt(Var_C_total)

    # 4. Right-tailed p-value (we test for overdispersion/sources)
    p = stats.norm.sf(Z)

    return _REJECT_TILE if p < test_statistic else _ACCEPT_TILE


def check_tile_means(tile, sig_level):
    """Check if tile halves have equal means."""
    half_height = int(tile.shape[0] / 2)
    half_width = int(tile.shape[1] / 2)

    if not test_mean_equality(tile[:half_height, :], tile[half_height:, :], sig_level):
        return _REJECT_TILE

    if not test_mean_equality(tile[:, :half_width], tile[:, half_width:], sig_level):
        return _REJECT_TILE

    return _ACCEPT_TILE


def check_tile_is_flat(tile, rejection_rate):
    """Test if a tile is flat: check dispersion/normality and equal halves."""
    if np.count_nonzero(~np.isnan(tile)) == 0:
        return _REJECT_TILE

    if test_normality(tile, rejection_rate_1) is False:
        return _REJECT_TILE

    if check_tile_means(tile, rejection_rate_2) is False:
        return _REJECT_TILE

    return _ACCEPT_TILE


def est_mean_and_variance(img, tile_length, usable):
    """Calculate a mean and variance from a list of array indices."""
    total_bg = np.vstack([img[u[1]:u[1]+tile_length,
                              u[0]:u[0]+tile_length] for u in usable])

    return np.nanmean(total_bg, axis=None), np.nanvar(total_bg, axis=None)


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


def available_tiles(img, tile_length, sig_level):
    """Check if at least one background tile is available at this scale."""
    for y in range(0, img.shape[0] - tile_length, tile_length):
        for x in range(0, img.shape[1] - tile_length, tile_length):
            if check_tile_is_flat(img[y:y+tile_length, x:x+tile_length], sig_level):
                return True
    return False


def largest_flat_tile(img, sig_level, tile_size_start=4, tile_size_min=2, tile_size_max=7):
    """Find an image's largest flat tile."""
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
                return current_size

    return 0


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