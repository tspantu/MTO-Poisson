"""Background estimation methods."""

import numpy as np
from scipy import stats
from mtolib.utils import time_function

_REJECT_TILE = False
_ACCEPT_TILE = True

rejection_rate_1 = 0
rejection_rate_2 = 0


def estimate_bg(img, verbosity=1, rejection_rate=0.05):
    """Estimate the background mean and variance of an (image) array."""
    global rejection_rate_1, rejection_rate_2

    if verbosity:
        print("\n---Estimating background---")

    rejection_rate_1 = 1 - pow(1 - rejection_rate, 0.5)
    rejection_rate_2 = 1 - pow(1 - rejection_rate, 0.25)

    # Find a usable tile size
    tile_size = largest_flat_tile(img, rejection_rate)

    if tile_size == 0:
        raise ValueError("No usable background tiles")

    if verbosity > 0:
        print("Using a tile size of", tile_size, "in the background")

    # Return the background mean and variance
    return collect_info(img, tile_size, rejection_rate, verbosity)


def largest_flat_tile(img, sig_level, tile_size_start=4, tile_size_min=2, tile_size_max=7):
    """Find an image's largest flat tile.
       Tile_size values --> 2^tile_size - i.e. parameters should be exponents.
       Note: Start and min sizes adjusted for low-res (e.g. 40x40) images.
    """
    # Convert exponents to sizes
    current_size = 2**tile_size_start
    max_size = 2**tile_size_max
    min_size = 2**tile_size_min

    # If tiles available, double the size until a maximum is found
    if available_tiles(img, current_size, sig_level):
        while current_size < max_size:
            current_size *= 2
            if not available_tiles(img, current_size, sig_level):
                # Return the last level with flat tiles available
                return int(current_size/2)
        # Return the maximum tile size if no limit has been found
        return max_size
    else:
        # If no tiles available, halve size until flat tiles found
        while current_size > min_size:
            current_size = int(current_size / 2)
            if available_tiles(img, current_size, sig_level):
                # BUGFIX applied here: original code mistakenly returned min_size
                return current_size

    # Return 0 if no flat tiles can be found
    return 0


def available_tiles(img, tile_length, sig_level):
    """Check if at least one background tile is available at this scale"""

    # Iterate over tiles
    for y in range(0, img.shape[0] - tile_length, tile_length):
        for x in range(0,img.shape[1]-tile_length, tile_length):
            # Test each tile for flatness
            if check_tile_is_flat(img[y:y+tile_length,x:x+tile_length], sig_level):
                return True
    return False


def collect_info(img, tile_length, rejection_rate, verbosity=1):
    """Find all flat tiles of the largest usable tile size"""

    flat_tiles = []

    for y in range(0, img.shape[0]-tile_length, tile_length):
        for x in range(0,img.shape[1]-tile_length, tile_length):
            # Test each tile for flatness
            if check_tile_is_flat(img[y:y+tile_length, x:x+tile_length], rejection_rate):
                # If flat, add to list
                flat_tiles.append([x,y])

    if verbosity:
        print("Number of usable tiles:", len(flat_tiles))

    # Estimate mean and variance over usable tiles
    return est_mean_and_variance(img, tile_length, flat_tiles)


def check_tile_is_flat(tile, rejection_rate):
    """Test if tile is flat - check normality and equal means"""

    # Removed the `if np.all(tile == 0): return _REJECT_TILE` check.
    # In STED microscopy, a true background tile can legitimately have 0 photons.
    if np.count_nonzero(~np.isnan(tile)) == 0:
        return _REJECT_TILE

    # If tile fails to be normal/poisson, reject it
    if test_normality(tile, rejection_rate_1) is False:
        return _REJECT_TILE

    # If half tile means are not equal, reject the tile
    if check_tile_means(tile, rejection_rate_2) is False:
        return _REJECT_TILE

    return _ACCEPT_TILE


def check_tile_means(tile, sig_level):
    """Check if tile halves have equal means"""

    half_height = int(tile.shape[0] / 2)
    half_width = int(tile.shape[1] / 2)

    # Top and bottom - if means unequal, reject tile
    if not test_mean_equality(tile[:half_height,:], tile[half_height:,:], sig_level):
        return _REJECT_TILE

    # Left and right - if means unequal reject tile
    if not test_mean_equality(
            tile[:,:half_width], tile[:,half_width:], sig_level):
        return _REJECT_TILE

    return _ACCEPT_TILE


def test_normality(array, test_statistic):
    """Test the hypothesis that the values in an array come from a pure background distribution.
       Bridges the Poisson Index of Dispersion for low photon counts and the
       standard Gaussian test for processed, non-count astronomical data."""

    arr_flat = array.ravel()
    arr_flat = arr_flat[~np.isnan(arr_flat)]

    if len(arr_flat) <= 1:
        return _REJECT_TILE

    # BRIDGE CONDITION: Fallback for background-subtracted Gaussian data
    if np.any(arr_flat < 0):
        if len(arr_flat) >= 8:
            k2, p = stats.normaltest(arr_flat)
            return _REJECT_TILE if p < test_statistic else _ACCEPT_TILE
        else:
            return _REJECT_TILE

    mean = np.mean(arr_flat)

    # Perfect Poisson background where expected lambda == 0
    if mean == 0:
        return _ACCEPT_TILE

    # POISSON INDEX OF DISPERSION (Variance-to-Mean Ratio)
    # Robustly detects Poisson overdispersion (sources) at extreme low counts
    variance = np.var(arr_flat, ddof=1)
    N = len(arr_flat)
    dof = N - 1

    D_stat = dof * variance / mean

    # sf (survival function) provides the p-value testing for overdispersion
    p = stats.chi2.sf(D_stat, dof)

    if p < test_statistic:
        return _REJECT_TILE
    else:
        return _ACCEPT_TILE


def test_mean_equality(array_a, array_b, test_statistic):
    """Test the hypothesis that two arrays have an equal mean.
       Bridges the Poisson rate test for count data and the T-test for Gaussian data."""

    a_flat = array_a.ravel()
    b_flat = array_b.ravel()
    a_flat = a_flat[~np.isnan(a_flat)]
    b_flat = b_flat[~np.isnan(b_flat)]

    if len(a_flat) == 0 or len(b_flat) == 0:
        return _REJECT_TILE

    # BRIDGE CONDITION: Fallback for Gaussian data
    if np.any(a_flat < 0) or np.any(b_flat < 0):
        s, p = stats.ttest_ind(a_flat, b_flat, nan_policy='omit')
        return _REJECT_TILE if p < test_statistic else _ACCEPT_TILE

    # POISSON LIKELIHOOD RATIO RATE TEST (G-test for two samples)
    K_A = np.sum(a_flat)
    K_B = np.sum(b_flat)
    N_A = len(a_flat)
    N_B = len(b_flat)

    if K_A == 0 and K_B == 0:
        return _ACCEPT_TILE

    lambda_pool = (K_A + K_B) / (N_A + N_B)
    E_A = lambda_pool * N_A
    E_B = lambda_pool * N_B

    G_stat = 0
    if K_A > 0:
        G_stat += K_A * np.log(K_A / E_A)
    if K_B > 0:
        G_stat += K_B * np.log(K_B / E_B)
    G_stat *= 2

    # 1 degree of freedom for comparing 2 Poisson rates
    p = stats.chi2.sf(G_stat, 1)

    if p < test_statistic:
        return _REJECT_TILE
    else:
        return _ACCEPT_TILE


def est_mean_and_variance(img, tile_length, usable):
    """Calculate a mean and variance from a list of array indices"""

    total_bg = np.vstack([img[u[1]:u[1]+tile_length,
                                  u[0]:u[0]+tile_length] for u in usable])

    return np.nanmean(total_bg, axis=None), np.nanvar(total_bg, axis=None)