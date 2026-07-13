"""Image pre-processing functions."""

import numpy as np
import scipy.ndimage as ndi

from mtolib import background, utils


def preprocess_image(img, p, gaussian_blur='auto', n=2, nan_value=np.inf):
    """Estimate an image's background, subtract it, optionally smooth, truncate.

    PIPELINE INVARIANT relied upon by the C significance test:

        I(p) = max( R(p) - bg_mean , 0 )

    where R(p) is the raw photon count. The zero-truncation is topologically
    required: it flattens the background into a sea of zeros so that the
    max-tree disconnects sources into isolated sub-trees rather than one
    spiderweb.

    Because every *tested* max-tree node sits at a grey level strictly above
    zero (mt_relevant_nodes skips the root and skips nodes level-equal to their
    parent), no pixel inside a tested node was clipped. The C code can therefore
    reconstruct raw photon counts exactly:

        O_raw(node) = volume + area * ( level + bg_mean )

    Do not reorder or remove subtract_background() / truncate() without updating
    mt_node_test_4.c to match.

    On the Poisson branch, smoothing MUST stay off. Convolution destroys the
    Poisson likelihood (a weighted sum of Poisson variates is not Poisson) and
    would also blur away 1-pixel super-resolution structure.

    Conversely, the Gaussian rejection polynomial in mt_node_test_4.c was
    calibrated on SMOOTHED noise, so the Gaussian branch should normally be run
    with smoothing on. A warning is emitted otherwise.
    """

    # 1. Estimate the background (mean & variance) on the RAW image.
    estimate_background(img, p)

    # 2. Decide pipeline mode BEFORE mutating the image, using raw-image
    #    signatures. Negative pixels => already background-subtracted astronomy
    #    data. A large background mean => raw astronomy frame.
    if gaussian_blur == 'auto':
        is_processed_astro = bool(np.any(img < 0))
        is_raw_astro = (p.bg_mean is not None) and (p.bg_mean > 50)
        gaussian_blur = bool(is_processed_astro or is_raw_astro)

    # 3. Subtract the background.
    new_img = subtract_background(img, p.bg_mean)

    if gaussian_blur:
        if p.verbosity:
            print("\n--> Gaussian pipeline: smoothing active.")
        new_img = smooth_image(new_img, n)
        p.is_poisson = 0.0          # C uses the Gaussian test
    else:
        p.is_poisson = 1.0          # C uses the exact Poisson test

        if p.verbosity:
            print("\n--> Poisson pipeline: smoothing disabled "
                  "(preserves photon statistics and 1-pixel precision).")

        # The Poisson test needs a strictly positive null expectation
        # E = area * bg_mean. A zero background makes the test undefined.
        if p.bg_mean is None or p.bg_mean <= 0:
            raise ValueError(
                "Poisson pipeline requires bg_mean > 0 (E = area * bg_mean is the "
                "null expectation of the significance test). Estimated bg_mean = "
                "{!r}. Supply one with -bg_mean, or check that the background "
                "tiles are not all zero.".format(p.bg_mean)
            )

    new_img = replace_nans(truncate(new_img), nan_value)

    return new_img


def estimate_background(img, p):
    """Estimate background mean & variance."""

    if p.bg_mean is None or p.bg_variance < 0:

        if np.isnan(img).any() and p.verbosity > 0:
            print("WARNING: image contains NAN values which may affect output parameters")

        bg_mean_tmp, bg_variance_tmp = utils.time_function(
            background.estimate_bg, (img, p.verbosity), p.verbosity,
            "estimate background")

        if p.bg_mean is None:
            p.bg_mean = bg_mean_tmp

        if p.bg_variance < 0:
            p.bg_variance = bg_variance_tmp

    # The C library asserts bg_variance > 0, and mt_move_up() divides by gain.
    # For photon-counting data the Poisson variance equals the mean, so falling
    # back to bg_mean is the correct estimate, not a fudge factor.
    if p.bg_variance is None or p.bg_variance <= 0:
        fallback = p.bg_mean if (p.bg_mean is not None and p.bg_mean > 0) else 1e-6
        if p.verbosity:
            print("WARNING: non-positive background variance; using Poisson "
                  "Var = Mean = {:.6g}".format(fallback))
        p.bg_variance = fallback

    estimate_gain(img, p)

    if p.verbosity:
        print("\n---Background Estimates---")
        print("Background mean:     ", p.bg_mean)
        print("Background variance: ", p.bg_variance)
        print("Gain:                ", p.gain, "electrons/ADU")
        if p.bg_mean and p.bg_mean > 0:
            vmr = p.bg_variance / p.bg_mean
            print("Variance/mean ratio:  {:.3f}".format(vmr))
            if p.verbosity > 1 and not (0.5 < vmr < 2.0):
                print("  NOTE: a pure Poisson background has variance/mean = 1. "
                      "A large departure suggests structured background "
                      "(in STED, anti-Stokes emission follows the depletion "
                      "beam and is not spatially uniform) or a bad tile "
                      "selection.")


def estimate_gain(img, p):
    """Estimate gain.

    For photon-counting detectors (STED) the correct gain is 1 electron/count,
    and indeed (bg_mean - soft_bias) / bg_variance -> 1 when Var == Mean.
    The guards below stop a degenerate estimate from producing a non-positive or
    non-finite gain, which the C library asserts on and which mt_move_up() would
    otherwise divide by.
    """
    # soft_bias defaults to None in the argument parser. Leaving it None raises
    # TypeError on the subtraction below for any non-negative image.
    if getattr(p, 'soft_bias', None) is None:
        p.soft_bias = 0.0

    if p.gain < 0:
        image_minimum = np.nanmin(img)
        if image_minimum < 0:
            p.soft_bias = image_minimum

        if p.bg_variance > 0:
            p.gain = (p.bg_mean - p.soft_bias) / p.bg_variance
        else:
            p.gain = 1.0

    if not np.isfinite(p.gain) or p.gain <= 0:
        if p.verbosity:
            print("WARNING: non-positive or non-finite gain estimate; "
                  "using gain = 1.0 (photon counting).")
        p.gain = 1.0


def subtract_background(img, value):
    """Subtract the background from an image."""
    return img - value


def truncate(img):
    """Set all negative values in an array to zero.

    Topologically required: creates the flat zero background that lets the
    max-tree disconnect sources.

    Note this is a biased operation on Poisson data. For X ~ Poisson(lambda),
    E[max(X - lambda, 0)] > 0 (about 0.16 at lambda = 0.2), so the surviving
    background is not mean-zero. This is precisely why the significance test
    reconstructs raw photon counts rather than trusting the clipped values, and
    why the threshold is calibrated on simulated data that has been clipped the
    same way.
    """
    return img.clip(min=0)


def smooth_image(img, n=2):
    """Apply a Gaussian smoothing function to an image."""
    return ndi.gaussian_filter(img, utils.fwhm_to_sigma(n))


def replace_nans(img, value=np.inf):
    if value == 0:
        return np.nan_to_num(img)
    img[np.isnan(img)] = value
    return img