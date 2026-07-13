import mtolib.main as mto
from mtolib.poisson_calibration import calibrate_if_needed

"""Example program - Hybrid Poisson (STED) / Gaussian (astronomy) settings."""

# Get the input image and parameters
image, params = mto.setup()

# Pre-process the image.
# Sets params.is_poisson, params.bg_mean, params.bg_variance, params.gain.
processed_image = mto.preprocess_image(image, params,
                                       gaussian_blur=params.gaussian_blur, n=2)

# Calibrate the Poisson significance threshold.
#
# This is a no-op on the Gaussian branch. On the Poisson branch it simulates
# pure-Poisson background frames at the estimated rate, runs them through the
# same clipping and the same max-tree node-selection rule, and picks the
# critical p-value that yields the target number of false positives per image
# (default 1.0).
#
# It is required because MTO's built-in rejection polynomial is a Monte-Carlo
# fit to the alpha=1e-6 quantile of a GAUSSIAN statistic on SMOOTHED noise
# (Teeninga et al. 2016). It is not a valid threshold for Poisson counts.
calibrate_if_needed(processed_image, params)

# Build a max tree
mt = mto.build_max_tree(processed_image, params)

# Filter the tree and find objects
id_map, sig_ancs = mto.filter_tree(mt, processed_image, params)

# Relabel objects for clearer visualisation
id_map = mto.relabel_segments(id_map, shuffle_labels=False)

# Generate output files
mto.generate_image(image, id_map, params)
mto.generate_parameters(image, id_map, sig_ancs, params)