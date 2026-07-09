import mtolib.main as mto

"""Example program - using Hybrid Poisson/Gaussian settings"""

# Get the input image and parameters
image, params = mto.setup()

# Pre-process the image
# Passes the parsed command-line argument ('auto', True, or False)
processed_image = mto.preprocess_image(image, params, gaussian_blur=params.gaussian_blur, n=2)

# Build a max tree
mt = mto.build_max_tree(processed_image, params)

# Filter the tree and find objects
id_map, sig_ancs = mto.filter_tree(mt, processed_image, params)

# Relabel objects for clearer visualisation
id_map = mto.relabel_segments(id_map, shuffle_labels=False)

# Generate output files
mto.generate_image(image, id_map, params)
mto.generate_parameters(image, id_map, sig_ancs, params)