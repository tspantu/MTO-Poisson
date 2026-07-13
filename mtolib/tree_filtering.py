"""Filter a maxtree."""

import ctypes as ct
import numpy as np

import mtolib.significance_tests as mt_sig
from mtolib import _ctype_classes as mt_class
from mtolib.utils import time_function

# Get access to the compiled C maxtree library
# Defaults to float version
mto_lib = ct.CDLL('mtolib/lib/mt_objects.so')


def init_double_filtering(params):
    """Set up the double version of the maxtree library."""
    global mto_lib

    # If the image is 64 bit, use the double version of the library
    if params.d_type == ct.c_double:
        mto_lib = ct.CDLL('mtolib/lib/mt_objects_double.so')


def up_tree():
    """Process a tree from root to leaves."""
    return mt_class.SIGNODES_TYPE(mto_lib.mt_significant_nodes_up)


def down_tree():
    """Process a tree from leaves to root."""
    return mt_class.SIGNODES_TYPE(mto_lib.mt_significant_nodes_down)


def default_sig_test():
    return mt_sig.default_sig_test(mto_lib)


def get_c_significant_nodes(lib_name):
    """Get a significant nodes function from a compiled library."""
    c_lib = ct.CDLL(lib_name)
    return mt_class.SIGNODES_TYPE(c_lib.significant_nodes)


def filter_tree(mt_in, image, params, sig_test=default_sig_test,
                sig_nodes_function=up_tree):
    if params.verbosity:
        print("\n---Finding Objects---")
    return time_function(filter_tree_timed, (mt_in, image, params, sig_test, sig_nodes_function),
                         params.verbosity, 'find objects')


def filter_tree_timed(mt_in, image, params, sig_test=default_sig_test,
                      sig_nodes_function=up_tree):
    """Filter a maxtree using a given significance test and processing method,
    and return an object id map."""

    # Convert the maxtree object for ctypes compatibility
    mt = mt_in.ctypes_maxtree()

    # Declare an int type pointer type for the object id array
    object_id_type = ct.POINTER(ct.c_int32)

    # Create an object id array and get a pointer to it
    object_ids = np.zeros(image.shape, dtype=ct.c_int32)
    id_pointer = object_ids.ctypes.data_as(object_id_type)

    # Ditto for significant ancestors
    sig_ancs = np.zeros(image.shape, dtype=ct.c_int32) - 3
    sig_anc_pointer = sig_ancs.ctypes.data_as(object_id_type)

    # Get up/down tree functions if necessary
    if sig_nodes_function == up_tree:
        sig_nodes_function = up_tree()
    elif sig_nodes_function == down_tree:
        sig_nodes_function = down_tree()

    # Get sig test if necessary
    if sig_test == default_sig_test:
        sig_test = default_sig_test()

    is_poisson = float(getattr(params, 'is_poisson', 0.0))
    p_crit = float(getattr(params, 'poisson_p_crit', 0.0) or 0.0)

    # Fail loudly in Python rather than tripping a C assert with no context.
    # Updated for the Poisson Likelihood Ratio: TS_crit just needs to be > 0.0
    if is_poisson > 0.5 and not (p_crit > 0.0):
        raise ValueError(
            "The Poisson branch requires a calibrated PLR Test Statistic threshold > 0.0.\n"
            "Call poisson_calibration.calibrate_if_needed(processed_image, params) "
            "after preprocess_image() and before filter_tree().")

    # Create a parameters object.
    # Field order must match `struct mt_parameters` in mt_objects.h.
    mto_params = mt_class.MtParameters(bg_variance=params.bg_variance,
                                       bg_mean=params.bg_mean,
                                       is_poisson=is_poisson,
                                       gain=params.gain,
                                       move_factor=params.move_factor,
                                       alpha=params.alpha,
                                       verbosity=params.verbosity,
                                       min_distance=params.min_distance,
                                       poisson_p_crit=p_crit)

    # Create the MTO struct and a pointer.
    # Avoids memory management issues - creating it in C seems to go very wrong.
    mto_struct = mt_class.MtObjectData(object_ids=id_pointer, mt=ct.pointer(mt),
                                       paras=ct.pointer(mto_params),
                                       significant_nodes=sig_nodes_function,
                                       node_significance_test=sig_test.test,
                                       closest_significant_ancestors=sig_anc_pointer)

    mto_pointer = ct.pointer(mto_struct)

    sig_test.init_test(mto_pointer)

    # Set up the mt_objects c function interface
    mto_lib.mt_objects.argtypes = [ct.POINTER(mt_class.MtObjectData)]
    mto_lib.mt_objects(mto_pointer)

    return object_ids, sig_ancs