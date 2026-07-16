"""Statistical tests for max tree filtering."""

import numpy as np

from mtolib._ctype_classes import SIGTEST_TYPE, INIT_TYPE

NO_PARENT = -3


class SignificanceTest:
    """A container class for statistical tests on the maxtree."""

    def __init__(self, test_function, init_function):
        self.test = SIGTEST_TYPE(test_function)
        self.init_test = INIT_TYPE(init_function)

    def setup_test(self, mto):
        mto.node_significance_test = self.test
        self.init_test(mto)


class MtoAccess:
    """Wrapper for mto objects, to simplify python data access."""

    def __init__(self, mto):
        self.mto = mto.contents
        self.mt = self.mto.mt.contents

        self.img = self.mt.img.data
        self.attributes = self.mt.node_attributes
        self.nodes = self.mt.nodes
        self.flags = self.mto.flags

        self.closest_sig_ancs = self.mto.closest_significant_ancestors
        self.main_branches = self.mto.main_branches
        self.main_power_branches = self.mto.main_power_branches

        self.paras = self.mto.paras.contents
        self.sqr_gain = self.paras.gain ** 2
        self.std = np.sqrt(self.paras.bg_variance)

        self.sig_level = self.paras.alpha

    def get_area(self, node):
        return self.nodes[node].area

    def get_parent(self, node):
        return self.nodes[node].parent

    def get_vol(self, node):
        """Max-tree volume attribute.

        This is sum(I(p) - I(node)) over the node, an excess measured
        RELATIVE TO THE NODE'S OWN GREY LEVEL. It is not a photon count and not
        the sum of pixel values. Use get_raw_counts() for photons.
        """
        return self.attributes[node].volume

    def get_pow(self, node):
        """Max-tree power attribute: sum((I(p) - I(node))^2) over the node."""
        return self.attributes[node].power

    def get_value(self, node):
        return self.img[node]

    def get_sig_anc_value(self, node):
        return self.get_value(self.get_sig_anc(node))

    def get_sig_anc(self, node):
        return self.closest_sig_ancs[node]

    def has_sig_anc(self, node):
        return self.get_sig_anc(node) != NO_PARENT

    def has_sig_dec(self, node_id):
        return self.main_branches[node_id] != NO_PARENT

    def is_significant(self, node_id):
        return self.flags[node_id] & 1

    # Poisson helpers

    @property
    def is_poisson(self):
        return self.paras.is_poisson > 0.5

    def get_raw_counts(self, node):
        """Exact raw photon count of a node.

        FIX: In MTO's C memory structure, a node's volume is stored
        relative to its parent's level, not its own.
        """
        area = self.get_area(node)
        parent = self.get_parent(node)

        # If the node is the root, parent is NO_PARENT (-3), so default to 0.0
        parent_level = self.img[parent] if parent >= 0 else 0.0

        return self.get_vol(node) + area * (parent_level + self.paras.bg_mean)

    def get_expected_counts(self, node):
        """Null expectation: photons if this node were pure background."""
        return self.get_area(node) * self.paras.bg_mean

    def get_pvalue(self, node):
        """Exact Poisson upper-tail p-value P(N >= O | Poisson(E))."""
        from scipy import special
        o = np.round(self.get_raw_counts(node))
        e = self.get_expected_counts(node)
        if e <= 0 or o < 1:
            return 1.0
        return float(special.gammainc(o, e))


def default_sig_test(mto_lib):
    """Return the default (compiled C) significance test.

    Dispatches internally on params.is_poisson:
      Poisson  -> exact Poisson tail probability vs. calibrated poisson_p_crit
      Gaussian -> powerAlt/variance/area vs. the alpha=1e-6 rejection polynomial
    """
    return SignificanceTest(mto_lib.mt_node_test_4,
                            mto_lib.mt_use_node_test_4)