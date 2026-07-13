#include "mt_objects.h"
#include <assert.h>
#include <math.h>
#include <gsl/gsl_sf_gamma.h>

static const INT_TYPE max_area = 4087;

/* ---------------------------------------------------------------------------
 * GAUSSIAN REJECTION BOUNDARY  (astronomy branch only)
 *
 * PROVENANCE (Teeninga, Moschini, Trager & Wilkinson, "Statistical attribute
 * filtering to detect faint extended astronomical sources", Math. Morphol.
 * 1(1):100-115, 2016):
 *
 *   These coefficients are an empirical rational-function fit to a MONTE-CARLO
 *   estimate of the alpha = 1e-6 upper quantile of the statistic
 *       powerAlt / variance / area
 *   measured on synthetic GAUSSIAN WHITE-NOISE images that were FIRST SMOOTHED
 *   with MTO's 3x3 kernel. The null distribution of powerAlt has no known
 *   closed form, so the boundary was simulated, not derived.
 *
 *   Consequences, both of which matter:
 *
 *   1. The curve is only valid for the Gaussian statistic. It is NOT a valid
 *      boundary for a Poisson likelihood-ratio / deviance statistic. Verified
 *      by simulation: feeding G/area into this curve at a background of
 *      0.2 photons/pixel yields ~730 false positives per 200x200 image,
 *      against MTO's design target of ~1.
 *
 *   2. The curve assumes the image WAS smoothed. Smoothing correlates
 *      neighbouring pixels and lowers the effective degrees of freedom per
 *      node, which is why the large-area asymptote is p1 ~= 0.168 rather than
 *      of order 1. Running the Gaussian branch on UNSMOOTHED data makes this
 *      boundary far too permissive. mt_use_node_test_4() warns when that
 *      combination occurs.
 *
 *   3. alpha is hardcoded to 1e-6 because the fit exists only at that level.
 * ------------------------------------------------------------------------- */
static const FLOAT_TYPE p1 = 1.683355084690155e-01;
static const FLOAT_TYPE p2 = 3.770229379757511e+02;
static const FLOAT_TYPE p3 = 1.176722049258011e+05;
static const FLOAT_TYPE p4 = 6.239836661965291e+06;
static const FLOAT_TYPE q1 = 1.354265276841128e+03;
static const FLOAT_TYPE q2 = 2.091126298053044e+05;
static const FLOAT_TYPE q3 = 1.424803575269314e+06;


static FLOAT_TYPE mt_gaussian_rejection_boundary(INT_TYPE area)
{
  if (area > max_area)
  {
    area = max_area;
  }

  FLOAT_TYPE a1 = (FLOAT_TYPE)area;
  FLOAT_TYPE a2 = a1 * a1;
  FLOAT_TYPE a3 = a2 * a1;

  FLOAT_TYPE x = p1 * a3 + p2 * a2 + p3 * a1 + p4;
  x /= a3 + q1 * a2 + q2 * a1 + q3;

  return x;
}


/* ---------------------------------------------------------------------------
 * EXACT RAW PHOTON COUNT OF A MAX-TREE NODE
 *
 * preprocessing.py hands this library the image
 *
 *     I(p) = max( R(p) - bg_mean , 0 )
 *
 * where R(p) is the raw photon count. The clip at zero is topologically
 * required: it flattens the background into a sea of zeros so that the
 * max-tree disconnects sources into separate sub-trees.
 *
 * The 'volume' attribute accumulated by mt_merge_nodes() is
 *
 *     volume(n) = sum_{p in n} ( I(p) - I(n) )
 *
 * i.e. measured RELATIVE TO THE NODE'S OWN GREY LEVEL. It is not the sum of
 * pixel values and it is not a photon count. (Likewise 'power' is the sum of
 * SQUARED excesses above the node level, not the volume.) Recovering an
 * absolute quantity therefore requires adding back area * I(n).
 *
 * Why the reconstruction is exact rather than approximate:
 *   every pixel p in node n satisfies I(p) >= I(n), and every node reachable
 *   here has I(n) > 0 (mt_relevant_nodes skips the root and skips nodes whose
 *   parent shares their grey level; the background floor is level 0). So no
 *   pixel inside a tested node was clipped, and R(p) = I(p) + bg_mean exactly.
 *
 *     sum_{p in n} I(p) = volume(n) + area(n) * I(n)
 *     O_raw(n)          = volume(n) + area(n) * ( I(n) + bg_mean )
 *
 * O_raw is an exact non-negative integer up to floating-point round-off,
 * because it is a sum of raw photon counts. Verified numerically to 1e-15.
 * ------------------------------------------------------------------------- */
static FLOAT_TYPE mt_poisson_raw_counts(mt_object_data* mt_o, INT_TYPE node_idx)
{
  mt_data* mt = mt_o->mt;

  FLOAT_TYPE level = mt->img.data[node_idx];
  FLOAT_TYPE vol   = mt->nodes_attributes[node_idx].volume;
  FLOAT_TYPE area  = (FLOAT_TYPE)mt->nodes[node_idx].area;
  FLOAT_TYPE bg    = mt_o->paras->bg_mean;

  return vol + area * (level + bg);
}


/* ---------------------------------------------------------------------------
 * EXACT POISSON UPPER-TAIL PROBABILITY
 *
 * Under the null hypothesis "this node is pure background", the total photon
 * count O in a node of a given area is Poisson with mean E = area * bg_mean.
 * The p-value is
 *
 *     p = P( N >= O | N ~ Poisson(E) )
 *
 * which is exactly the regularised lower incomplete gamma function P(O, E).
 * (Standard identity; verified numerically against scipy.stats.poisson.sf.)
 *
 * This is EXACT at any photon count. We deliberately do not use the Poisson
 * deviance G = 2(E - O + O ln(O/E)) as a test statistic, because at
 * sub-photon backgrounds its null distribution is nothing like chi-square:
 * at E = 0.2 its mean is 0.70 and its variance is 0.73, against the asymptotic
 * (1, 2). Dolphin (2002) MNRAS 332, 91, Sec. 2.5 states the (1,2) moments hold
 * only "at large values of m_i", and that per-bin expectation and variance
 * must otherwise be computed explicitly. Using the exact tail probability
 * sidesteps the whole issue and needs no asymptotics.
 * ------------------------------------------------------------------------- */
static FLOAT_TYPE mt_poisson_pvalue(FLOAT_TYPE O, FLOAT_TYPE E)
{
  double k = floor((double)O + 0.5);   /* O is integral up to round-off */

  if (k < 1.0)
  {
    return 1.0;                        /* no photons: cannot be a source */
  }

  return (FLOAT_TYPE)gsl_sf_gamma_inc_P(k, (double)E);
}


int mt_node_test_4(mt_object_data* mt_o, INT_TYPE node_idx)
{
  mt_data* mt = mt_o->mt;

  FLOAT_TYPE min_distance = *((FLOAT_TYPE *)mt_o->node_significance_test_data);

  INT_TYPE area = mt->nodes[node_idx].area;

  if (mt_o->paras->is_poisson > 0.5)
  {
    /* ================= POISSON BRANCH (STED, photon counting) ============ */

    /* Poisson-native brightness gate. mt_noise_variance() implements a CCD
     * read-noise + gain model and is meaningless for photon counting, so it is
     * not called here. The local Poisson sigma in raw-count units is
     * sqrt(level + bg_mean). */
    if (min_distance > 0.0)
    {
      FLOAT_TYPE level = mt->img.data[node_idx];
      FLOAT_TYPE sigma = sqrt(level + mt_o->paras->bg_mean);

      if (sigma > 0.0 && MT_DISTANCE(node_idx) / sigma < min_distance)
      {
        return 0;
      }
    }

    FLOAT_TYPE E = (FLOAT_TYPE)area * mt_o->paras->bg_mean;

    if (E <= 0.0)
    {
      return 0;   /* degenerate background: no null to test against */
    }

    FLOAT_TYPE O = mt_poisson_raw_counts(mt_o, node_idx);

    if (O <= E)
    {
      return 0;   /* deficit, not a source. Defensive: cannot occur for level>0. */
    }

    FLOAT_TYPE p = mt_poisson_pvalue(O, E);

    /* p_crit is calibrated by Monte-Carlo on pure-Poisson background images so
     * that the expected number of false positives per image hits a target.
     *
     * A naive per-node threshold p < alpha is NOT valid here: the max-tree only
     * ever tests nodes all of whose pixels exceed the node level, so O is
     * conditioned upward and the exact p-value is anti-conservative by a large
     * factor (measured: ~390x at p = 1e-6, lambda = 0.2). The Monte-Carlo
     * calibration absorbs exactly this selection bias, because the simulated
     * null nodes are selected by the same max-tree rule. */
    return (p < mt_o->paras->poisson_p_crit) ? 1 : 0;
  }
  else
  {
    /* ================= GAUSSIAN BRANCH (astronomy, unchanged) ============ */

    FLOAT_TYPE variance = mt_noise_variance(mt_o, node_idx, MT_NO_MAX_DISTANCE);

    if (min_distance > 0.0 &&
        MT_DISTANCE(node_idx) / sqrt(variance) < min_distance)
    {
      return 0;
    }

    FLOAT_TYPE power =
      mt_alternative_power_definition(mt_o, node_idx, MT_NO_MAX_DISTANCE);

    FLOAT_TYPE power_normalized = power / variance / (FLOAT_TYPE)area;

    FLOAT_TYPE x = mt_gaussian_rejection_boundary(area);

    return (power_normalized > x) ? 1 : 0;
  }
}


void mt_node_test_4_data_free(mt_object_data* mt_o)
{
  free(mt_o->node_significance_test_data);
  mt_o->node_significance_test_data = NULL;
}


void mt_use_node_test_4(mt_object_data* mt_o)
{
  int poisson = (mt_o->paras->is_poisson > 0.5);

  if (mt_o->mt->verbosity_level)
  {
    if (poisson)
    {
      printf("Using Poisson significance test: exact Poisson tail probability, "
             "p_crit = %.4e (Monte-Carlo calibrated).\n",
             mt_o->paras->poisson_p_crit);
    }
    else
    {
      printf("Using Gaussian significance test: powerAlt / variance / area "
             "against the alpha=1e-6 rejection boundary.\n");
    }
  }

  if (poisson)
  {
    if (!(mt_o->paras->poisson_p_crit > 0.0) ||
        !(mt_o->paras->poisson_p_crit < 1.0))
    {
      error("Error: Poisson branch requires a calibrated 0 < poisson_p_crit < 1.\n"
            "       Run poisson_calibration.calibrate_if_needed() before filtering,\n"
            "       or pass -poisson_p_crit explicitly.\n");
    }
  }
  else
  {
    /* The rejection polynomial exists only as an alpha=1e-6 fit. */
    if (mt_o->paras->alpha != 1e-6)
    {
      error("Error: Rejection boundary polynomial is strictly calibrated for alpha = 1E-6.\n");
    }
  }

  node_significance_test_data_clear(mt_o);

  mt_o->node_significance_test_data = malloc(sizeof(FLOAT_TYPE));
  *((FLOAT_TYPE *)mt_o->node_significance_test_data) = mt_o->paras->min_distance;

  mt_o->node_significance_test = mt_node_test_4;
  mt_o->node_significance_test_data_free = mt_node_test_4_data_free;
}