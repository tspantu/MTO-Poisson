#include "mt_objects.h"
#include <assert.h>
#include <math.h>

static const INT_TYPE max_area = 4087;

// Original Gaussian rejection boundary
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

// Raw photon counts in a node, for Poisson significance testing
static FLOAT_TYPE mt_poisson_raw_counts(mt_object_data* mt_o, INT_TYPE node_idx)
{
  mt_data* mt = mt_o->mt;

  // Fetch the parent's intensity level
  INT_TYPE parent_idx = mt->nodes[node_idx].parent;
  FLOAT_TYPE parent_level = mt->img.data[parent_idx];

  FLOAT_TYPE vol   = mt->nodes_attributes[node_idx].volume;
  FLOAT_TYPE area  = (FLOAT_TYPE)mt->nodes[node_idx].area;
  FLOAT_TYPE bg    = mt_o->paras->bg_mean;

  // FIX: Because 'vol' is accumulated relative to the parent's level during mt_flood(),
  // we must reconstruct photons using parent_level, NOT the node's own level.
  return vol + area * (parent_level + bg);
}

// Poisson Likelihood Ratio (PLR) Test Statistic
static FLOAT_TYPE mt_poisson_likelihood_ratio(FLOAT_TYPE O, FLOAT_TYPE E)
{
  // If we observe a deficit of photons relative to the background, it is not a source.
  if (O <= E || E <= 0.0)
  {
    return 0.0;
  }

  // TS = 2 * (O * ln(O / E) - (O - E))
  return 2.0 * (O * log(O / E) - (O - E));
}

int mt_node_test_4(mt_object_data* mt_o, INT_TYPE node_idx)
{
  mt_data* mt = mt_o->mt;

  FLOAT_TYPE min_distance = *((FLOAT_TYPE *)mt_o->node_significance_test_data);

  INT_TYPE area = mt->nodes[node_idx].area;

  if (mt_o->paras->is_poisson > 0.5)
  {
    // Poisson Likelihood Ratio Branch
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
      return 0;
    }

    FLOAT_TYPE O = mt_poisson_raw_counts(mt_o, node_idx);

    // Calculate the PLR Test Statistic
    FLOAT_TYPE TS = mt_poisson_likelihood_ratio(O, E);

    // If the Test Statistic is strictly greater than the calibrated critical value, keep it.
    return (TS > mt_o->paras->poisson_p_crit) ? 1 : 0;
  }
  else
  {
    // Gaussian Branch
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
      // Updated log to reflect the PLR test implementation
      printf("Using Poisson significance test: Poisson Likelihood Ratio (PLR),\n"
             "TS_crit = %.4f (Monte-Carlo calibrated).\n",
             mt_o->paras->poisson_p_crit);
    }
    else
    {
      printf("Using Gaussian significance test: powerAlt / variance / area\n"
             "against the alpha=1e-6 rejection boundary.\n");
    }
  }

  if (poisson)
  {
    // The critical value is now a Test Statistic threshold (e.g., 20.5), not a p-value.
    // It must simply be strictly positive.
    if (!(mt_o->paras->poisson_p_crit > 0.0))
    {
      error("Error: Poisson branch requires a calibrated TS_crit > 0.0.\n"
            "       Run poisson_calibration.calibrate_if_needed() before filtering,\n"
            "       or pass -poisson_p_crit explicitly.\n");
    }
  }
  else
  {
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