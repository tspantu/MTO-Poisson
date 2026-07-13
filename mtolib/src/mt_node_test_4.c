#include "mt_objects.h"
#include <assert.h>
#include <math.h>
#include <gsl/gsl_sf_gamma.h>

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

  FLOAT_TYPE level = mt->img.data[node_idx];
  FLOAT_TYPE vol   = mt->nodes_attributes[node_idx].volume;
  FLOAT_TYPE area  = (FLOAT_TYPE)mt->nodes[node_idx].area;
  FLOAT_TYPE bg    = mt_o->paras->bg_mean;

  return vol + area * (level + bg);
}

// Exact Poisson upper-tail probability, for Poisson significance testing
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
    // Poisson branch used for extremely low photon count environments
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

    if (O <= E)
    {
      return 0;
    }

    FLOAT_TYPE p = mt_poisson_pvalue(O, E);


    return (p < mt_o->paras->poisson_p_crit) ? 1 : 0;
  }
  else
  {
    // Gaussian branch used for astronomy has remained unchanged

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
    // The rejection polynomial exists only as an alpha=1e-6 fit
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