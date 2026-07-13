#include <math.h>
#include <gsl/gsl_cdf.h>
#include <assert.h>

#include "maxtree.h"
#include "mt_objects.h"


void mt_relevant_nodes(mt_object_data* mt_o)
{
  // Sort the nodes by image value.
  // Do not include the root or nodes where the parent has the same image value.
  //
  // NOTE: this guarantees every tested node has a grey level strictly greater
  // than its parent's. Combined with the zero-truncated background, it means
  // every tested node sits at level > 0 -- exactly the condition that makes the
  // raw photon-count reconstruction in mt_node_test_4.c exact.

  mt_data *mt = mt_o->mt;

  mt_heap heap;
  mt_heap_alloc_entries(&heap);

  SHORT_TYPE y;
  for (y = 0; y != mt->img.height; ++y)
  {
    SHORT_TYPE x;
    for (x = 0; x != mt->img.width; ++x)
    {
      INT_TYPE i = y * mt->img.width + x;
      INT_TYPE parent_idx = mt->nodes[i].parent;

      if (MT_IS_ROOT(mt, i) ||
        mt->img.data[parent_idx] == mt->img.data[i])
      {
        continue;
      }

      mt_pixel pixel;
      pixel.location.x = x;
      pixel.location.y = y;
      pixel.value = mt->img.data[i];
      mt_heap_insert(&heap, &pixel);
    }
  }

  mt_o->relevant_indices_len = MT_HEAP_SIZE(&heap);
  mt_o->relevant_indices = malloc(MT_HEAP_SIZE(&heap) *
    sizeof(*mt_o->relevant_indices));

  if (mt->verbosity_level > 1)
  {
    printf("Number of nodes to be tested: %d.\n",
      mt_o->relevant_indices_len);
  }

  INT_TYPE i;
  for (i = mt_o->relevant_indices_len; i--;)
  {
    const mt_pixel* removed = mt_heap_remove(&heap);
    mt_o->relevant_indices[i] = removed->location.x +
      removed->location.y * mt->img.width;
  }

  mt_heap_free_entries(&heap);
}


void mt_update_parent_main_branch(
  mt_object_data* mt_o, INT_TYPE node_idx)
{
  // Update the ancestor's main branch, i.e. the largest child node of this
  // node's closest significant ancestor.

  mt_data *mt = mt_o->mt;

  if (!MT_HAVE_SIGNIFICANT_ANCESTOR(node_idx))
    return;

  INT_TYPE ancestor_idx = mt_o->closest_significant_ancestors[node_idx];

  if (MT_HAVE_SIGNIFICANT_DESCENDANT(ancestor_idx))
  {
    if (mt->nodes[mt_o->main_branches[ancestor_idx]].area <
      mt->nodes[node_idx].area)
    {
      mt_o->main_branches[ancestor_idx] = node_idx;
    }
  }
  else
  {
    MT_SET_HAVE_SIGNIFICANT_DESCENDANT(ancestor_idx);
    mt_o->main_branches[ancestor_idx] = node_idx;
  }
}


void mt_significant_nodes_up(mt_object_data* mt_o)
{
  // Test each relevant node for significance, root -> leaves.

  mt_data *mt = mt_o->mt;

  INT_TYPE num_significant = 0;

  INT_TYPE i;
  for (i = 0; i != mt_o->relevant_indices_len; ++i)
  {
    INT_TYPE node_idx = mt_o->relevant_indices[i];
    INT_TYPE parent_idx = mt->nodes[node_idx].parent;

    if (MT_SIGNIFICANT(parent_idx))
    {
      mt_o->closest_significant_ancestors[node_idx] = parent_idx;
    }
    else if (MT_HAVE_SIGNIFICANT_ANCESTOR(parent_idx))
    {
      mt_o->closest_significant_ancestors[node_idx] =
        mt_o->closest_significant_ancestors[parent_idx];
    }

    if (mt_o->node_significance_test(mt_o, node_idx))
    {
      MT_SET_SIGNIFICANT(node_idx);
      ++num_significant;
      mt_update_parent_main_branch(mt_o, node_idx);
    }
  }

  if (mt->verbosity_level > 1)
  {
    printf("%d significant nodes.\n", num_significant);
  }

  mt_o->num_significant_nodes = num_significant;
}


void mt_significant_nodes_down(mt_object_data* mt_o)
{
  // Test each relevant node for significance, leaves -> root.
  //
  // BUGFIX: the original loop condition was `i < 0`, which is false on entry
  // because relevant_indices_len > 0. The body never executed and the function
  // silently reported zero significant nodes. Corrected to `i >= 0`.

  mt_data *mt = mt_o->mt;

  INT_TYPE num_significant = 0;

  INT_TYPE i;
  for (i = mt_o->relevant_indices_len - 1; i >= 0; --i)
  {
    INT_TYPE node_idx = mt_o->relevant_indices[i];
    INT_TYPE parent_idx = mt->nodes[node_idx].parent;

    if (MT_SIGNIFICANT(parent_idx))
    {
      mt_o->closest_significant_ancestors[node_idx] = parent_idx;
    }
    else if (MT_HAVE_SIGNIFICANT_ANCESTOR(parent_idx))
    {
      mt_o->closest_significant_ancestors[node_idx] =
        mt_o->closest_significant_ancestors[parent_idx];
    }

    if (mt_o->node_significance_test(mt_o, node_idx))
    {
      MT_SET_SIGNIFICANT(node_idx);
      ++num_significant;
      mt_update_parent_main_branch(mt_o, node_idx);
    }
  }

  if (mt->verbosity_level)
  {
    printf("%d significant nodes.\n", num_significant);
  }

  mt_o->num_significant_nodes = num_significant;
}


void mt_find_objects(mt_object_data* mt_o)
{
  // Count significant nodes and set object markers.

  mt_data *mt = mt_o->mt;

  INT_TYPE num_objects = 0;
  INT_TYPE num_objects_nested = 0;

  INT_TYPE i;
  for (i = 0; i != mt->img.size; ++i)
  {
    if (!MT_SIGNIFICANT(i))
    {
      continue;
    }

    if (!MT_HAVE_SIGNIFICANT_ANCESTOR(i))
    {
      ++num_objects;
      MT_SET_OBJECT(i);
      continue;
    }

    INT_TYPE parent = mt_o->closest_significant_ancestors[i];

    if (mt_o->main_branches[parent] != i)
    {
      ++num_objects_nested;
      MT_SET_OBJECT(i);
      continue;
    }

    // Significant nodes that ARE the main branch of their significant ancestor
    // are not marked as separate objects.
  }

  num_objects += num_objects_nested;

  if (mt->verbosity_level)
  {
    printf("Found %d objects (including %d nested).\n", num_objects,
      num_objects_nested);
  }

  mt_o->num_objects = num_objects;
}


void mt_main_power_branches(mt_object_data* mt_o)
{
  // Find the descendant of each node with the highest power.

  mt_data *mt = mt_o->mt;

  INT_TYPE i;
  for (i = 0; i != mt->img.size; ++i)
  {
    if (MT_IS_ROOT(mt, i))
    {
      continue;
    }

    INT_TYPE parent = mt->nodes[i].parent;

    if (MT_HAVE_DESCENDANT(parent))
    {
      if (mt->nodes_attributes[mt_o->main_power_branches[parent]].power
            < mt->nodes_attributes[i].power)
      {
        mt_o->main_power_branches[parent] = i;
      }
    }
    else
    {
      MT_SET_HAVE_DESCENDANT(parent);
      mt_o->main_power_branches[parent] = i;
    }
  }
}


void mt_move_up(mt_object_data* mt_o)
{
  // Move object markers up the tree.
  //
  // NOTE: the sigma below is a Gaussian CCD noise model,
  //     sigma = sqrt( base/gain + bg_variance ).
  // For photon counting with gain == 1 and bg_variance == bg_mean this
  // coincides with the Poisson sigma sqrt(base + bg_mean), so the heuristic
  // stays reasonable on the Poisson branch -- but only by that coincidence.
  // Overriding gain or bg_variance by hand for STED data will silently give the
  // wrong noise scale here.
  //
  // While diagnosing detection quality, run with -move_factor 0 so that marker
  // migration does not confound the significance test.

  mt_data *mt = mt_o->mt;

  if (mt_o->paras->move_factor == 0.0)
  {
    return;
  }

  INT_TYPE i;
  for (i = 0; i != mt->img.size; ++i)
  {
    if (!MT_OBJECT(i) || MT_DONT_MOVE(i))
    {
      continue;
    }

    MT_UNSET_OBJECT(i);

    FLOAT_TYPE base = mt->img.data[i] - MT_DISTANCE(i);

    FLOAT_TYPE var = base / mt_o->paras->gain + mt_o->paras->bg_variance;
    if (var < 0.0)
    {
      var = 0.0;
    }

    base += mt_o->paras->move_factor * sqrt(var);

    INT_TYPE next_idx = i;
    while (mt->img.data[next_idx] < base)
    {
      if (MT_HAVE_SIGNIFICANT_DESCENDANT(next_idx))
      {
        next_idx = mt_o->main_branches[next_idx];
      }
      else if (MT_HAVE_DESCENDANT(next_idx))
      {
        next_idx = mt_o->main_power_branches[next_idx];
      }
      else
      {
        break;
      }
    }

    MT_SET_OBJECT(next_idx);
    MT_SET_DONT_MOVE(next_idx);
  }
}


void mt_objects_free(mt_object_data* mt_o)
{
  free(mt_o->flags);
  free(mt_o->main_branches);
  free(mt_o->main_power_branches);
  free(mt_o->relevant_indices);

  if (mt_o->node_significance_test_data_free != NULL)
  {
    mt_o->node_significance_test_data_free(mt_o);
  }
}


void mt_objects_init(mt_object_data *mt_o)
{
  INT_TYPE img_size = mt_o->mt->img.size;

  mt_o->flags = safe_calloc(img_size, sizeof(*mt_o->flags));

  mt_o->main_branches = safe_malloc(img_size *
    sizeof(*mt_o->main_branches));

  mt_o->main_power_branches = safe_malloc(img_size *
    sizeof(*mt_o->main_power_branches));
}


// The main method for object detection
void mt_objects(mt_object_data* mt_o)
{
  mt_objects_init(mt_o);

  // bg_variance and gain are only meaningful on the Gaussian branch, but
  // mt_move_up() uses both regardless, so they must still be sane.
  assert(mt_o->paras->bg_variance > 0);
  assert(mt_o->paras->gain > 0);
  assert(mt_o->paras->move_factor >= 0);
  assert(mt_o->node_significance_test != NULL);

  // The Poisson branch needs a strictly positive background rate: it is the
  // null expectation E = area * bg_mean of the significance test.
  if (mt_o->paras->is_poisson > 0.5)
  {
    assert(mt_o->paras->bg_mean > 0);
    assert(mt_o->paras->poisson_p_crit > 0);
    assert(mt_o->paras->poisson_p_crit < 1);
  }

  mt_relevant_nodes(mt_o);

  mt_o->significant_nodes(mt_o);

  mt_find_objects(mt_o);

  if (mt_o->paras->move_factor != 0)
  {
    mt_main_power_branches(mt_o);
    mt_move_up(mt_o);
  }

  mt_object_ids(mt_o);
}


// Marks object ids
void mt_object_ids(mt_object_data* mt_o)
{
  mt_data *mt = mt_o->mt;

  INT_TYPE i;
  for (i = 0; i != mt->img.size; ++i)
  {
    if (MT_CHECKED_FOR_OBJECT(i))
    {
      continue;
    }

    INT_TYPE next_idx = i;

    while (next_idx != MT_NO_PARENT && !MT_OBJECT(next_idx) &&
        !MT_CHECKED_FOR_OBJECT(next_idx))
    {
      MT_SET_CHECKED_FOR_OBJECT(next_idx);
      next_idx = mt->nodes[next_idx].parent;
    }

    INT_TYPE object_id;
    INT_TYPE end_idx;

    if (next_idx == MT_NO_PARENT)
    {
      object_id = MT_NO_OBJECT;
      end_idx = next_idx;
    }
    else if (MT_CHECKED_FOR_OBJECT(next_idx))
    {
      object_id = mt_o->object_ids[next_idx];
      end_idx = next_idx;
    }
    else if (MT_OBJECT(next_idx))
    {
      object_id = next_idx;
      end_idx = mt->nodes[next_idx].parent;
      MT_SET_CHECKED_FOR_OBJECT(object_id);
    }
    else
    {
      // Unreachable given the loop condition above, but leaving object_id
      // uninitialised here would be undefined behaviour.
      object_id = MT_NO_OBJECT;
      end_idx = next_idx;
    }

    next_idx = i;
    do
    {
      mt_o->object_ids[next_idx] = object_id;
      next_idx = mt->nodes[next_idx].parent;
    } while (next_idx != end_idx);
  }
}


void node_significance_test_data_clear(mt_object_data* mt_o)
{
  if (mt_o->node_significance_test_data != NULL)
  {
    mt_o->node_significance_test_data_free(mt_o);
  }

  mt_o->node_significance_test_data_free = NULL;
  mt_o->node_significance_test_data = NULL;
}


FLOAT_TYPE mt_noise_variance(mt_object_data* mt_o,
  INT_TYPE node_idx, FLOAT_TYPE max_normalized_distance)
{
  mt_data* mt = mt_o->mt;

  assert(mt_o->relevant_indices_len > 0);

  FLOAT_TYPE variance = mt_o->paras->bg_variance;

  if (MT_HAVE_SIGNIFICANT_ANCESTOR(node_idx))
  {
    variance +=
      mt->img.data[mt_o->closest_significant_ancestors[node_idx]] /
      mt_o->paras->gain;
  }

  if (max_normalized_distance >= 0)
  {
    FLOAT_TYPE distance = MT_DISTANCE(node_idx);

    FLOAT_TYPE rms = sqrt(variance);

    if (distance / rms > max_normalized_distance)
    {
      FLOAT_TYPE max_normalized_distance_sqr = max_normalized_distance *
        max_normalized_distance;

      FLOAT_TYPE gain_sqr = mt_o->paras->gain * mt_o->paras->gain;

      FLOAT_TYPE b = 2 * mt->img.data[node_idx] * mt_o->paras->gain;

      FLOAT_TYPE f_a = b + max_normalized_distance_sqr - max_normalized_distance *
          sqrt(4 * mt_o->paras->bg_variance * gain_sqr + 2 * b + max_normalized_distance_sqr);

      f_a /= 2 * mt_o->paras->gain;

      variance = f_a / mt_o->paras->gain + mt_o->paras->bg_variance;
    }
  }

  return variance;
}


FLOAT_TYPE mt_alternative_power_definition(mt_object_data* mt_o,
  INT_TYPE node_idx, FLOAT_TYPE max_normalized_distance)
{
  mt_data* mt = mt_o->mt;

  assert(mt_o->relevant_indices_len > 0);

  mt_node *node = mt->nodes + node_idx;
  mt_node_attributes *attr = mt->nodes_attributes + node_idx;

  INT_TYPE parent_idx = node->parent;

  FLOAT_TYPE delta;
  if (MT_HAVE_SIGNIFICANT_ANCESTOR(node_idx))
  {
    delta = mt->img.data[parent_idx] -
      mt->img.data[mt_o->closest_significant_ancestors[node_idx]];
  }
  else
  {
    delta = mt->img.data[parent_idx];
  }

  if (max_normalized_distance >= 0)
  {
    FLOAT_TYPE rms = sqrt(mt_noise_variance(mt_o,
      node_idx, max_normalized_distance));

    FLOAT_TYPE distance = MT_DISTANCE(node_idx);

    if (distance / rms > max_normalized_distance)
    {
      delta = max_normalized_distance * rms - mt->img.data[parent_idx];
    }
  }

  return attr->power + delta * (2 * attr->volume + delta * node->area);
}