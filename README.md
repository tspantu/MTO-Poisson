# MTO-Poisson

**MTO-Poisson** is a source-finding tool for extremely low photon-count images. It
detects sources, produces segmentation maps, and writes parameter tables, the same
job as the original Max-Tree Objects (MTO), but re-founded on pure Poisson
statistics so that it keeps working in the photon-starved regime where the
Gaussian assumptions of the original algorithm break down.

The original MTO models the background as Gaussian noise. That approximation is fine
for bright sky surveys, but it collapses at very low expected counts, where the noise is genuinely Poissonian and asymmetric. In
that regime the original background test rejects *every* pure-background tile and the
pipeline crashes. MTO-Poisson replaces the Gaussian statistical core with
Poisson-based equivalents so that the algorithm remains valid and accurate down
to fractions of a photon per pixel. It was developed and validated on synthetic
**Stimulated Emission Depletion (STED)** microscopy imagery, which offers a naturally
pure-Poisson, low-photon test environment.

This is a **work in progress**. Use at your own risk. Questions, bug reports, and
suggested features are welcome.

Poissonian adaptation by Tudor Daniel Spanțu (University of Groningen), for the
Bachelor's thesis *"Adapting Max-Tree Objects (MTO) to Extremely Low Photon Counts"*
(supervisors: dr. Michael H. F. Wilkinson, dr. Arya Babai).

Based on the Python implementation of MTO by Caroline Haigh [2]
(<https://github.com/CarolineHaigh/mtobjects>), which is in turn based on the
original C implementation by Paul Teeninga et al. [4].

--------------------------

## Changes Relative to the Original MTO

The framework keeps the original max-tree machinery (flooding, attribute filtering,
deblending, object identification) and adds a second, Poisson-exact statistical path
that runs alongside the Gaussian one. The pipeline **auto-selects** the branch based
on the image, but can be force selected through the `-gaussian_blur` command-line
argument..

| Stage | Original MTO (Gaussian) | MTO-Poisson                                                                    |
| --- | --- |--------------------------------------------------------------------------------|
| Flat-tile test | D'Agostino-Pearson K² normality test | **C-statistic (Cash) goodness-of-fit test**, Kaastra (2017) [3]                |
| Tile mean-equality test | Student t-test on tile halves | **Two-sample G-test** (exact Poisson log-likelihood ratio)                     |
| Smoothing | 3×3 pyramidal Gaussian blur (on) | **Disabled** — convolution destroys Poisson independence and 1-pixel structure |
| Node significance test | powerAlt / variance / area vs. α=1e-6 rejection polynomial | **Poisson Likelihood Ratio (PLR)** test statistic, Dolphin (2002) [1]          |
| Significance threshold | Fixed empirical polynomial in node area | **Monte-Carlo calibrated** TS_crit for a target false-positive rate            |

Both branches are compiled into the same C library and share the same
`mt_node_test_4` entry point, which dispatches internally on the `is_poisson`
parameter.

--------------------------

## Build Instructions

The program is written for Python 3.

Python dependencies — `pip install`:

- scikit-image
- astropy
- matplotlib
- Pillow
- SciPy
- numpy
- tifffile *(only needed to read raw `.tif`/`.tiff` STED frames; MTO auto-converts them to FITS)*

For the performance-evaluation scripts you additionally need:

- pandas
- seaborn

To (re)compile the C libraries:

```
./recompile.sh          # Linux
./recompile_mac.sh      # macOS (Homebrew GSL)
```

This produces the four shared objects in `mtolib/lib/` (`mt_objects.so`,
`maxtree.so`, and their `_double` variants). Because the library is loaded by the
relative path `mtolib/lib/mt_objects.so`, **run `mto.py` from the repository root.**

--------------------------

## Usage

To get help:

```
python3 mto.py -h
```

To run with default parameters (branch is auto-detected based on the image itself):

```
python3 mto.py path/to/image.fits
```

`.tif`/`.tiff` STED frames are accepted directly and auto-converted to FITS:

```
python3 mto.py path/to/sted_frame.tif
```

To force the **Poisson** pipeline on a low-photon image:

```
python3 mto.py path/to/image.fits -gaussian_blur false
```

To force the **Gaussian** pipeline:

```
python3 mto.py path/to/image.fits -gaussian_blur true
```

By default MTO writes a coloured segmentation map (`<name>_out.png`) and a parameter
table (`<name>_parameters.csv`) into an `out/` directory next to where you run it.
Use `-out` and `-par_out` to choose your own paths (`.fits` and `.png` are supported
for the map).

--------------------------

## Command-Line Arguments

**General (shared with the original MTO):**

| Argument | Description                                                                                                                          |
| --- |--------------------------------------------------------------------------------------------------------------------------------------|
| `-h`, `--help` | Show the help message and exit.                                                                                                      |
| `-out` | Location to save the segmentation map. Supports `.fits` and `.png`.                                                                  |
| `-par_out` | Location to save calculated parameters (`.csv`).                                                                                     |
| `-soft_bias` | Constant bias to subtract from the image. Default 0.                                                                                 |
| `-gain` | Detector gain in electrons/ADU (estimated by default; 1.0 for photon counting).                                                      |
| `-bg_mean` | Mean background (estimated by default). Required to be > 0 on the Poisson branch, since it is the null expectation E = area × bg_mean. |
| `-bg_variance` | Background variance (estimated by default; falls back to bg_mean for Poisson data, where Var = Mean).                                |
| `-alpha` | Significance level. **Gaussian branch only**, and must be `1e-6` (the rejection polynomial is calibrated for exactly this value).    |
| `-move_factor` | Higher values reduce the spread of large objects. Default 0.5.                       |
| `-min_distance` | Minimum brightness difference between distinct objects. Default 0.0.                                                                 |
| `-verbosity` | Verbosity level (0–2).                                                                                                               |

**Pipeline selection:**

| Argument | Description                                                                                                                                                                                                                                                              |
| --- |--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `-gaussian_blur` | `auto` (default; detect from the image), `true`/`1` (force Gaussian pipeline), or `false`/`0` (force Poisson pipeline). In `auto` mode, detection of negative pixels or a large background mean (> 50) select the Gaussian branch; otherwise the Poisson branch is used. |

**Poisson calibration** (used only when the Poisson pipeline is active). The original
rejection polynomial is a Monte-Carlo fit to the α=1e-6 quantile of a *Gaussian*
statistic on *smoothed* noise, so it is not a valid boundary for Poisson counts. The
Poisson threshold is instead re-derived at runtime by simulating pure-Poisson
background frames at the estimated rate:

| Argument | Description                                                                                                                                                                   |
| --- |-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `-poisson_target_fp` | Target number of false positives per image on pure background. Lower is stricter and produces less false positives, but increases the number of false negatives. Default 1.0. |
| `-poisson_cal_images` | Number of simulated background frames used for calibration. More is slower but more stable. Default 80.                                                                       |
| `-poisson_cal_seed` | RNG seed for the calibration, for reproducibility. Default 0.                                                                                                                 |
| `-poisson_p_crit` | Skip calibration and use this critical Test-Statistic value directly. Useful to reuse one calibration across a batch of same-size, same-background frames.                    |

--------------------------

## Codebase Overview

```
mto.py                    Entry point. Hybrid Poisson/Gaussian driver:
                          setup -> preprocess -> calibrate -> build max-tree
                          -> filter/deblend -> write map + parameters.

mtolib/
  main.py                 High-level orchestration (setup, max-tree building).
  io_mto.py               I/O and the argument parser. Adds TIFF->FITS conversion
                          for STED data and the -gaussian_blur / -poisson_* options.
  preprocessing.py        Background subtraction, branch selection, smoothing toggle.
                          Keeps smoothing OFF on the Poisson branch and handles the
                          photon-counting gain (gain = 1, Var = Mean).
  background.py           Poisson background estimation: the C-statistic
                          goodness-of-fit flatness test (cstat_test / test_normality)
                          and the two-sample G-test (test_mean_equality), plus tile
                          scanning and global background pooling. Gaussian fallbacks
                          are retained for background-subtracted / high-count data.
  poisson_calibration.py  Monte-Carlo calibration of the PLR threshold (TS_crit).
                          Reproduces the max-tree node-selection rule in NumPy,
                          simulates pure-Poisson frames, and picks the TS_crit that
                          yields the target false-positive rate.
  significance_tests.py   Python-side significance-test wrappers and Poisson helpers
                          (raw-count reconstruction, expected counts, exact p-value).
  tree_filtering.py       Loads the compiled C library, marshals parameters into the
                          MtParameters struct, and runs filtering/deblending.
  maxtree.py              Python wrapper around the C max-tree flooding.
  postprocessing.py       Segment relabelling, colouring, and parameter extraction.
  utils.py                Timing and validation helpers.
  _ctype_classes.py       ctypes mirrors of the C structs (incl. is_poisson and
                          poisson_p_crit fields).

  src/                    C sources.
    mt_node_test_4.c      Node significance test. Dispatches on is_poisson:
                          Poisson -> PLR test statistic vs. calibrated TS_crit;
                          Gaussian -> powerAlt / variance / area vs. the α=1e-6
                          polynomial.
    mt_objects.[c,h]      Object identification / deblending. mt_objects.h defines
                          the mt_parameters struct extended with is_poisson and
                          poisson_p_crit.
    maxtree.[c,h], mt_heap, mt_stack   Core max-tree flooding data structures.
  lib/                    Compiled .so libraries (float and double builds).

recompile.sh / recompile_mac.sh   Rebuild the C libraries.
```

### Explanation of the Poisson Pipeline

1. **Background estimation** (`background.py`). The image is tiled; each tile is
   accepted as background only if it passes both the C-statistic goodness-of-fit
   test (checking the counts are consistent with a flat Poisson rate) and the
   two-sample G-test on its halves (rejecting faint gradients). All accepted tiles
   are pooled into one array to maximise the sample size, and `bg_mean` / `bg_variance`
   are taken from that pool.
2. **Threshold calibration** (`poisson_calibration.py`). Because the PLR statistic
   has no usable closed-form threshold at very low counts, MTO simulates
   `poisson_cal_images` pure-Poisson frames at the estimated rate, clips them exactly
   as the real image is clipped, runs them through the same node-selection rule, and
   sets `TS_crit` to the value that produces `poisson_target_fp` false positives per
   frame on average.
3. **Node filtering** (`mt_node_test_4.c`). For each max-tree node, the raw photon
   count `O` is reconstructed and compared against the null expectation
   `E = area × bg_mean` via the PLR test statistic `TS = 2·(O·ln(O/E) − (O − E))`.
   Nodes with `TS > TS_crit` are kept.

--------------------------

## The `performance_evaluation/` Folder

This folder contains everything used to benchmark MTO-Poisson for the thesis: the
synthetic-image generators, the batch processing scripts, the evaluation/plotting scripts, and
the full set of generated datasets, raw outputs, and result charts. It reproduces the
three experimental phases described in the thesis:

- **Phase I** — validate the background estimator on pure-noise images.
- **Phase II** — evaluate the significance test in isolation, with the true
  background rate injected (so background error cannot contaminate the result).
- **Phase III** — evaluate the complete end-to-end pipeline, where the framework
  estimates the background itself.

```
performance_evaluation/
  image_generation_scripts/      Synthetic dataset generators.
  batch_processing_scripts/      Run MTO-Poisson over a whole dataset in parallel.
  data_evaluation_scripts/       Score the outputs and generate charts.
  synthetic_image_datasets/      The three generated datasets (FITS + ground truth).
  mto_poisson_outputs/           Raw segmentation maps and parameter tables per run.
  charts_mto_poisson_evaluation/ Final result charts per phase.
```

### `image_generation_scripts/`

All generators produce 2,000 images on a 200×200 grid, with the true background rate
λ drawn from U(0.1, 5.0) per image, and write a `master_ground_truth.csv`
(`image_id, true_lambda[, true_sources]`). Source generators also write a per-image
`ground_truth_<i>.csv` with exact source coordinates.

- `generate_poisson_background_dataset.py` — **Dataset 1**: pure Poisson background,
  no sources (Phase I).
- `generate_spread_sources_dataset.py` — **Dataset 2**: 40–120 sources per image,
  randomly spread, 80–120 peak photons, convolved with a σ=1.0 PSF (Phase II-A,
  III-A). Ground truth: `source_id, x, y, intensity`.
- `generate_clustered_sources_dataset.py` — **Dataset 3**: 40–120 sources, 80%
  concentrated into 3–8 hotspots (σ=8 px), variable source size (σ 1.0–2.5) and
  intensity (Phase II-B, III-B). Ground truth: `source_id, x, y, size_sigma, peak_intensity`.

### `batch_processing_scripts/`

Each script runs `mto.py` over the 2,000 images of a dataset in parallel
(`ProcessPoolExecutor`) with the flags for its phase, writing results into `out/`.
They expect the dataset in a sibling folder (`clustered_sources_dataset/`,
`spread_sources_dataset/`, or `poisson_background_dataset/`) and must be run from the repository root.

- `batch_process_background_test.py` — Phase I. Poisson pipeline, default calibration.
- `batch_process_significance_test.py` — Phase II. Injects the true λ per image via
  `-bg_mean`/`-bg_variance` to isolate the significance test, with
  `-poisson_target_fp 10.0` and `-poisson_cal_images 100`.
- `batch_process_full_framework_test.py` — Phase III. No injected background; the
  framework estimates λ itself.

### `data_evaluation_scripts/`

Match detections to ground truth (nearest-neighbour within a 3-pixel tolerance via a
KD-tree) and compute Precision, Recall, F1, localisation error, and background-error
statistics, then save the result charts as PDFs.

- `evaluate_background_estimator_data.py` — Phase I. Reads estimated λ from each
  parameter file's header and compares against the true λ (MAE, RMSE, bias, error vs.
  λ).
- `evaluate_significance_test_data.py` — Phase II. Precision/Recall/F1, per-λ
  breakdown, true-positive scatter, and localisation-error charts.
- `evaluate_full_framework_data.py` — Phase III. Combined background-accuracy and
  source detection charts for the full framework test.

### Datasets, Outputs, and Charts

- `synthetic_image_datasets/` holds the three generated datasets
  (`poisson_background_dataset/`, `spread_sources_dataset/`,
  `clustered_sources_dataset/`), each with 2,000 `image_<i>.fits` frames and their
  ground-truth CSVs.
- `mto_poisson_outputs/` holds the raw MTO-Poisson results for each phase/dataset
  (`image_<i>_out.png` segmentation maps and `image_<i>_parameters.csv` tables). Each
  parameter file begins with the estimated background mean and variance, followed by
  a per-object row: `ID, X, Y, A, B, theta, total_flux, mu_max, mu_median, mu_mean,
  R_fwhm, R_e, R10, R90`.
- `charts_mto_poisson_evaluation/` holds the final result charts for each phase.

### Reproducing a Phase

The batch and evaluation scripts read/write the dataset and `out/` folders by
relative name, so the intended workflow is to place the chosen dataset (and the
matching scripts) at the repository root, then run generate → batch → evaluate. For
example, for Phase II on spread sources:

```
python3 generate_spread_sources_dataset.py         # -> spread_sources_dataset/
python3 batch_process_significance_test.py          # -> out/
python3 evaluate_significance_test_data.py          # -> chart_*.pdf
```

--------------------------

## Project Status

The background estimator and PLR significance test are complete and validated. The
main known limitation is that the Poisson threshold is currently a single global
`TS_crit`, which causes fragmentation issues, raising the number of false positives. Planned work: an area-dependent
threshold curve (matching the original algorithm's approach), non-destructive
adaptive smoothing that preserves photon integrity, and validation on real STED and
X-ray astronomy data. See *Future Work* section of the thesis for details.

--------------------------

[1] [2] [3] [4] Citing:

```
@article{dolphin,
    author = {Dolphin, A. E.},
    title = {Numerical methods of star formation history measurement and applications to seven dwarf spheroidals},
    journal = {Monthly Notices of the Royal Astronomical Society},
    volume = {332},
    number = {1},
    pages = {91-108},
    year = {2002},
    month = {05},
    issn = {0035-8711},
    doi = {10.1046/j.1365-8711.2002.05271.x},
    url = {https://doi.org/10.1046/j.1365-8711.2002.05271.x},
    eprint = {https://academic.oup.com/mnras/article-pdf/332/1/91/2973384/332-1-91.pdf},
}

@article{comparisons_mto_caroline_haigh,
   title={{Optimising and Comparing Source-Extraction Tools Using Objective Segmentation Quality Criteria}},
   ISSN={1432-0746},
   url={http://dx.doi.org/10.1051/0004-6361/201936561},
   DOI={10.1051/0004-6361/201936561},
   journal={Astronomy \& Astrophysics},
   publisher={EDP Sciences},
   author={Haigh, Caroline and Chamba, Nushkia and Venhola, Aku and Peletier, Reynier and Doorenbos, Lars and Watkins, Matthew and Wilkinson, Michael H. F.},
   year={2021},
   month=jan
    }

@article{c_stat,
    author = {Kaastra, J. S.},
    title = {On the use of C-stat in testing models for X-ray spectra},
    journal = {Astronomy \& Astrophysics},
    year = {2017},
    month = {09},
    doi = {10.1051/0004-6361/201629319},
    url = {https://doi.org/10.1051/0004-6361/201629319}
}

@article{mto2016,
    author = {Teeninga, Paul and Moschini, Ugo and Trager, Scott and Wilkinson, Michael},
    year = {2016},
    month = {March},
    pages = {},
    title = {{Statistical Attribute Filtering to Detect Faint Extended Astronomical Sources}},
    volume = {1},
    journal = {Mathematical Morphology - Theory and Applications},
    doi = {10.1515/mathm-2016-0006}
    }
```