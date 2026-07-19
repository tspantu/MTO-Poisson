"""Input/output functions."""

from astropy.io import fits
import sys
import numpy as np
import argparse
from . import utils, postprocessing
from PIL import Image
import csv
import os
import warnings
from astropy.utils.exceptions import AstropyDeprecationWarning


def get_file_extension(filename):
    """Get the extension part of a given filename."""
    if "." in filename:
        return filename.split(".")[-1]
    return None

# Added option to automatically create output directory and save images to it
def prepare_output_path(filepath, default_dir="out"):
    """Ensure the output directory exists.

    If no directory is specified in the filepath (meaning it would save to the
    working directory root), prepend default_dir ('out/'). Creates the directory
    on first use.
    """
    directory = os.path.dirname(filepath)

    if not directory:
        directory = default_dir
        filepath = os.path.join(directory, filepath)

    if not os.path.exists(directory):
        os.makedirs(directory)

    return filepath


def read_fits_file(filename):
    """Open a .fits file. Return the first data frame as a numpy array."""
    try:
        hdulist = fits.open(filename)
        img_data = None
        hdu_index = 0

        while img_data is None:
            try:
                img_data = hdulist[hdu_index].data
                hdu_index += 1
            except IndexError:
                print("Could not find image data in file.")
                hdulist.close()
                sys.exit(1)

        hdulist.close()

        if img_data.dtype != np.double:
            img_data = img_data.astype(np.float64)

        return img_data

    except IOError:
        print("Could not read file:", filename)
        sys.exit(1)


# Added converter from .tif to .fits to support data from STED microscopes
def convert_tif_to_fits(tif_filename, flip=True, verbosity=0):
    """Converter from .tif to .fits format. Flips the image vertically by default."""
    try:
        import tifffile
    except ImportError:
        print("Reading TIFF input requires the 'tifffile' package.")
        print("Install it with:  pip install tifffile")
        sys.exit(1)

    img = np.squeeze(tifffile.imread(tif_filename))

    if img.ndim != 2:
        print("Expected a 2D image, but got shape", img.shape)
        sys.exit(1)

    data = img.astype(np.float64)
    if flip:
        data = np.flipud(data)

    fits_filename = os.path.splitext(tif_filename)[0] + ".fits"
    hdu = fits.PrimaryHDU(data)
    hdu.header['ORIGIN'] = 'MTO tif-to-fits auto-convert'
    hdu.header['SRCFILE'] = os.path.basename(tif_filename)[:60]
    hdu.writeto(fits_filename, overwrite=True)

    if verbosity:
        print("Converted .TIFF input file to .FITS:", fits_filename)
    return fits_filename


def read_input_image(p):
    """Read the input image."""
    extension = get_file_extension(p.filename)
    if extension is not None and extension.lower() in ('tif', 'tiff'):
        p.filename = convert_tif_to_fits(p.filename, verbosity=p.verbosity)
    return read_fits_file(p.filename)


def get_fits_header(filename):
    """Get the headers of the first frame of a .fits file."""
    try:
        hdulist = fits.open(filename)
        header = hdulist[0].header
        hdulist.close()
        return header
    except IOError:
        print("Could not read file:", filename)
    except Exception:
        print("Could not read header")
    return fits.Header()


def write_fits_file(data, header=None, filename='out.fits'):
    """Create a new fits object from data and headers, and write to file."""
    primary_hdu = fits.PrimaryHDU(data[0])

    if header is not None:
        primary_hdu.header = header

    image_hdus = [fits.ImageHDU(d) for d in data[1:]]

    warnings.filterwarnings('ignore', category=AstropyDeprecationWarning, append=True)

    hdulist = fits.HDUList([primary_hdu, *image_hdus])
    try:
        hdulist.writeto(filename, overwrite=True)
    except TypeError:
        # Very old astropy
        hdulist.writeto(filename, clobber=True)
    hdulist.close()


def generate_image(img, object_ids, p, levelled=False):
    """Save an image in .png or .fits format."""
    if p.verbosity:
        print("\n---Generating segmentation map---")

    if p.out is None:
        base_name = os.path.splitext(os.path.basename(p.filename))[0]
        p.out = base_name + "_out.png"

    p.out = prepare_output_path(p.out)
    extension = get_file_extension(p.out)
    data = [object_ids.reshape(img.shape)]

    if levelled:
        data.append(postprocessing.levelled_segments(img, object_ids))

    if extension == "fits":
        if p.filename is not None:
            header = get_fits_header(p.filename)
            write_fits_file(data, header=header, filename=p.out)
        else:
            write_fits_file(data, filename=p.out)
    else:
        output = postprocessing.colour_labels(object_ids)
        Image.fromarray(np.flipud(output)).save(p.out)

    if p.verbosity:
        print("Saved output to", p.out)


def generate_parameters(img, object_ids, sig_ancs, p):
    """Write detected object parameters into a csv file."""
    if p.verbosity:
        print("\n---Calculating parameters---")

    if p.par_out is None:
        base_name = os.path.splitext(os.path.basename(p.filename))[0]
        p.par_out = base_name + "_parameters.csv"

    p.par_out = prepare_output_path(p.par_out)
    object_ids = object_ids.ravel()
    img = np.ma.array(img, mask=np.isnan(img))

    with open(p.par_out, 'w', newline='') as csvfile:
        param_writer = csv.writer(csvfile)

        param_writer.writerow(['# Global Background Mean', p.bg_mean])
        param_writer.writerow(['# Global Background Variance', p.bg_variance])

        param_writer.writerows(postprocessing.get_image_parameters(img, object_ids, sig_ancs, p))

    if p.verbosity:
        print("Saved parameters to", p.par_out)

# Added option for turning off Gaussian blur as it hinders detection in low photon count environments
def parse_gaussian_blur(value):
    """Safely parse the user's string input into a boolean or 'auto'."""
    val_lower = str(value).strip().lower()

    if val_lower in ('auto', 'a'):
        return 'auto'
    if val_lower in ('true', 't', 'yes', 'y', '1'):
        return True
    if val_lower in ('false', 'f', 'no', 'n', '0'):
        return False

    raise argparse.ArgumentTypeError(
        "Invalid value: '{}'. Expected 'auto', 'true' (1), or 'false' (0).".format(value))


def parse_unit_interval(value):
    """A probability strictly inside (0, 1)."""
    v = float(value)
    if not (0.0 < v < 1.0):
        raise argparse.ArgumentTypeError(
            "Expected a value strictly between 0 and 1, got {}".format(value))
    return v


def make_parser():
    """Create an argument parser for MTObjects."""
    parser = argparse.ArgumentParser(description='Find objects in a fits file')
    parser.add_argument('filename', type=str, help='Location of input .fits file')

    parser.add_argument('-out', type=str, help='Location to save filtered image.', default=None)
    parser.add_argument('-par_out', type=str, help='Location to save output parameters.', default=None)

    parser.add_argument('-gaussian_blur', type=parse_gaussian_blur,
                        help="Apply Gaussian blur. 'auto' (detect from image), "
                             "'true'/'1' (force on, Gaussian pipeline), "
                             "'false'/'0' (force off, Poisson pipeline).",
                        default='auto')

    parser.add_argument('-soft_bias', type=float, help='Constant to subtract', default=None)
    parser.add_argument('-gain', type=float, help='Gain in electrons per ADU', default=-1)
    parser.add_argument('-bg_mean', type=float, help='Mean background', default=None)
    parser.add_argument('-bg_variance', type=float, help='Background variance', default=-1)
    parser.add_argument('-alpha', type=utils.validate_decimal,
                        help='Significance level (Gaussian branch only)', default=1e-6)
    parser.add_argument('-move_factor', type=utils.validate_positive,
                        help='Moves up the object marker. Use 0 while diagnosing detections.',
                        default=0.5)
    parser.add_argument('-min_distance', type=utils.validate_positive,
                        help='Minimum brightness distance between objects', default=0.0)
    parser.add_argument('-verbosity', type=int, help='Verbosity level (0-2)',
                        choices=range(0, 3), default=0)

    # Poisson (STED) significance calibration
    poisson = parser.add_argument_group(
        'Poisson calibration',
        'Used only when the Poisson pipeline is active (gaussian_blur off). '
        'MTO\'s built-in rejection polynomial is a Monte-Carlo fit to a Gaussian '
        'statistic on smoothed noise and is not valid for photon counts, so the '
        'threshold is re-derived by simulating pure-Poisson background frames.')

    poisson.add_argument('-poisson_target_fp', type=float, default=1.0,
                         help='Target number of false positives per image on pure '
                              'background. Lower is stricter. Default 1.0.')
    poisson.add_argument('-poisson_cal_images', type=int, default=80,
                         help='Number of simulated background frames used for '
                              'calibration. More is slower but more stable. Default 80.')
    poisson.add_argument('-poisson_cal_seed', type=int, default=0,
                         help='RNG seed for the calibration, for reproducibility.')
    poisson.add_argument('-poisson_p_crit', type=parse_unit_interval, default=None,
                         help='Skip calibration and use this critical p-value directly. '
                              'Useful to reuse one calibration across a batch of frames '
                              'with the same size and background rate.')

    return parser