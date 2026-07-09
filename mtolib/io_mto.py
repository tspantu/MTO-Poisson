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
    else:
        return None


def prepare_output_path(filepath, default_dir="out"):
    """
    Ensures that the output directory exists. If no directory is specified in the
    filepath (meaning it would save to root), it prepends the default_dir ('out/').
    Creates the directory if it is the first time generating an image.
    """
    # Extract the directory part of the requested path
    directory = os.path.dirname(filepath)

    # If no directory is specified, default to the 'out' folder
    if not directory:
        directory = default_dir
        filepath = os.path.join(directory, filepath)

    # Create the folder if it doesn't exist yet
    if not os.path.exists(directory):
        os.makedirs(directory)

    return filepath


def read_fits_file(filename):
    """Open a .fits file.
       Return the first data frame as a numpy array.
    """

    # Open the file
    try:
        hdulist = fits.open(filename)
        img_data = None
        hdu_index = 0

        while img_data is None:
            # Extract image data from file and close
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

def convert_tif_to_fits(tif_filename, flip=True, verbosity=0):
    """ STED microscopes use .TIF/.TIFF images, which are not supported by MTO.
        This function converts a .TIFF image to a .FITS file, preserving raw pixel values.
        """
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

    data = img.astype(np.float64)          # raw counts preserved, no rescaling
    if flip:                               # FITS origin is bottom-left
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
    """Read the input image. If it is a .TIFF file, convert to .FITS first; if it is a .FITS file, read it directly."""
    extension = get_file_extension(p.filename)
    if extension is not None and extension.lower() in ('tif', 'tiff'):
        p.filename = convert_tif_to_fits(p.filename, verbosity=p.verbosity)
    return read_fits_file(p.filename)

def get_fits_header(filename):
    """Get the headers of the first frame of a .fits file"""
    try:
        # Open the file and read the header
        hdulist = fits.open(filename)
        header = hdulist[0].header
        hdulist.close()
        return header

    except IOError:
        print("Could not read file:", filename)
    except:
        print("Could not read header")
    finally:
        # Create an empty header if one could not be found
        header = fits.Header()

    return header


def write_fits_file(data, header=None, filename='out.fits'):
    """Create a new fits object from data and headers, and write to file."""
    # Create hdu objects
    primary_hdu = fits.PrimaryHDU(data[0])

    if header is not None:
        primary_hdu.header = header

    image_hdus = [fits.ImageHDU(d) for d in data[1:]]

    # Ignore clobber warning
    warnings.filterwarnings('ignore', category=AstropyDeprecationWarning, append=True)

    # Write to file
    hdulist = fits.HDUList([primary_hdu, *image_hdus])
    hdulist.writeto(filename, clobber=True)  # Clobber deprecated for astropy 1.3
    hdulist.close()


def generate_image(img, object_ids, p,
                   levelled=False):
    """Save an image in .png or .fits format.

    The 'levelled' parameter generates an extra fits dataframe where objects are shown at their
    detection level.
    """
    if p.verbosity:
        print("\n---Generating segmentation map---")

    # DYNAMIC FILENAME GENERATION
    if p.out is None:
        base_name = os.path.splitext(os.path.basename(p.filename))[0]
        p.out = base_name + "_out.png"

    # ROUTE TO FOLDER: Ensure the directory exists, move to 'out/' if in root
    p.out = prepare_output_path(p.out)

    extension = get_file_extension(p.out)

    data = [object_ids.reshape(img.shape)]

    if levelled:
        data.append(postprocessing.levelled_segments(img, object_ids))

    if extension == "fits":
        if p.filename is not None:
            # Get original header
            header = get_fits_header(p.filename)
            # Write to file
            write_fits_file(data, header=header, filename=p.out)
        else:
            write_fits_file(data, filename=p.out)

    else:
        output = postprocessing.colour_labels(object_ids)

        Image.fromarray(np.flipud(output)).save(p.out)

    if p.verbosity:
        print("Saved output to", p.out)


def generate_parameters(img, object_ids, sig_ancs, p):
    """Write detected object parameters into a csv file"""

    if p.verbosity:
        print("\n---Calculating parameters---")

    # DYNAMIC CSV GENERATION
    if p.par_out is None:
        base_name = os.path.splitext(os.path.basename(p.filename))[0]
        p.par_out = base_name + "_parameters.csv"

    # ROUTE TO FOLDER: Ensure the directory exists, move to 'out/' if in root
    p.par_out = prepare_output_path(p.par_out)

    object_ids = object_ids.ravel()

    # Mask NANs for parameter calculations
    img = np.ma.array(img, mask=np.isnan(img))

    # Open file and create a writer
    with open(p.par_out, 'w') as csvfile:
        param_writer = csv.writer(csvfile)

        param_writer.writerows(postprocessing.get_image_parameters(img, object_ids, sig_ancs, p))

    if p.verbosity:
        print("Saved parameters to", p.par_out)


# TODO move?
def make_parser():
    """Create an argument parser for MTObjects."""
    parser = argparse.ArgumentParser(description='Find objects in a fits file')
    parser.add_argument('filename', type=str, help='Location of input .fits file')

    # Defaults are None so the program knows to auto-generate and auto-route them
    parser.add_argument('-out', type=str, help='Location to save filtered image. '
                                               'Supports .fits and .png filenames', default=None)
    parser.add_argument('-par_out', type=str, help='Location to save output parameters (csv format).', default=None)

    parser.add_argument('-soft_bias', type=float, help='Constant to subtract', default=None)
    parser.add_argument('-gain', type=float, help='Gain in electrons per ADU', default=-1)
    parser.add_argument('-bg_mean', type=float, help='Mean background', default=None)
    parser.add_argument('-bg_variance', type=float, help='Background variance', default=-1)
    parser.add_argument('-alpha', type=utils.validate_decimal, help='significance level', default=1e-6)
    parser.add_argument('-move_factor', type=utils.validate_positive, help='Moves up the object marker', default=0.5)
    parser.add_argument('-min_distance', type=utils.validate_positive,
                         help='Minimum brightness distance between objects', default=0.0)
    parser.add_argument('-verbosity', type=int, help='Verbosity level (0-2)', choices=range(0, 3), default=0)

    return parser