import numpy as np
import pandas as pd
import os
from scipy.ndimage import gaussian_filter
from astropy.io import fits


def generate_native_sted_simulations(num_images=10, map_size=200, max_sources=30):
    """
    Generates synthetic high-resolution STED images.
    Uses tuned physical parameters to make sources more distinct from noise to test MTO's ability to detect them.
    """
    output_dir = "simulated_data"
    os.makedirs(output_dir, exist_ok=True)

    # Tuned parameters for easier detection
    sted_sigma = 1.0  # Sharp STED profile (1.0 to 1.2 is realistic for STED)
    base_photons = 40.0  # Stronger signal so true sources stand out more
    background_photons = 1.5  # Constant ambient camera noise

    for i in range(num_images):
        print(f"Generating high-res FITS image {i + 1}/{num_images}...")

        # 1. Create Ground Truth
        datamap = np.zeros((map_size, map_size))

        # Randomize how many sources appear (scaled up slightly for the larger map)
        num_sources = np.random.randint(10, max_sources)

        source_positions = []
        for _ in range(num_sources):
            # Keep away from the extreme edges
            x = np.random.randint(5, map_size - 5)
            y = np.random.randint(5, map_size - 5)

            # Add some natural variation to the brightness of each source
            intensity = np.random.uniform(base_photons, base_photons * 2)
            datamap[y, x] += intensity
            source_positions.append({"source_id": len(source_positions), "x": x, "y": y})

        # 2. Physics & Optics (Convolution)
        blurred_signal = gaussian_filter(datamap, sigma=sted_sigma)
        signal_with_background = blurred_signal + background_photons

        # 3. Poisson Noise (Quantum detector simulation)
        noisy_image = np.random.poisson(signal_with_background).astype(np.float32)

        # 4. Save FITS file
        fits_filename = os.path.join(output_dir, f"image_{i}.fits")
        hdu = fits.PrimaryHDU(noisy_image)
        hdu.header['SIMULATR'] = 'SciPy STED Tuned'
        hdu.header['PSFSIGMA'] = sted_sigma
        hdu.header['BUNIT'] = 'Photons'
        hdu.writeto(fits_filename, overwrite=True)

        # 5. Save Ground Truth CSV
        df_gt = pd.DataFrame(source_positions)
        csv_filename = os.path.join(output_dir, f"ground_truth_{i}.csv")
        df_gt.to_csv(csv_filename, index=False)

    print(f"\nSuccess! Generated {num_images} high-resolution ({map_size}x{map_size}) FITS images in '{output_dir}/'.")


if __name__ == "__main__":
    generate_native_sted_simulations(num_images=10, map_size=100, max_sources=30)