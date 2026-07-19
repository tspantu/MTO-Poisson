"""Script to generate synthetic images containing spread sources."""
import numpy as np
import pandas as pd
import os
from scipy.ndimage import gaussian_filter
from astropy.io import fits

def generate_spread_sources_simulations(num_images=2000, map_size=200):

    # Set output directory
    output_dir = "spread_sources_dataset"
    os.makedirs(output_dir, exist_ok=True)

    sted_sigma = 1.0
    base_photons = 80.0

    master_gt = []

    print(f"Generating {num_images} images for Phase II Significance Testing...")

    for i in range(num_images):
        true_lambda = np.random.uniform(0.1, 5.0)

        # Fluctuate number of sources between 40 and 120
        num_sources = np.random.randint(40, 120)
        datamap = np.zeros((map_size, map_size))
        source_positions = []

        for _ in range(num_sources):
            x = np.random.randint(5, map_size - 5)
            y = np.random.randint(5, map_size - 5)

            # Natural variance in brightness (80 to 120 photons)
            intensity = np.random.uniform(base_photons, base_photons * 1.5)
            datamap[y, x] += intensity
            source_positions.append({"source_id": len(source_positions), "x": x, "y": y, "intensity": intensity})

        # Physics & Optics (Convolution)
        blurred_signal = gaussian_filter(datamap, sigma=sted_sigma)
        signal_with_background = blurred_signal + true_lambda

        # Poisson Noise
        noisy_image = np.random.poisson(signal_with_background).astype(np.float64)

        # Save FITS
        fits_filename = os.path.join(output_dir, f"image_{i}.fits")
        hdu = fits.PrimaryHDU(noisy_image)
        hdu.header['SIMULATR'] = 'SigTest Variable Noise'
        hdu.writeto(fits_filename, overwrite=True)

        # Save Local Ground Truth
        df_gt = pd.DataFrame(source_positions)
        df_gt.to_csv(os.path.join(output_dir, f"ground_truth_{i}.csv"), index=False)

        master_gt.append({"image_id": i, "true_lambda": true_lambda, "true_sources": num_sources})

        if (i + 1) % 500 == 0:
            print(f"Generated {i + 1}/{num_images} images...")

    # Save Master Ground Truth
    pd.DataFrame(master_gt).to_csv(os.path.join(output_dir, "master_ground_truth.csv"), index=False)
    print(f"\nSuccess! Data saved to '{output_dir}/'.")


if __name__ == "__main__":
    generate_spread_sources_simulations(num_images=2000)