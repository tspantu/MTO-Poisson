import numpy as np
import pandas as pd
import os
from astropy.io import fits


def generate_pure_background_simulations(num_images=10000, map_size=200):
    """
    Generates synthetic pure Poisson background images.
    Varies the true lambda between 0.1 and 5.0 to test MTO's estimation accuracy.
    """
    output_dir = "simulated_pure_background"
    os.makedirs(output_dir, exist_ok=True)

    ground_truth_data = []

    print(f"Generating {num_images} pure background images...")

    for i in range(num_images):
        # Randomize the true background lambda for this image
        true_lambda = np.random.uniform(0.1, 5.0)

        # Generate Pure Poisson Noise (No sources)
        noisy_image = np.random.poisson(lam=true_lambda, size=(map_size, map_size)).astype(np.float64)

        # Save FITS file
        fits_filename = os.path.join(output_dir, f"image_{i}.fits")
        hdu = fits.PrimaryHDU(noisy_image)
        hdu.header['SIMULATR'] = 'Pure Poisson Background'
        hdu.header['TRUELAM'] = true_lambda
        hdu.writeto(fits_filename, overwrite=True)

        # Save Ground Truth row
        ground_truth_data.append({
            "image_id": i,
            "true_lambda": true_lambda
        })

        if (i + 1) % 1000 == 0:
            print(f"Generated {i + 1}/{num_images} images...")

    # Save Master Ground Truth CSV
    df_gt = pd.DataFrame(ground_truth_data)
    csv_filename = os.path.join(output_dir, "master_ground_truth.csv")
    df_gt.to_csv(csv_filename, index=False)

    print(f"\nSuccess! Generated {num_images} images and master ground truth in '{output_dir}/'.")


if __name__ == "__main__":
    generate_pure_background_simulations(num_images=2000, map_size=200)