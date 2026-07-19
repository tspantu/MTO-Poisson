"""Script to generate synthetic images containing clusters of variable-sized sources."""
import numpy as np
import pandas as pd
import os
from astropy.io import fits

def generate_clustered_sources_simulations(num_images=2000, map_size=200):

    # Set output directory
    output_dir = "clustered_sources_dataset"
    os.makedirs(output_dir, exist_ok=True)

    # Base physical parameters
    base_sted_sigma = 1.0
    base_photons = 80.0 # For source brightness

    master_gt = []

    print(f"Generating {num_images} Clumped STED images for Phase II Significance Testing...")

    # Pre-calculate a spatial grid for fast 2D Gaussian rendering
    x_grid, y_grid = np.meshgrid(np.arange(map_size), np.arange(map_size))

    for i in range(num_images):
        # Variable Background Rate
        true_lambda = np.random.uniform(0.1, 5.0)
        # Fluctuate number of sources between 40 and 120
        num_sources = np.random.randint(40, 120)

        optical_signal = np.zeros((map_size, map_size))
        source_positions = []

        # Clustering Logic: Generate 3 to 8 random hotspots per image
        num_clusters = np.random.randint(3, 8)
        cluster_centers = [
            (np.random.randint(20, map_size - 20), np.random.randint(20, map_size - 20))
            for _ in range(num_clusters)
        ]

        for _ in range(num_sources):
            # 80% chance to spawn clumped tightly in a cluster, 20% chance to spawn randomly
            if np.random.rand() < 0.80:
                cx, cy = cluster_centers[np.random.randint(0, num_clusters)]
                # Scatter the source around the hotspot (standard deviation of 8 pixels)
                x = int(np.clip(np.random.normal(cx, 8.0), 5, map_size - 5))
                y = int(np.clip(np.random.normal(cy, 8.0), 5, map_size - 5))
            else:
                x = np.random.randint(5, map_size - 5)
                y = np.random.randint(5, map_size - 5)

            # Vary the physical size and intensity of the source
            sigma = np.random.uniform(base_sted_sigma, base_sted_sigma * 2.5)
            intensity = np.random.uniform(base_photons, base_photons * 2.0)

            # Physics & Optics: Draw the specific source directly onto the canvas
            source_profile = intensity * np.exp(-((x_grid - x)**2 + (y_grid - y)**2) / (2 * sigma**2))
            optical_signal += source_profile

            # Save exact ground truth for evaluation
            source_positions.append({
                "source_id": len(source_positions),
                "x": x, "y": y,
                "size_sigma": round(sigma, 3),
                "peak_intensity": round(intensity, 2)
            })

        # Add the true background noise to the total optical signal
        signal_with_background = optical_signal + true_lambda

        # Poisson Noise
        noisy_image = np.random.poisson(signal_with_background).astype(np.float64)

        # Save FITS file
        fits_filename = os.path.join(output_dir, f"image_{i}.fits")
        hdu = fits.PrimaryHDU(noisy_image)
        hdu.header['SIMULATR'] = 'Phase II Clustered Variable'
        hdu.header['BUNIT'] = 'Photons'
        hdu.writeto(fits_filename, overwrite=True)

        # Save Local Ground Truth CSV
        df_gt = pd.DataFrame(source_positions)
        csv_filename = os.path.join(output_dir, f"ground_truth_{i}.csv")
        df_gt.to_csv(csv_filename, index=False)

        # Log to Master for the Batch script
        master_gt.append({"image_id": i, "true_lambda": true_lambda, "true_sources": num_sources})

        if (i + 1) % 500 == 0:
            print(f"Generated {i + 1}/{num_images} images...")

    # Save Master Ground Truth
    pd.DataFrame(master_gt).to_csv(os.path.join(output_dir, "master_ground_truth.csv"), index=False)
    print(f"\nSuccess! Generated 2,000 highly crowded Phase II STED images in '{output_dir}/'.")

if __name__ == "__main__":
    generate_clustered_sources_simulations(num_images=2000)