import numpy as np
import pandas as pd
import os
from astropy.io import fits

def generate_native_sted_simulations(num_images=10, map_size=200, max_sources=120):
    """
    Generates synthetic high-resolution STED images with clustered distributions
    and variable-sized sources to stress-test MTO crowding and size limits.
    """
    output_dir = "simulated_data_clumped_variable"
    os.makedirs(output_dir, exist_ok=True)

    # Base physical parameters
    base_sted_sigma = 1.0  # The tightest possible source (ideal STED)
    base_photons = 40.0  # Base signal strength
    background_photons = 1.5  # Constant ambient camera noise

    # Pre-calculate a spatial grid for fast 2D Gaussian rendering
    x_grid, y_grid = np.meshgrid(np.arange(map_size), np.arange(map_size))

    for i in range(num_images):
        print(f"Generating clustered, variable-size FITS image {i + 1}/{num_images}...")

        # 1. Create the Optical Canvas (Replaces the raw datamap)
        optical_signal = np.zeros((map_size, map_size))
        num_sources = np.random.randint(40, max_sources)

        # Generate 3 to 8 random "hotspots" where sources will clump together
        num_clusters = np.random.randint(3, 8)
        cluster_centers = [
            (np.random.randint(20, map_size - 20), np.random.randint(20, map_size - 20))
            for _ in range(num_clusters)
        ]

        source_positions = []
        for _ in range(num_sources):
            # 80% chance to spawn clumped in a cluster, 20% chance to spawn randomly
            if np.random.rand() < 0.80:
                cx, cy = cluster_centers[np.random.randint(0, num_clusters)]
                # Scatter the source around the hotspot (standard deviation of 8 pixels)
                x = int(np.clip(np.random.normal(cx, 8.0), 5, map_size - 5))
                y = int(np.clip(np.random.normal(cy, 8.0), 5, map_size - 5))
            else:
                x = np.random.randint(5, map_size - 5)
                y = np.random.randint(5, map_size - 5)

            # Vary the physical size of the source (from standard 1.0 up to 2.5x larger)
            sigma = np.random.uniform(base_sted_sigma, base_sted_sigma * 2.5)
            intensity = np.random.uniform(base_photons, base_photons * 2)

            # 2. Physics & Optics: Draw the specific source directly onto the canvas
            source_profile = intensity * np.exp(-((x_grid - x)**2 + (y_grid - y)**2) / (2 * sigma**2))
            optical_signal += source_profile

            # Save exact characteristics for analysis
            source_positions.append({
                "source_id": len(source_positions),
                "x": x, "y": y,
                "size_sigma": round(sigma, 3),
                "peak_intensity": round(intensity, 2)
            })

        # Add background noise to the total optical signal
        signal_with_background = optical_signal + background_photons

        # 3. Poisson Noise (Quantum detector simulation)
        noisy_image = np.random.poisson(signal_with_background).astype(np.float32)

        # 4. Save FITS file
        fits_filename = os.path.join(output_dir, f"image_{i}.fits")
        hdu = fits.PrimaryHDU(noisy_image)
        hdu.header['SIMULATR'] = 'SciPy STED Clustered Variable'
        hdu.header['BUNIT'] = 'Photons'
        hdu.writeto(fits_filename, overwrite=True)

        # 5. Save Ground Truth CSV
        df_gt = pd.DataFrame(source_positions)
        csv_filename = os.path.join(output_dir, f"ground_truth_{i}.csv")
        df_gt.to_csv(csv_filename, index=False)

    print(f"\nSuccess! Generated {num_images} high-resolution ({map_size}x{map_size}) FITS images in '{output_dir}/'.")


if __name__ == "__main__":
    generate_native_sted_simulations(num_images=10, map_size=200, max_sources=120)