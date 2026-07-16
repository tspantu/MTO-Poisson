import os
import sys
import subprocess
from concurrent.futures import ProcessPoolExecutor


def run_mto_on_image(image_index):
    """Runs MTO on a single image via command line."""
    input_file = f"simulated_pure_background/image_{image_index}.fits"

    # sys.executable guarantees it uses your correct Python environment!
    command = [
        sys.executable, "mto.py", input_file,
        "-gaussian_blur", "false",
        "-verbosity", "0"
    ]

    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return image_index


if __name__ == "__main__":
    num_images = 2000

    print(f"Starting MTO batch processing on {num_images} images...")
    print("This will use all available CPU cores. Please wait...")

    # Use all available CPU cores for maximum speed
    with ProcessPoolExecutor() as executor:
        results = executor.map(run_mto_on_image, range(num_images))

        for i, res in enumerate(results):
            if (i + 1) % 500 == 0:
                print(f"Processed {i + 1}/{num_images} images...")

    print("\nBatch processing complete!")