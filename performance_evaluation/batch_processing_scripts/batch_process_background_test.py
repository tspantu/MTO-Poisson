"""Run MTO Poisson in batch on a given dataset for isolated significance test performance evaluation."""
import sys
import subprocess
from concurrent.futures import ProcessPoolExecutor


def run_mto_background_test(image_index):
    # Set the input file paths
    input_file = f"poisson_background_dataset/image_{image_index}.fits"

    # Set the runtime parameters
    command = [
        sys.executable, "mto.py", input_file,
        "-gaussian_blur", "false",
        "-verbosity", "0"
    ]

    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return image_index


if __name__ == "__main__":
    # Set the number of images to process
    num_images = 2000

    print(f"Starting Batch Processing on {num_images} images for isolated background estimator performance evaluation...")

    with ProcessPoolExecutor() as executor:
        results = executor.map(run_mto_background_test, range(num_images))
        for i, res in enumerate(results):
            if (i + 1) % 250 == 0:
                print(f"Processed {i + 1}/{num_images} images...")

    print("\nBatch processing complete! Parameters and segmentation maps are located in 'out/'.")