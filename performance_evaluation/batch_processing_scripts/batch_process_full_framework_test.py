"""Run MTO Poisson in batch on a given dataset for full system performance evaluation."""
import sys
import subprocess
from concurrent.futures import ProcessPoolExecutor

def run_mto_full_framework(image_index):
    # Set the correct input file paths before running
    input_file = f"clustered_sources_dataset/image_{image_index}.fits"

    # Set the runtime parameters
    command = [
        sys.executable, "mto.py", input_file,
        "-gaussian_blur", "false",
        "-poisson_target_fp", "10.0",
        "-poisson_cal_images", "100",
        "-verbosity", "0"
    ]

    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return image_index

if __name__ == "__main__":
    # Set the number of images to process
    num_images = 2000

    print(f"Starting Batch Processing on {num_images} images for full system performance evaluation...")

    with ProcessPoolExecutor() as executor:
        results = executor.map(run_mto_full_framework, range(num_images))
        for i, res in enumerate(results):
            if (i + 1) % 250 == 0:
                print(f"Processed {i + 1}/{num_images} images...")

    print("\nBatch processing complete! Parameters and segmentation maps are located in 'out/'.")