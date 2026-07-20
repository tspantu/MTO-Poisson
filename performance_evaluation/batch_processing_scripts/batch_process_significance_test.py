"""Run MTO Poisson in batch on a given dataset for isolated significance test performance evaluation."""
import os
import sys
import subprocess
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

# To isolate the significance test, we must inject the true lambda values for each image when running MTO
# Load master ground truth from the dataset, which contains the true lambda values
# Set the correct input file paths
master_gt_path = "clustered_sources_dataset/master_ground_truth.csv"
if not os.path.exists(master_gt_path):
    raise FileNotFoundError("Run the generator script first!")

df_gt = pd.read_csv(master_gt_path)
lambda_dict = dict(zip(df_gt['image_id'], df_gt['true_lambda']))

def run_mto_isolated_sig_test(image_index):

    # Set the correct input file paths
    input_file = f"clustered_sources_dataset/image_{image_index}.fits"
    true_lambda = lambda_dict[image_index]

    # Set the runtime parameters
    command = [
        sys.executable, "mto.py", input_file,
        "-gaussian_blur", "false",
        "-bg_mean", str(true_lambda), # Inject the true lambda value as the background mean
        "-bg_variance", str(true_lambda), # Inject the true lambda value as the background variance
        "-poisson_target_fp", "10.0",
        "-poisson_cal_images", "100",
        "-verbosity", "0",
        "-move_factor", "2.0"
    ]

    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return image_index

if __name__ == "__main__":
    # Set the number of images to process
    num_images = 2000
    print(f"Starting Batch Processing on {num_images} images for isolated significance test performance evaluation...")

    with ProcessPoolExecutor() as executor:
        results = executor.map(run_mto_isolated_sig_test, range(num_images))
        for i, res in enumerate(results):
            if (i + 1) % 250 == 0:
                print(f"Processed {i + 1}/{num_images} images...")

    print("\nBatch processing complete! Parameters and segmentation maps are located in 'out/'.")