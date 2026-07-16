import os
import sys
import subprocess
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

# Load master ground truth to look up exact background rates
master_gt_path = "simulated_sig_test/master_ground_truth.csv"
if not os.path.exists(master_gt_path):
    raise FileNotFoundError("Run the generator script first!")

df_gt = pd.read_csv(master_gt_path)
lambda_dict = dict(zip(df_gt['image_id'], df_gt['true_lambda']))


def run_mto_isolated_sig_test(image_index):
    input_file = f"simulated_sig_test/image_{image_index}.fits"
    true_lambda = lambda_dict[image_index]

    # We force feed -bg_mean and -bg_variance to exactly true_lambda.
    # By omitting the -poisson_target_fp flag, MTO will automatically
    # run with its native default threshold of 1.0 FP per image.
    command = [
        sys.executable, "mto.py", input_file,
        "-gaussian_blur", "false",
        "-bg_mean", str(true_lambda),
        "-bg_variance", str(true_lambda),
        "-verbosity", "0"
    ]

    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return image_index


if __name__ == "__main__":
    num_images = 2000
    print(f"Starting Phase II Batch Processing on {num_images} images...")
    print("MTO is being force-fed exact background rates. Please wait...")

    with ProcessPoolExecutor() as executor:
        results = executor.map(run_mto_isolated_sig_test, range(num_images))
        for i, res in enumerate(results):
            if (i + 1) % 500 == 0:
                print(f"Processed {i + 1}/{num_images} images...")

    print("\nBatch processing complete! Results are in 'out/'.")