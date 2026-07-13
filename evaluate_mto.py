import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import cKDTree
import os

# Set plotting style for thesis-quality charts
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)


def evaluate_mto(num_images=10, base_photons=40, match_tolerance=3.0):
    """
    Comprehensive evaluation of MTO detection against ground truth.
    match_tolerance: max pixel distance to consider a detection a True Positive
    """
    results = []
    all_errors = []

    for i in range(num_images):
        gt_path = f"simulated_data/ground_truth_{i}.csv"
        mto_path = f"simulated_data/image_{i}_parameters.csv"

        if not os.path.exists(mto_path) or not os.path.exists(gt_path):
            print(f"Skipping image {i}: Missing GT or MTO output.")
            continue

        df_gt = pd.read_csv(gt_path)
        df_mto = pd.read_csv(mto_path)

        # Note: MTO outputs capital X, Y based on previous tests
        gt_coords = df_gt[['x', 'y']].values
        mto_coords = df_mto[['X', 'Y']].values if not df_mto.empty else np.array([])

        tp, fp, fn = 0, len(mto_coords), len(gt_coords)

        if len(gt_coords) > 0 and len(mto_coords) > 0:
            # KDTree to find nearest ground truth to each MTO detection
            tree = cKDTree(gt_coords)
            distances, indices = tree.query(mto_coords, distance_upper_bound=match_tolerance)

            # Filter matches within the pixel tolerance
            valid_matches = distances != float('inf')
            matched_distances = distances[valid_matches]

            # Count unique ground truth sources matched (prevents double-counting if MTO places 2 dots on 1 source)
            matched_gt_indices = np.unique(indices[valid_matches])

            tp = len(matched_gt_indices)  # True Positives: Real sources found
            fp = len(mto_coords) - tp  # False Positives: Hallucinated sources
            fn = len(gt_coords) - tp  # False Negatives: Missed sources

            all_errors.extend(matched_distances)

        # Calculate standard ML metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        results.append({
            "Image": i,
            "True_Sources": len(gt_coords),
            "Detected_Sources": len(mto_coords),
            "TP": tp, "FP": fp, "FN": fn,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1
        })

    df_results = pd.DataFrame(results)

    # =====================================================================
    # --- CHART GENERATION & FORMATTING ---
    # =====================================================================

    # Create a large 2x2 grid for the charts
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # ---------------------------------------------------------------------
    # EDIT YOUR THESIS TITLE HERE:
    # This is the overarching scientific title for the entire figure.
    # ---------------------------------------------------------------------
    thesis_title = (
        f"Quantitative Evaluation of MTO after Update\n"
        f"Dataset: N={num_images} Synthetic STED Images | Signal Intensity: {base_photons} Base Photons"
    )
    fig.suptitle(thesis_title, fontsize=18, fontweight='bold', y=0.96)

    # --- Chart 1: The Core Metrics (Precision, Recall, F1) ---
    axes[0, 0].plot(df_results['Image'], df_results['Precision'], marker='o',
                    label='Precision (Accuracy of Detections)')
    axes[0, 0].plot(df_results['Image'], df_results['Recall'], marker='s',
                    label='Recall (Percentage of Real Sources Found)')
    axes[0, 0].plot(df_results['Image'], df_results['F1_Score'], marker='^', linestyle='--', color='gray',
                    label='F1-Score (Combined Metric)')
    axes[0, 0].set_ylim(0, 1.1)
    axes[0, 0].set_xlabel("Image Index")
    axes[0, 0].set_ylabel("Score (0.0 to 1.0)")
    axes[0, 0].set_title("Detection Reliability Rates")
    axes[0, 0].legend(loc="lower right")

    # --- Chart 2: Absolute Counts (True Positives, False Positives, False Negatives) ---
    # We use grouped bars to show successes alongside errors
    bar_width = 0.25
    x_indexes = df_results['Image']

    axes[0, 1].bar(x_indexes - bar_width, df_results['TP'], width=bar_width, color='mediumseagreen',
                   label='True Positives (Correct)')
    axes[0, 1].bar(x_indexes, df_results['FP'], width=bar_width, color='salmon',
                   label='False Positives (Hallucinations)')
    axes[0, 1].bar(x_indexes + bar_width, df_results['FN'], width=bar_width, color='steelblue',
                   label='False Negatives (Missed)')

    axes[0, 1].set_xlabel("Image Index")
    axes[0, 1].set_ylabel("Count (Number of Sources)")
    axes[0, 1].set_title("Detection Breakdown per Image")
    axes[0, 1].set_xticks(x_indexes)
    axes[0, 1].legend()

    # --- Chart 3: Detection Count Accuracy ---
    axes[1, 0].scatter(df_results['True_Sources'], df_results['Detected_Sources'], color='indigo', s=50)
    max_val = max(df_results['True_Sources'].max(),
                  df_results['Detected_Sources'].max()) if not df_results.empty else 10
    axes[1, 0].plot([0, max_val + 5], [0, max_val + 5], 'r--', label='Ideal 1:1 Match')
    axes[1, 0].set_xlabel("Actual Light Sources in Image")
    axes[1, 0].set_ylabel("Total Sources Detected by MTO")
    axes[1, 0].set_title("Algorithm Counting Accuracy")
    axes[1, 0].legend()

    # --- Chart 4: Positional Accuracy (Astrometry) ---
    if all_errors:
        sns.histplot(all_errors, bins=15, kde=True, color='teal', ax=axes[1, 1])
        axes[1, 1].set_xlabel("Localization Error (pixels)")
        axes[1, 1].set_ylabel("Frequency (Number of Detections)")
        axes[1, 1].set_title("Positional Accuracy of Successfully Found Sources")

        # Add Mean and Median lines to the histogram for extra scientific rigor
        mean_err = np.mean(all_errors)
        median_err = np.median(all_errors)
        axes[1, 1].axvline(mean_err, color='red', linestyle='dashed', linewidth=1.5,
                           label=f'Mean Error: {mean_err:.2f} px')
        axes[1, 1].axvline(median_err, color='orange', linestyle='dotted', linewidth=2,
                           label=f'Median Error: {median_err:.2f} px')
        axes[1, 1].legend()
    else:
        axes[1, 1].text(0.5, 0.5, 'No successful detections to measure', ha='center', va='center')

    plt.tight_layout(rect=[0, 0, 1, 0.94])  # Leave room for the super title
    plt.savefig("mto_comprehensive_performance.png", dpi=300)  # Save high-res
    plt.show()

    # Print a scientific summary to the console
    print("MTO PERFORMANCE SUMMARY")
    print(f"Total Images Evaluated: {num_images}")
    print(f"Total Actual Sources: {df_results['True_Sources'].sum()}")
    print(f"Total Detected Sources: {df_results['Detected_Sources'].sum()}")
    print("-" * 55)
    print(f"Total True Positives: {df_results['TP'].sum()} (Correctly found)")
    print(f"Total False Positives: {df_results['FP'].sum()} (Hallucinations)")
    print(f"Total False Negatives: {df_results['FN'].sum()} (Completely missed)")
    print("-" * 55)
    print(f"Average Precision: {df_results['Precision'].mean():.3f} (Reliability)")
    print(f"Average Recall: {df_results['Recall'].mean():.3f} (Success rate)")
    print(f"Average F1-Score: {df_results['F1_Score'].mean():.3f}")
    if all_errors:
        print(f"Mean Positional Error: {np.mean(all_errors):.3f} pixels")


if __name__ == "__main__":
    # Ensure the 'base_photons' argument here matches what you used to generate the FITS images!
    evaluate_mto(num_images=10, base_photons=40, match_tolerance=3.0)