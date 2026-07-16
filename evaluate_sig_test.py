import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import cKDTree
import os

sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)


def evaluate_mto(num_images=2000, match_tolerance=3.0):
    gt_dir = "simulated_sig_test"
    mto_dir = "out"  # MTO standard output directory

    master_gt_path = os.path.join(gt_dir, "master_ground_truth.csv")
    if not os.path.exists(master_gt_path):
        print("Master Ground Truth not found. Please run the generator script.")
        return

    df_master = pd.read_csv(master_gt_path)
    lambda_dict = dict(zip(df_master['image_id'], df_master['true_lambda']))

    results = []
    all_errors = []
    error_details = []

    print("Evaluating MTO detections against Ground Truths...")

    for i in range(num_images):
        gt_path = os.path.join(gt_dir, f"ground_truth_{i}.csv")
        mto_path = os.path.join(mto_dir, f"image_{i}_parameters.csv")

        if not os.path.exists(mto_path) or not os.path.exists(gt_path):
            continue

        df_gt = pd.read_csv(gt_path)

        # Robust reading for MTO output
        try:
            df_mto = pd.read_csv(mto_path)
        except pd.errors.EmptyDataError:
            df_mto = pd.DataFrame()

        gt_coords = df_gt[['x', 'y']].values
        # Handle case variations in MTO output headers (X vs x)
        if 'X' in df_mto.columns:
            mto_coords = df_mto[['X', 'Y']].values
        elif 'x' in df_mto.columns:
            mto_coords = df_mto[['x', 'y']].values
        else:
            mto_coords = np.array([])

        tp, fp, fn = 0, len(mto_coords), len(gt_coords)

        if len(gt_coords) > 0 and len(mto_coords) > 0:
            tree = cKDTree(gt_coords)
            distances, indices = tree.query(mto_coords, distance_upper_bound=match_tolerance)

            valid_matches = distances != float('inf')
            matched_distances = distances[valid_matches]
            matched_gt_indices = np.unique(indices[valid_matches])

            tp = len(matched_gt_indices)
            fp = len(mto_coords) - tp
            fn = len(gt_coords) - tp
            all_errors.extend(matched_distances)

            for dist in matched_distances:
                error_details.append({"Image": i, "Error": dist})

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        results.append({
            "Image": i,
            "True_Lambda": lambda_dict.get(i, 0),
            "True_Sources": len(gt_coords),
            "Detected_Sources": len(mto_coords),
            "TP": tp, "FP": fp, "FN": fn,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1
        })

    df_results = pd.DataFrame(results)

    print("\nGenerating Thesis PDF Charts...")

    # --- CHART 1: Metrics vs Lambda (The requested addition) ---
    plt.figure(figsize=(9, 7))
    sns.scatterplot(data=df_results, x='True_Lambda', y='Recall', color='steelblue', alpha=0.5,
                    label='Recall (Sensitivity)')
    sns.scatterplot(data=df_results, x='True_Lambda', y='Precision', color='mediumseagreen', alpha=0.5,
                    label='Precision (Accuracy)')

    # Trendlines
    z_rec = np.polyfit(df_results['True_Lambda'], df_results['Recall'], 1)
    z_prec = np.polyfit(df_results['True_Lambda'], df_results['Precision'], 1)
    plt.plot(df_results['True_Lambda'], np.poly1d(z_rec)(df_results['True_Lambda']), color="navy", linestyle="--",
             linewidth=2)
    plt.plot(df_results['True_Lambda'], np.poly1d(z_prec)(df_results['True_Lambda']), color="darkgreen", linestyle="--",
             linewidth=2)

    plt.title("Detection Robustness across Poisson Background Regimes")
    plt.xlabel(r"True Background Rate ($\lambda$)")
    plt.ylabel("Score (0.0 to 1.0)")
    plt.ylim(-0.05, 1.05)
    plt.legend(loc='lower left')
    plt.savefig("chart_1_robustness_vs_lambda.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # --- CHART 2: Overall Detection Reliability Distribution ---
    # Adapts the "Line chart per image" to an aggregate distribution violin plot
    plt.figure(figsize=(8, 6))
    sns.violinplot(data=df_results[['Precision', 'Recall', 'F1_Score']], palette="Set2", inner="quartile")
    plt.ylim(0, 1.1)
    plt.ylabel("Score (0.0 to 1.0)")
    plt.title("Overall Detection Reliability Distribution")
    plt.savefig("chart_2_metrics_distribution.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # --- CHART 3: Algorithm Total Counting Accuracy ---
    axis_limit = max(df_results['True_Sources'].max(), df_results['Detected_Sources'].max()) + 5
    plt.figure(figsize=(8, 8))
    plt.scatter(df_results['True_Sources'], df_results['Detected_Sources'], color='darkred', alpha=0.6, s=30)
    plt.plot([0, axis_limit], [0, axis_limit], 'k--', label='Ideal 1:1 Match')
    plt.xlim(0, axis_limit)
    plt.ylim(0, axis_limit)
    plt.xlabel("Actual Sources in Image")
    plt.ylabel("Total Detections (Including False Positives)")
    plt.title("Algorithm Total Counting Accuracy")
    plt.legend()
    plt.savefig("chart_3_total_counting.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # --- CHART 4: Algorithm True Positive Accuracy ---
    plt.figure(figsize=(8, 8))
    plt.scatter(df_results['True_Sources'], df_results['TP'], color='indigo', alpha=0.6, s=30)
    plt.plot([0, axis_limit], [0, axis_limit], 'k--', label='100% Recall Boundary')
    plt.xlim(0, axis_limit)
    plt.ylim(0, axis_limit)
    plt.xlabel("Actual Sources in Image")
    plt.ylabel("Correctly Detected Sources (TP)")
    plt.title("Algorithm True Positive Accuracy")
    plt.legend()
    plt.savefig("chart_4_true_positives.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # --- CHART 5: Positional Accuracy Histogram ---
    plt.figure(figsize=(9, 7))
    if all_errors:
        sns.histplot(all_errors, bins=25, kde=True, color='teal', alpha=0.5)
        mean_err = np.mean(all_errors)
        median_err = np.median(all_errors)
        plt.axvline(mean_err, color='red', linestyle='dashed', linewidth=2, label=f'Mean Error: {mean_err:.2f} px')
        plt.axvline(median_err, color='orange', linestyle='dotted', linewidth=2,
                    label=f'Median Error: {median_err:.2f} px')
        plt.xlabel("Localization Error (pixels)")
        plt.ylabel("Frequency")
        plt.title("Positional Accuracy of Detected Sources")
        plt.legend()
    plt.savefig("chart_5_localization_error.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # --- CHART 6: Astrometric Stability vs Lambda ---
    # Adapts the unreadable boxplots into a highly useful scatter mapping error correlation to noise
    if error_details:
        df_errs = pd.DataFrame(error_details)
        img_errs = df_errs.groupby('Image')['Error'].mean().reset_index()
        img_errs = img_errs.merge(df_results[['Image', 'True_Lambda']], on='Image')

        plt.figure(figsize=(9, 7))
        sns.scatterplot(data=img_errs, x='True_Lambda', y='Error', color='coral', alpha=0.6)

        # Trendline to see if higher noise pushes detections off-center
        z_err = np.polyfit(img_errs['True_Lambda'], img_errs['Error'], 1)
        plt.plot(img_errs['True_Lambda'], np.poly1d(z_err)(img_errs['True_Lambda']), "r--", linewidth=2)

        plt.xlabel(r"True Background Rate ($\lambda$)")
        plt.ylabel("Mean Localization Error (pixels)")
        plt.title("Astrometric Stability vs Background Noise")
        plt.savefig("chart_6_stability_vs_lambda.pdf", format='pdf', bbox_inches='tight')
        plt.close()

    # Console Summary
    print("\n--- PHASE II ISOLATED SIGNIFICANCE TEST SUMMARY ---")
    print(f"Total Images Evaluated: {num_images}")
    print(f"Average Precision: {df_results['Precision'].mean():.4f}")
    print(f"Average Recall:    {df_results['Recall'].mean():.4f}")
    print(f"Average F1-Score:  {df_results['F1_Score'].mean():.4f}")
    print(f"Total True Positives:  {df_results['TP'].sum()}")
    print(f"Total False Positives: {df_results['FP'].sum()}")
    print(f"Total Missed Sources:  {df_results['FN'].sum()}")
    if all_errors:
        print(f"Mean Localization Error: {np.mean(all_errors):.3f} pixels")


if __name__ == "__main__":
    evaluate_mto(num_images=2000, match_tolerance=3.0)