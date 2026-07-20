"""Script to evaluate the MTO detections against the ground truth for isolated significance test performance."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import cKDTree
import os

sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)

def evaluate_significance_test(num_images=2000, match_tolerance=3.0):
    # Set directories for ground truth and MTO output
    gt_dir = "clustered_sources_dataset"
    mto_dir = "out"

    master_gt_path = os.path.join(gt_dir, "master_ground_truth.csv")
    if not os.path.exists(master_gt_path):
        print("Master Ground Truth not found. Please run the generator script.")
        return

    df_master = pd.read_csv(master_gt_path)
    lambda_dict = dict(zip(df_master['image_id'], df_master['true_lambda']))

    results = []
    all_errors = []

    print("Evaluating MTO detections against Ground Truths...")

    for i in range(num_images):
        gt_path = os.path.join(gt_dir, f"ground_truth_{i}.csv")
        mto_path = os.path.join(mto_dir, f"image_{i}_parameters.csv")

        if not os.path.exists(mto_path) or not os.path.exists(gt_path):
            continue

        df_gt = pd.read_csv(gt_path)
        try:
            df_mto = pd.read_csv(mto_path, skiprows=2)
        except pd.errors.EmptyDataError:
            df_mto = pd.DataFrame()

        gt_coords = df_gt[['x', 'y']].values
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

        # Calculate metrics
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

    # Calculate Totals
    total_actual = df_results['True_Sources'].sum()
    total_tp = df_results['TP'].sum()
    total_fp = df_results['FP'].sum()
    total_fn = df_results['FN'].sum()

    # Calculate Means per image
    avg_actual = total_actual / num_images
    avg_tp = total_tp / num_images
    avg_fp = total_fp / num_images
    avg_fn = total_fn / num_images

    global_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    global_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    global_f1 = 2 * (global_precision * global_recall) / (global_precision + global_recall) if (global_precision + global_recall) > 0 else 0

    print("Generating PDF Charts...")

    # Chart 1: Text-Based Evaluation Summary
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.axis('off')
    summary_text = (
        "POISSON-MTO SIGNIFICANCE TEST EVALUATION\n"
        "========================================\n\n"
        f"Total Images Evaluated: {num_images:,}\n"
        f"Total True Sources: {total_actual:,} (Average: {avg_actual:.1f} per image)\n\n"
        "METRIC DEFINITIONS & RESULTS:\n"
        "----------------------------------------\n"
        "1. True Positives (TP): Real sources correctly detected.\n"
        f"   Result: {total_tp:,} total (Average: {avg_tp:.1f} per image)\n\n"
        "2. False Positives (FP): Background noise hallucinated as sources.\n"
        f"   Result: {total_fp:,} total (Average: {avg_fp:.1f} per image)\n\n"
        "3. False Negatives (FN): Real sources missed by the algorithm.\n"
        f"   Result: {total_fn:,} total (Average: {avg_fn:.1f} per image)\n\n"
        "4. Precision: The proportion of algorithmic detections that\n"
        "   correspond to true sources.\n"
        f"   Result: {global_precision:.2%} (Calculation: TP / (TP + FP))\n\n"
        "5. Recall: The proportion of true sources that\n"
        "   were successfully detected by the algorithm.\n"
        f"   Result: {global_recall:.2%} (Calculation: TP / (TP + FN))\n\n"
        "6. F1-Score: The harmonic mean of Precision and Recall, providing\n"
        "   a single, balanced evaluation metric for overall performance.\n"
        f"   Result: {global_f1:.2%} (Calculation: 2 * (P * R) / (P + R))"
    )
    ax.text(0.05, 0.95, summary_text, fontsize=14, family='monospace', va='top', ha='left',
            bbox=dict(facecolor='#f4f4f4', edgecolor='black', boxstyle='round,pad=1'))
    plt.savefig("chart_1_evaluation_summary.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # Chart 2: Global Totals Bar Chart
    plt.figure(figsize=(9, 6))
    categories = ['Total Actual\nSources', 'True Positives\n(Correctly Found)', 'False Negatives\n(Missed)',
                  'False Positives\n(Hallucinations)']
    counts = [total_actual, total_tp, total_fn, total_fp]
    colors = ['#34495e', '#2ecc71', '#e74c3c', '#e67e22']
    bars = plt.bar(categories, counts, color=colors)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + (total_actual * 0.02), f'{int(yval):,}', ha='center',
                 va='bottom', fontsize=12, fontweight='bold')
    plt.title("Global Detection Performance Totals", fontsize=16, fontweight='bold')
    plt.ylabel("Number of Sources")
    plt.ylim(0, max(counts) * 1.15)
    plt.savefig("chart_2_global_totals.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # Chart 3: TP vs FP vs FN by Lambda Range
    bins = [0, 1, 2, 3, 4, 5]
    labels = ['0.0 - 1.0', '1.0 - 2.0', '2.0 - 3.0', '3.0 - 4.0', '4.0 - 5.0']
    df_results['Lambda_Bin'] = pd.cut(df_results['True_Lambda'], bins=bins, labels=labels)
    binned_data = df_results.groupby('Lambda_Bin', observed=False)[['TP', 'FN', 'FP']].sum().reset_index()
    x = np.arange(len(labels))
    width = 0.25
    plt.figure(figsize=(11, 6))
    plt.bar(x - width, binned_data['TP'], width, label='True Positives (Found)', color='#2ecc71')
    plt.bar(x, binned_data['FN'], width, label='False Negatives (Missed)', color='#e74c3c')
    plt.bar(x + width, binned_data['FP'], width, label='False Positives (Hallucinations)', color='#e67e22')
    plt.title(r"Detection Performance Breakdown by True Background Rate ($\lambda$)", fontsize=16, fontweight='bold')
    plt.xlabel(r"Background Rate Range ($\lambda$)", fontsize=14)
    plt.ylabel("Total Number of Sources", fontsize=14)
    plt.xticks(x, labels, fontsize=12)
    plt.legend(fontsize=12)
    plt.savefig("chart_3_lambda_breakdown.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # Chart 4: The Core Metrics (Precision, Recall, F1)
    plt.figure(figsize=(12, 6))
    plt.plot(df_results['Image'], df_results['Precision'], marker='o', linestyle='none', alpha=0.4, markersize=4,
             color='mediumseagreen', label='Precision (Accuracy of Detections)')
    plt.plot(df_results['Image'], df_results['Recall'], marker='s', linestyle='none', alpha=0.4, markersize=4,
             color='steelblue', label='Recall (Percentage of Real Sources Found)')
    plt.plot(df_results['Image'], df_results['F1_Score'], marker='^', linestyle='none', alpha=0.4, markersize=4,
             color='gray', label='F1-Score (Combined Metric)')

    # Adding trend lines (rolling averages) so the 2000 points make sense visually
    window = 50
    plt.plot(df_results['Image'], df_results['Precision'].rolling(window, min_periods=1).mean(),
             color='darkgreen', linewidth=2, label='Precision Trend (50-img moving avg)')
    plt.plot(df_results['Image'], df_results['Recall'].rolling(window, min_periods=1).mean(),
             color='navy', linewidth=2, label='Recall Trend (50-img moving avg)')
    plt.plot(df_results['Image'], df_results['F1_Score'].rolling(window, min_periods=1).mean(),
             color='black', linewidth=2, label='F1-Score Trend (50-img moving avg)')

    plt.ylim(-0.05, 1.05)
    plt.xlabel("Image Index")
    plt.ylabel("Score (0.0 to 1.0)")
    plt.title("Detection Reliability Rates")

    plt.legend(loc='lower right', framealpha=0.95)

    plt.savefig("chart_4_core_metrics.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    x_min = max(0, df_results['True_Sources'].min() - 5)
    x_max = df_results['True_Sources'].max() + 5

    # Chart 5: Algorithm True Positive Accuracy
    plt.figure(figsize=(8, 8))
    plt.scatter(df_results['True_Sources'], df_results['TP'], color='indigo', alpha=0.6, s=30)
    plt.plot([0, x_max], [0, x_max], 'k--', label='100% Recall Boundary')
    plt.xlim(x_min, x_max)
    plt.ylim(-5, x_max)
    plt.xlabel("Actual Sources in Image")
    plt.ylabel("Correctly Detected Sources (TP)")
    plt.title("Algorithm True Positive Accuracy")
    plt.legend(loc='upper left')
    plt.savefig("chart_5_true_positives.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # Chart 6: Positional Accuracy Histogram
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
    else:
        plt.text(0.5, 0.5, 'No successful detections to measure', ha='center', va='center',
                 transform=plt.gca().transAxes)
        plt.title("Positional Accuracy of Detected Sources")
    plt.savefig("chart_6_localization_error.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    print("\nSuccess! Saved all 6 requested charts to the current directory.")


if __name__ == "__main__":
    evaluate_significance_test(num_images=2000, match_tolerance=3.0)