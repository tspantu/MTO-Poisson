"""Script to evaluate and visualise the full end-to-end framework performance."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import cKDTree
import os

sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)

def evaluate_full_framework(num_images=2000, match_tolerance=3.0):
    # Set correct directories for ground truth and MTO output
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

    print("Evaluating end-to-end framework outputs against ground truths...")

    for i in range(num_images):
        gt_path = os.path.join(gt_dir, f"ground_truth_{i}.csv")
        mto_path = os.path.join(mto_dir, f"image_{i}_parameters.csv")

        if not os.path.exists(mto_path) or not os.path.exists(gt_path):
            continue

        # Extract calculated background mean from the comment header
        est_lambda = 0.0
        with open(mto_path, 'r') as f:
            first_line = f.readline()
            try:
                est_lambda = float(first_line.split(',')[1].strip())
            except Exception:
                pass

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

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        true_lambda = lambda_dict.get(i, 0)
        bg_error = est_lambda - true_lambda

        results.append({
            "Image": i,
            "True_Lambda": true_lambda,
            "Est_Lambda": est_lambda,
            "BG_Error": bg_error,
            "BG_Abs_Error": abs(bg_error),
            "True_Sources": len(gt_coords),
            "Detected_Sources": len(mto_coords),
            "TP": tp, "FP": fp, "FN": fn,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1
        })

    df_results = pd.DataFrame(results)

    # Calculate Background Metrics
    bg_mae = df_results['BG_Abs_Error'].mean()
    bg_rmse = np.sqrt((df_results['BG_Error'] ** 2).mean())
    bg_max_err = df_results['BG_Abs_Error'].max()
    bg_bias = df_results['BG_Error'].mean()
    bg_std = df_results['BG_Error'].std()

    # Calculate Source Detection Metrics
    total_actual = df_results['True_Sources'].sum()
    total_tp = df_results['TP'].sum()
    total_fp = df_results['FP'].sum()
    total_fn = df_results['FN'].sum()

    avg_actual = total_actual / num_images
    avg_tp = total_tp / num_images
    avg_fp = total_fp / num_images
    avg_fn = total_fn / num_images

    global_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    global_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    global_f1 = 2 * (global_precision * global_recall) / (global_precision + global_recall) if (
                                                                                                           global_precision + global_recall) > 0 else 0

    print("Generating Joint Analytical PDF Charts...")

    # Chart 1: Text-Based Evaluation Summary (Combined)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    ax.axis('off')
    summary_text = (
        "POISSON-MTO FULL FRAMEWORK END-TO-END PERFORMANCE\n"
        "==========================================================\n\n"
        f"Total Images Evaluated: {num_images:,}\n\n"
        "INTEGRATED BACKGROUND ESTIMATOR LOGIC\n"
        "----------------------------------------------------------\n"
        f"Mean Absolute Error (MAE):          {bg_mae:.4f} photons\n"
        f"Root Mean Square Error (RMSE):      {bg_rmse:.4f} photons\n"
        f"Maximum Absolute Error:             {bg_max_err:.4f} photons\n"
        f"Mean Bias (Average Offset):         {bg_bias:.4f} photons\n"
        f"Standard Deviation of Error:        {bg_std:.4f} photons\n\n"
        "PLR SIGNIFICANCE TESTING & SOURCE DETECTION\n"
        "----------------------------------------------------------\n"
        f"Total Simulated Targets:            {total_actual:,} (Avg: {avg_actual:.1f}/img)\n"
        f"True Positives (Correct Matches):   {total_tp:,} (Avg: {avg_tp:.1f}/img)\n"
        f"False Negatives (Missed Targets):   {total_fn:,} (Avg: {avg_fn:.1f}/img)\n"
        f"False Positives (Hallucinations):     {total_fp:,} (Avg: {avg_fp:.1f}/img)\n\n"
        f"Global Framework Precision:         {global_precision:.2%}\n"
        f"Global Framework Recall:            {global_recall:.2%}\n"
        f"Global Framework F1-Score:          {global_f1:.2%}"
    )
    ax.text(0.05, 0.95, summary_text, fontsize=13, family='monospace', va='top', ha='left',
            bbox=dict(facecolor='#f8f9fa', edgecolor='black', boxstyle='round,pad=1'))
    plt.savefig("chart_1_framework_summary.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # SECTION 1: BACKGROUND BASED CHARTS

    # Chart 2: Background Linear Regression Tracking
    plt.figure(figsize=(8, 6))
    plt.scatter(df_results['True_Lambda'], df_results['Est_Lambda'], alpha=0.3, color='indigo', s=10)
    plt.plot([0, 5], [0, 5], 'r--', linewidth=2, label='Ideal 1:1 Target Line')
    plt.xlabel(r"True Background Rate ($\lambda$)")
    plt.ylabel(r"Calculated Background Rate ($\hat{\mu}_{bg}$)")
    plt.title("Background Estimator Linearity Profile")
    plt.legend(loc='upper left')
    plt.savefig("chart_2_bg_tracking.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # Chart 3: Background Residuals Error Distribution
    plt.figure(figsize=(8, 6))
    summary_errors = df_results['BG_Error']
    sns.histplot(summary_errors, bins=50, kde=True, color='teal', alpha=0.6)
    plt.axvline(0, color='red', linestyle='dashed', linewidth=2, label='Zero Variance Limit')
    plt.xlabel(r"Calculated Error Offset ($\hat{\mu}_{bg} - \lambda$)")
    plt.ylabel("Frequency Balance")
    plt.title("Distribution of Residual Background Deviations")
    plt.legend()
    plt.savefig("chart_3_bg_error_distribution.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # Chart 4: Heteroscedasticity Absolute Error Shift
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df_results, x='True_Lambda', y='BG_Abs_Error', alpha=0.3, color='darkorange', s=10)
    poly_fit = np.polyfit(df_results['True_Lambda'], df_results['BG_Abs_Error'], 1)
    trend_poly = np.poly1d(poly_fit)
    plt.plot(df_results['True_Lambda'], trend_poly(df_results['True_Lambda']), "r--", label="Variance Trend Line")
    plt.xlabel(r"True Background Parameter Density ($\lambda$)")
    plt.ylabel(r"Absolute Deviation Magnitude $|\hat{\mu}_{bg} - \lambda|$")
    plt.title("Background Error Scaling Across Density Regimes")
    plt.legend()
    plt.savefig("chart_4_bg_heteroscedasticity.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # SECTION 2: SIGNIFICANCE TEST BASED CHARTS

    # Chart 5: Global Totals Classifications
    plt.figure(figsize=(9, 6))
    categories = ['Total Actual\nSources', 'True Positives\n(Correct Detections)',
                  'False Negatives\n(Missed Structures)',
                  'False Positives\n(Noise Artifacts)']
    counts = [total_actual, total_tp, total_fn, total_fp]
    colors = ['#34495e', '#2ecc71', '#e74c3c', '#e67e22']
    bars = plt.bar(categories, counts, color=colors)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + (total_actual * 0.02), f'{int(yval):,}', ha='center',
                 va='bottom', fontsize=12, fontweight='bold')
    plt.title("Aggregate Evaluation Target Metrics", fontsize=16, fontweight='bold')
    plt.ylabel("Total Measured Items")
    plt.ylim(0, max(counts) * 1.15)
    plt.savefig("chart_5_detection_totals.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # Chart 6: Lambda Breakdown Categories
    bins = [0, 1, 2, 3, 4, 5]
    labels = ['0.0 - 1.0', '1.0 - 2.0', '2.0 - 3.0', '3.0 - 4.0', '4.0 - 5.0']
    df_results['Lambda_Bin'] = pd.cut(df_results['True_Lambda'], bins=bins, labels=labels)
    binned_data = df_results.groupby('Lambda_Bin', observed=False)[['TP', 'FN', 'FP']].sum().reset_index()
    x = np.arange(len(labels))
    width = 0.25
    plt.figure(figsize=(11, 6))
    plt.bar(x - width, binned_data['TP'], width, label='True Positives', color='#2ecc71')
    plt.bar(x, binned_data['FN'], width, label='False Negatives', color='#e74c3c')
    plt.bar(x + width, binned_data['FP'], width, label='False Positives', color='#e67e22')
    plt.title(r"Detection Capacity Segmented by Noise Density ($\lambda$)", fontsize=16, fontweight='bold')
    plt.xlabel(r"Calculated Local Background Intensity ($\lambda$)", fontsize=14)
    plt.ylabel("Resolved Source Counter", fontsize=14)
    plt.xticks(x, labels, fontsize=12)
    plt.legend(fontsize=12)
    plt.savefig("chart_6_lambda_binned_breakdown.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # Chart 7: Dynamic Moving Average Performance Rates
    plt.figure(figsize=(12, 6))
    plt.plot(df_results['Image'], df_results['Precision'], marker='o', linestyle='none', alpha=0.3, markersize=3,
             color='mediumseagreen', label='Precision Scatter')
    plt.plot(df_results['Image'], df_results['Recall'], marker='s', linestyle='none', alpha=0.3, markersize=3,
             color='steelblue', label='Recall Scatter')
    plt.plot(df_results['Image'], df_results['F1_Score'], marker='^', linestyle='none', alpha=0.3, markersize=3,
             color='gray', label='F1-Score Scatter')

    window = 50
    plt.plot(df_results['Image'], df_results['Precision'].rolling(window, min_periods=1).mean(),
             color='darkgreen', linewidth=2.5, label='Precision (50-img moving avg)')
    plt.plot(df_results['Image'], df_results['Recall'].rolling(window, min_periods=1).mean(),
             color='navy', linewidth=2.5, label='Recall (50-img moving avg)')
    plt.plot(df_results['Image'], df_results['F1_Score'].rolling(window, min_periods=1).mean(),
             color='black', linewidth=2.5, label='F1-Score (50-img moving avg)')

    plt.ylim(-0.05, 1.05)
    plt.xlabel("Sequential Image Execution Index")
    plt.ylabel("Algorithmic Ratio Index")
    plt.title("Framework System Performance Tracking Graph")
    plt.legend(loc='lower right', framealpha=0.95, fontsize=11)
    plt.savefig("chart_7_reliability_rates.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # Chart 8: Boundary Space Tracking
    x_min = max(0, df_results['True_Sources'].min() - 5)
    x_max = df_results['True_Sources'].max() + 5
    plt.figure(figsize=(8, 8))
    plt.scatter(df_results['True_Sources'], df_results['TP'], color='indigo', alpha=0.5, s=25)
    plt.plot([0, x_max], [0, x_max], 'k--', label='Perfect Reconstruction (100% Boundary)')
    plt.xlim(x_min, x_max)
    plt.ylim(-5, x_max)
    plt.xlabel("Actual Ground Truth Coordinates present")
    plt.ylabel("System True Positives Recovered")
    plt.title("True Target Resolution Scale Boundary")
    plt.legend(loc='upper left')
    plt.savefig("chart_8_boundary_limits.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    # Chart 9: Sub-pixel Positional Accuracy
    plt.figure(figsize=(9, 7))
    if all_errors:
        sns.histplot(all_errors, bins=25, kde=True, color='teal', alpha=0.5)
        mean_err, median_err = np.mean(all_errors), np.median(all_errors)
        plt.axvline(mean_err, color='red', linestyle='dashed', linewidth=2, label=f'Mean Error: {mean_err:.2f} px')
        plt.axvline(median_err, color='orange', linestyle='dotted', linewidth=2,
                    label=f'Median Error: {median_err:.2f} px')
        plt.xlabel("Euclidean Structural Distance Offset (pixels)")
        plt.ylabel("Frequency Balance")
        plt.title("Sub-pixel Astrometric Vector Precision Profile")
        plt.legend()
    else:
        plt.text(0.5, 0.5, 'Zero matched detections present', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title("Sub-pixel Astrometric Vector Precision Profile")
    plt.savefig("chart_9_astrometric_precision.pdf", format='pdf', bbox_inches='tight')
    plt.close()

    print("\nSuccess! Saved all 9 combined evaluation charts as structural vector PDFs.")


if __name__ == "__main__":
    evaluate_full_framework(num_images=2000, match_tolerance=3.0)