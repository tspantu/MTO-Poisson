import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)


def evaluate_background_estimation(num_images=2000):
    # Split the directories to match MTO's output behavior
    gt_dir = "simulated_pure_background"
    mto_dir = "out"

    gt_path = os.path.join(gt_dir, "master_ground_truth.csv")

    if not os.path.exists(gt_path):
        print(f"Master ground truth not found in '{gt_dir}/'. Did you run the generator?")
        return

    df_gt = pd.read_csv(gt_path)
    results = []

    print(f"Extracting MTO background estimations from '{mto_dir}/'...")
    for i in range(num_images):
        mto_path = os.path.join(mto_dir, f"image_{i}_parameters.csv")

        if not os.path.exists(mto_path):
            continue

        # Manually extract the first line to get the background mean
        with open(mto_path, 'r') as f:
            first_line = f.readline()
            try:
                # Format is: # Global Background Mean,1.5032
                est_lambda = float(first_line.split(',')[1].strip())
                true_lambda = df_gt.loc[df_gt['image_id'] == i, 'true_lambda'].values[0]

                error = est_lambda - true_lambda
                abs_error = abs(error)

                results.append({
                    "Image": i,
                    "True_Lambda": true_lambda,
                    "Est_Lambda": est_lambda,
                    "Error": error,
                    "Absolute_Error": abs_error
                })
            except Exception as e:
                print(f"Failed parsing {mto_path}: {e}")

    df_results = pd.DataFrame(results)

    if df_results.empty:
        print("No valid MTO parameters found. Run the batch processor first.")
        return

    # Metrics
    mae = df_results['Absolute_Error'].mean()
    rmse = np.sqrt((df_results['Error'] ** 2).mean())
    max_err = df_results['Absolute_Error'].max()

    # Create a 2x2 grid for charts
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    thesis_title = f"Poisson-MTO C-Statistic Background Estimation Performance\nEvaluated on {len(df_results)} Pure Poisson Images"
    fig.suptitle(thesis_title, fontsize=18, fontweight='bold', y=0.96)

    # Chart 1: True vs Estimated Scatter
    axes[0, 0].scatter(df_results['True_Lambda'], df_results['Est_Lambda'], alpha=0.3, color='indigo', s=10)
    axes[0, 0].plot([0, 5], [0, 5], 'r--', linewidth=2, label='Ideal 1:1 Match')
    axes[0, 0].set_xlabel(r"True Background Rate ($\lambda$)")
    axes[0, 0].set_ylabel(r"MTO Estimated Background Rate ($\hat{\mu}_{bg}$)")
    axes[0, 0].set_title("Estimation Tracking Accuracy")
    axes[0, 0].legend()

    # Chart 2: Histogram of Errors
    sns.histplot(df_results['Error'], bins=50, kde=True, color='teal', ax=axes[0, 1])
    axes[0, 1].axvline(0, color='red', linestyle='dashed', linewidth=2)
    axes[0, 1].set_xlabel(r"Estimation Error ($\hat{\mu}_{bg} - \lambda$)")
    axes[0, 1].set_ylabel("Frequency")
    axes[0, 1].set_title("Distribution of Estimation Errors")

    # Chart 3: Absolute Error vs True Lambda (Heteroscedasticity check)
    sns.scatterplot(data=df_results, x='True_Lambda', y='Absolute_Error', alpha=0.3, color='darkorange', ax=axes[1, 0],
                    s=10)
    # Add a trendline
    z = np.polyfit(df_results['True_Lambda'], df_results['Absolute_Error'], 1)
    p = np.poly1d(z)
    axes[1, 0].plot(df_results['True_Lambda'], p(df_results['True_Lambda']), "r--", label="Error Trend")
    axes[1, 0].set_xlabel(r"True Background Rate ($\lambda$)")
    axes[1, 0].set_ylabel(r"Absolute Error $|\hat{\mu}_{bg} - \lambda|$")
    axes[1, 0].set_title("Estimation Error Magnitude Across $\lambda$ Regime")
    axes[1, 0].legend()

    # Chart 4: Text Summary
    axes[1, 1].axis('off')
    summary_text = (
        f"STATISTICAL SUMMARY\n\n"
        f"Total Images Evaluated: {len(df_results):,}\n\n"
        f"Mean Absolute Error (MAE): {mae:.4f} photons\n"
        f"Root Mean Square Error (RMSE): {rmse:.4f} photons\n"
        f"Maximum Absolute Error: {max_err:.4f} photons\n\n"
        f"Mean Bias (Average Error): {df_results['Error'].mean():.4f}\n"
        f"Standard Deviation of Error: {df_results['Error'].std():.4f}"
    )
    axes[1, 1].text(0.1, 0.5, summary_text, fontsize=16, family='monospace', va='center', ha='left',
                    bbox=dict(facecolor='whitesmoke', edgecolor='gray', boxstyle='round,pad=1'))

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    # CHANGED: Use .pdf extension for infinite-resolution vector graphics
    output_filename = f"mto_background_accuracy_{len(df_results)}_images.pdf"

    # CHANGED: Specify format='pdf' and use bbox_inches='tight' to prevent edge clipping
    plt.savefig(output_filename, format='pdf', bbox_inches='tight')

    print(f"\nSaved vector charts to: {output_filename}")
    plt.show()

    print("\n" + summary_text)


if __name__ == "__main__":
    evaluate_background_estimation(num_images=2000)