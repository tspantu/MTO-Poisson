import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson, norm

plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'legend.fontsize': 10
})

# Create a figure with two side-by-side subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

lambda_high = 50
ax1 = axes[0]

# Define the range of photon counts (k) to display
x_high = np.arange(20, 81)
x_high_cont = np.linspace(20, 80, 500)

# Calculate Probabilities
poisson_high = poisson.pmf(x_high, lambda_high)
gaussian_high = norm.pdf(x_high_cont, loc=lambda_high, scale=np.sqrt(lambda_high))

# Plot
ax1.bar(x_high, poisson_high, width=0.8, alpha=0.6, color='royalblue',
        label=f'True Poisson ($\\lambda={lambda_high}$)', zorder=2)
ax1.plot(x_high_cont, gaussian_high, color='darkorange', linewidth=2.5,
         label=f'Gaussian Approx ($\\mu={lambda_high}, \\sigma^2={lambda_high}$)', zorder=3)

# Formatting
ax1.set_title('High Photon Count (Approximation Valid)')
ax1.set_xlabel('Photon Count ($k$)')
ax1.set_ylabel('Probability')
ax1.legend(loc='lower right') # <-- UPDATED HERE
ax1.grid(True, linestyle='--', alpha=0.5, zorder=1)
ax1.set_xlim(20, 80)

lambda_low = 1
ax2 = axes[1]

# Start x-axis from 0 onwards, extended  to 10
x_low = np.arange(0, 11)
x_low_cont = np.linspace(0, 10, 500)

# Calculate Probabilities
poisson_low = poisson.pmf(x_low, lambda_low)
gaussian_low = norm.pdf(x_low_cont, loc=lambda_low, scale=np.sqrt(lambda_low))

# Plot
ax2.bar(x_low, poisson_low, width=0.8, alpha=0.6, color='royalblue',
        label=f'True Poisson ($\\lambda={lambda_low}$)', zorder=2)
ax2.plot(x_low_cont, gaussian_low, color='darkorange', linewidth=2.5,
         label=f'Gaussian Approx ($\\mu={lambda_low}, \\sigma^2={lambda_low}$)', zorder=3)

# Formatting
ax2.set_title('Low Photon Count (Approximation Fails)')
ax2.set_xlabel('Photon Count ($k$)')
ax2.legend(loc='lower right')
ax2.grid(True, linestyle='--', alpha=0.5, zorder=1)
ax2.set_xlim(0, 10)

plt.tight_layout()

plt.savefig('noise_distribution_comparison.pdf', format='pdf', dpi=300)
plt.savefig('noise_distribution_comparison.png', format='png', dpi=300)

plt.show()