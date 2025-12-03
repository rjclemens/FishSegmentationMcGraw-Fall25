import csv
import sys
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
from scipy import stats
import numpy as np

def main(csv_severities, csv_sev_sorted):
    fish_sev = defaultdict(list)

    with open(csv_severities, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            filename, severity = row
            well = filename.split('_')[1].replace('.mp4', '')  # "well_A1.mp4" → "A1"
            fish_sev[well].append(float(severity))

    with open(csv_sev_sorted, 'r') as f:
        reader = csv.reader(f)
        sev_types = f.readline().split(',')
        i=0
        for row in reader:
            for well in row:
                fish_sev[well].append(sev_types[i])
            i += 1

    for well in sorted(fish_sev):
        print(f'{well} --> Severity: {fish_sev[well][0]}, Type: {fish_sev[well][1]}')

    # take only fish on side
    onside_sev = [fish_sev[well][0] for well in fish_sev if 'on-side' in fish_sev[well][1]]
    
    mu, sigma = np.mean(onside_sev), np.std(onside_sev, ddof=1)
    plot(np.log(onside_sev), mu, sigma)

    mean, lower, upper = mean_ci95(onside_sev)
    print(f"Mean = {mean:.3f}")
    print(f"95% CI = [{lower:.3f}, {upper:.3f}]")

def mean_ci95(data, confidence=0.95):
    data = np.array(data)
    n = len(data)
    mean = np.mean(data)
    sem = stats.sem(data)                    # standard error of the mean
    ci = sem * stats.t.ppf((1 + confidence) / 2., n-1)  # t-critical value
    return mean, mean - ci, mean + ci

def plot(onside_sev_log, mu, sigma):
    plt.figure(figsize=(10, 6))
    plt.rcParams.update({'font.size': 16, 'axes.labelsize': 18, 'axes.titlesize': 20})

    # 1. Histogram with automatic smart binning (Freedman-Diaconis rule)
    counts, bins, patches = plt.hist(onside_sev_log, bins=20, 
                                    density=False,
                                    alpha=0.7, 
                                    color='#92D050', 
                                    edgecolor='black', 
                                    linewidth=1.2,
                                    label='Fish Count')

    # 2. Fit a normal distribution
    mu_log, sigma_log = np.mean(onside_sev_log), np.std(onside_sev_log, ddof=1)
    bin_width = bins[1] - bins[0]
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 200)
    normal_curve = stats.norm.pdf(x, mu_log, sigma_log) * len(onside_sev_log) * bin_width

    # 3. Plot the fitted normal curve
    plt.plot(x, normal_curve, 
            color='#4E2A84', linewidth=3.5, 
            label=f'Log Normal\nμ = {mu_log:.2f}, σ = {sigma_log:.2f}')

    # 4. Optional: Use seaborn for even prettier look (uncomment if you like)
    # sns.histplot(onside_sev, kde=True, stat="density", linewidth=2, color='#1f77b4', alpha=0.7)
    # plt.plot(x, normal_curve, color='red', linewidth=3)

    # === Beautify ===
    plt.xlabel('log Severity Score', fontweight='bold',fontsize=12)
    plt.ylabel(f'Samples\nn={len(onside_sev_log)}', fontweight='bold', fontsize=12)
    plt.title('Distribution of Severity Scores: Tricaine Treated Fish', fontweight='bold', fontsize=16)
    plt.legend(frameon=False)
    plt.grid(axis='y', alpha=0.3, linestyle='--')

    # Add text box with stats (great for posters)
    plt.text(0.95, 0.95, f'μ = {mu:.2f}\nσ = {sigma:.2f}',
            transform=plt.gca().transAxes,
            verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9), fontweight='bold')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    csv_severities = Path(sys.argv[1])
    # csv_caudal_angle = Path(sys.argv[2])
    csv_sev_sorted = Path(sys.argv[2])
    main(csv_severities, csv_sev_sorted)