import csv
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def main(csv_severities, csv_caudal_angle, csv_sev_sorted):
    fish_sev = defaultdict(list)

    with open(csv_severities, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            filename, severity = row
            well = filename.split('_')[1].replace('.mp4', '')  # "well_A1.mp4" → "A1"
            fish_sev[well].append(float(severity))

    with open(csv_caudal_angle, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            well, angle = row
            fish_sev[well].append(float(angle))
    
    with open(csv_sev_sorted, 'r') as f:
        reader = csv.reader(f)
        sev_types = f.readline().split(',')
        i=0
        for row in reader:
            for well in row:
                fish_sev[well].append(sev_types[i])
            i += 1

    for well in sorted(fish_sev):
        print(f'{well} --> Severity: {fish_sev[well][0]}, Angle: {fish_sev[well][1]}, Type: {fish_sev[well][2]}')

    plot(fish_sev)


def plot(fish_sev):
    straight_sev = [fish_sev[well][0] for well in fish_sev if 'straight' in fish_sev[well][2]]
    mild_sev = [fish_sev[well][0] for well in fish_sev if 'mild' in fish_sev[well][2]]
    severe_sev = [fish_sev[well][0] for well in fish_sev if 'severe' in fish_sev[well][2]]

    straight_angle = [fish_sev[well][1] for well in fish_sev if 'straight' in fish_sev[well][2]]
    mild_angle = [fish_sev[well][1] for well in fish_sev if 'mild' in fish_sev[well][2]]
    severe_angle = [fish_sev[well][1] for well in fish_sev if 'severe' in fish_sev[well][2]]

    types_sev = [straight_sev, mild_sev, severe_sev]
    types_angle = [straight_angle, mild_angle, severe_angle]
    labels = ['straight', 'mild', 'severe']

    print(f"\n\nSTRAIGHT_ANG: {straight_angle}")
    print(f"\n\nMILD_ANG: {mild_angle}")

    # test normal distribution
    for i, scores in enumerate(types_sev):
        print(f"\n{labels[i]} Severity")
        test_normal_shapiro_wilk(scores)

    for i, scores in enumerate(types_angle):
        print(f"\n{labels[i]} Ramona Caudal Angle")
        test_normal_shapiro_wilk(scores)

    means_sev = []
    std_devs_sev = []
    means_ang = []
    std_devs_ang = []
    p_values_sev = []
    p_values_ang = []


    for type in types_sev:
        means_sev.append(np.mean(type))
        std_devs_sev.append(np.std(type, ddof=1))

    for type in types_angle:
        means_ang.append(np.mean(type))
        std_devs_ang.append(np.std(type, ddof=1))

    print("Pairwise t-tests (Welch's):")
    print("-" * 40)

    pairs = [(0, 1), (1, 2)]

    groups_sev = {
    'straight': straight_sev,
    'mild':     mild_sev,
    'severe':   severe_sev
    }
    for (i, j) in pairs:
        g1, g2 = labels[i], labels[j]
        # t_stat, p = stats.ttest_ind(groups_sev[g1], groups_sev[g2], equal_var=False)
        stat, p = stats.mannwhitneyu(groups_sev[g1], groups_sev[g2], alternative='two-sided')
        print(f"{g1:8} vs {g2:8} → t = {stat:6.2f}, p = {p:.4f}{' **' if p < 0.01 else ''}")
        p_values_sev.append(p)

    groups_ang = {
    'straight': straight_angle,
    'mild':     mild_angle,
    'severe':   severe_angle
    }
    for (i, j) in pairs:
        g1, g2 = labels[i], labels[j]
        # t_stat, p = stats.ttest_ind(groups_ang[g1], groups_ang[g2], equal_var=False)
        stat, p = stats.mannwhitneyu(groups_sev[g1], groups_sev[g2], alternative='two-sided')
        print(f"{g1:8} vs {g2:8} → t = {stat:6.2f}, p = {p:.4f}{' **' if p < 0.01 else ''}")
        p_values_ang.append(p)

    fig, ax = plt.subplots()

    # Bar width and positions
    bar_width = 0.35
    x = np.arange(len(labels))

    # Green bars (left)
    bars1 = ax.bar(x - bar_width/2, means_ang, bar_width,
                yerr=std_devs_ang,
                label='Ramona Caudal Angle',           # Change label as needed
                color='#92D050',           # Beautiful green
                edgecolor='black',
                linewidth=1.5,
                capsize=8,
                error_kw={'linewidth': 1.5, 'capthick': 1.5})

    # Purple bars (right)
    bars2 = ax.bar(x + bar_width/2, means_sev, bar_width,
                yerr=std_devs_sev,
                label='Severity',         # Change label as needed
                color='#4E2A84',           # Rich purple
                edgecolor='black',
                linewidth=1.5,
                capsize=8,
                error_kw={'linewidth': 1.5, 'capthick': 1.5})

    # Customize appearance
    ax.set_xlabel('Fish Type', fontweight='bold', labelpad=15)
    ax.set_ylabel('Score', fontweight='bold', labelpad=15)  # Change units
    ax.set_title('Severity Scores Separated by Observed L-Bend Degree', 
                fontweight='bold', pad=50)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    # Legend (top-right or outside)
    ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.15))

    # Clean grid and spines
    ax.grid(axis='y', linestyle='--', alpha=0.6, linewidth=1.2)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add value labels on top of each bar
    def add_value_labels(bars, means, stds):
        for bar, mean, std in zip(bars, means, stds):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + std + (max(max(means_ang), max(means_sev)) * 0.02),
                    f'{mean:.0f}±{std:.0f}',
                    ha='center', va='bottom', fontweight='bold', fontsize=9)

    add_value_labels(bars1, means_ang, std_devs_ang)
    add_value_labels(bars2, means_sev, std_devs_sev)

    step = 13
    max_y_sev = max(means_sev) + max(std_devs_sev)
    max_y_ang = means_sev[1] + std_devs_sev[1] # must be taller than mild severity bar

    current_y_sev = max_y_sev + 5
    current_y_ang = max_y_ang + 5

    for i, j in pairs:
        # Position: left bar = i - 0.175, right bar = i + 0.175
        add_significance(ax, i + bar_width/2, j + bar_width/2, current_y_sev, h=2, p=p_values_sev[i], color='#4E2A84')
        current_y_sev += step  # stack next line higher

    for i, j in pairs:
        # Position: left bar = i - 0.175, right bar = i + 0.175
        add_significance(ax, i - bar_width/2, j - bar_width/2, current_y_ang, h=2, p=p_values_ang[i], color='#92D050')
        current_y_ang += step  # stack next line higher

    # Final layout
    plt.tight_layout()

    # Save in high quality for poster
    plt.savefig('grouped_bar_poster.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('grouped_bar_poster.pdf', bbox_inches='tight')  # Best for posters!

    plt.show()

def add_significance(ax, x1, x2, y, h, p, color):
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    fs = 14 if "*" in stars else 10
    ax.plot([x1, x2], [y, y], color=color, linewidth=2)
    ax.plot([x1, x1], [y-1, y+1], color=color, linewidth=2)   # left tick
    ax.plot([x2, x2], [y-1, y+1], color=color, linewidth=2)   # right tick
    ax.text((x1+x2)*0.5, y+h, stars, ha='center', va='bottom', fontsize=fs, fontweight='bold')

def test_normal_shapiro_wilk(scores):
    statistic, p_value = stats.shapiro(scores)

    print(f"Shapiro-Wilk test")
    print(f"Statistic  = {statistic:.4f}")
    print(f"p-value    = {p_value:.4f}")

    # Interpretation
    alpha = 0.05
    if p_value > alpha:
        print("→ Data looks normally distributed (fail to reject H0)")
    else:
        print("→ Data does NOT look normally distributed (reject H0)")

if __name__ == "__main__":
    csv_severities = Path(sys.argv[1])
    csv_caudal_angle = Path(sys.argv[2])
    csv_sev_sorted = Path(sys.argv[3])
    main(csv_severities, csv_caudal_angle, csv_sev_sorted)