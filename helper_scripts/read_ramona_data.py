#!/usr/bin/env python3
"""
Parse tail_angles.csv
* average every angle column over the 30 time-steps
* for each well (A1, A2, …) sum the four key-points
* write well → sum CSV
"""

import csv
import sys
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import RANSACRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ----------------------------------------------------------------------
def main(csv_path: Path, csv_severities, out_path: Path = Path("well_angle_sum.csv")):
    # ---------- 1. Load the file ----------
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    # ----- find the important header rows -----
    # row 0  → "row" (A, B, …)
    # row 1  → "column" (1,2,…,12)
    # row 4  → "tail_keypoints"  (caudal_fin, mid_tail, …)
    # row 5  → "tail_parameters" (angle, angle, …)
    # rows 8-37 → time steps (30 rows)

    row_labels      = rows[0]      # ['A','A',...,'B',...]
    col_labels      = rows[1]      # ['1','1',...,'2',...]
    keypoint_names  = rows[2]      # ['caudal_fin','mid_tail',...]

    # print(parameter_names)

    # ----- extract the 30 data rows (index 8 … 37) -----
    data_rows = rows[5:34]                     # list of lists (strings)
    n_time = len(data_rows)                    # should be 30

    # convert to float matrix (time × column)
    data = []
    for r in data_rows:
        data.append([float(v) if v.strip() else 0.0 for v in r])
    data = [r[1:] for r in data]               # drop the leading "time" column

    # ---------- 2. Average every column over time ----------
    avg_per_column = [
        sum(col) / n_time for col in zip(*data)
    ]                                          

    # The four key-points repeat for every well:
    #   caudal_fin, mid_tail, between_center_and_mid, between_mid_and_caudal
    #   → next well starts again with caudal_fin
    keypoints = [
        "caudal_fin",
        "mid_tail",
        "between_center_and_mid",
        "between_mid_and_caudal",
    ]

    i = 0
    fish_angles = {}
    while i < len(keypoint_names):
        # look for the start of a new well
        if keypoint_names[i] == keypoints[0]:
            # build well identifier
            r_idx = row_labels[i]          # e.g. 'A'
            c_idx = col_labels[i]          # e.g. '1'
            well = f"{r_idx}{c_idx}"       # → 'A1'

            s = sum(avg_per_column[i-1 + k] for k in range(4))
            s_abs = sum(abs(avg_per_column[i-1 + k]) for k in range(4))

            # [SUM, SUM_ABS, CAUDAL, SEVERITY]
            fish_angles[well] = [s, s_abs, avg_per_column[i-1]]

            i += 4                         # skip to next well
        else:
            i += 1

    with open(csv_severities, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            filename, severity = row
            well = filename.split('_')[1].replace('.mp4', '')  # "well_A1.mp4" → "A1"
            fish_angles[well].append(severity)
    
    for well in sorted(fish_angles):
        # print(fish_angles[well])
        print(f"{well}, SUM: {fish_angles[well][0]:.3f}, SUM_ABS: {fish_angles[well][1]:.3f}, CAUDAL: {fish_angles[well][2]:.3f}, SEVERITY: {float(fish_angles[well][3])}")

    # ---------- 4. Write output CSV ----------
    # with out_path.open("w", newline="", encoding="utf-8") as f:
    #     writer = csv.writer(f)
    #     writer.writerow(["well", "angle_sum"])
    #     for well in sorted(well_sum):
    #         writer.writerow([well, f"{well_sum[well]:.3f}"])

    # print(f"Done → {out_path}  ({len(well_sum)} wells)")

    # Write to CSV
    with open('ricky_caudal_angles.csv', 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        # Write data rows
        for key, value in fish_angles.items():
            writer.writerow([key, abs(float(value[2]))])

    fish_angles_clean = {k: v for k, v in fish_angles.items() if v[2] != -1}
    keys = list(fish_angles_clean.keys())
    x_angle_sum = [float(fish_angles_clean[k][0]) for k in keys]
    x_angle_sum_abs = [float(fish_angles_clean[k][1]) for k in keys]
    x_caudal_angle = [abs(float(fish_angles_clean[k][2])) for k in keys]
    y = [abs(float(fish_angles_clean[k][3])) for k in keys]

    # Your data
    x = np.array(x_caudal_angle).reshape(-1, 1)   # must be 2D for sklearn
    y = np.array(y) 

    # RANSAC robust regression
    ransac = RANSACRegressor(LinearRegression(),
                            min_samples=0.6,       # at least 60% of data considered inliers initially
                            residual_threshold=2,  # adjust: 2×median absolute deviation is common
                            max_trials=1000,
                            random_state=42)

    ransac.fit(x, y)
    inlier_mask = ransac.inlier_mask_

    y_pred_robust = ransac.predict(x)
    r2_robust = r2_score(y, y_pred_robust)

    # Plot
    _, axs = plt.subplots(1, 2, figsize=(15, 8))  # 1 row, 4 cols

    # axs[0].scatter(x_angle_sum, y, color='blue')
    # axs[0].set_xlabel("Angle Sum")
    # axs[0].set_ylabel("Severity")
    # axs[0].set_xlim(-100, 100)

    # axs[1].scatter(x_angle_sum_abs, y, color='blue')
    # axs[1].set_xlabel("Angle Sum Abs")
    # axs[1].set_ylabel("Severity")
    # axs[1].set_xlim(0, 100)

    axs[1].scatter(x_caudal_angle, y, color='#92D050')
    axs[1].plot(x, y_pred_robust, 
            color='#4E2A84', 
            linewidth=2, 
            label=f'Regression R² = {r2_robust:.3f}')
    axs[1].set_xlabel("Ramona Caudal Angle", fontweight='bold', labelpad=12)
    axs[1].set_ylabel("Severity", fontweight='bold', labelpad=12)
    axs[1].legend()
    axs[1].set_title("Correlation of Severity and Caudal Angle", fontweight='bold', pad=20)
    axs[1].set_xlim(0, 35)
    axs[1].set_ylim(0,180)

    plt.show()


# ----------------------------------------------------------------------
if __name__ == "__main__":
    # python3 read_ramona_data.py tail_angles_ricky.csv severities_ricky.csv
    csv_file = Path(sys.argv[1])
    csv_severities = Path(sys.argv[2])
    main(csv_file, csv_severities)