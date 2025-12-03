import numpy as np
import cv2
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
import os
from skimage.morphology import skeletonize
import matplotlib.pyplot as plt
from typing import Optional

model_name = "sam_vit_h_4b8939.pth"
# input_img_dir = "Screening_FH"
input_img_dir = "ALL_IMGS_LABELED"
# output_dir_seg = "ALL_IMGS_SEGMENTED_RAL"
output_dir_seg = "ALL_IMGS_SEGMENTED"
# output_dir_fits = "ALL_IMGS_FITTED_RAL"
output_dir_fits = "ALL_IMGS_FITTED"
# output_dir_sampled_imgs = "ALL_IMGS_SAMPLED_RAL"
output_dir_sampled_imgs = "ALL_IMGS_SAMPLED"

# These values will change dependent on the resolution of the images
# LOWER_PIX_BOUND = 3000
# UPPER_PIX_BOUND = 10000
LOWER_PIX_BOUND = 50000
UPPER_PIX_BOUND = 150000

severities = {}

class FishSkeletonImage:
    img_name: str
    image_rgb: Optional[np.ndarray]
    segmented_image_bgr: Optional[np.ndarray]
    mask_segmentation: np.ndarray

    fish_binary: np.ndarray
    skeleton: np.ndarray
    lin_connector: np.ndarray

    x_sorted: np.ndarray
    y_sorted: np.ndarray
    midline_points: np.ndarray
    fit_rotated: np.ndarray
    fit_original: np.ndarray

    severity: float

def main():
    imgs = os.listdir(input_img_dir)
    # vids = os.listdir("03_HR__20251107_164845_790")

    # imgs = ["well_A10_img65.png", "well_A3_img21.png", "well_C11_img09.png", "well_C1_img21.png", "well_C3_img94.png", "well_C3_img94.png", "well_D1_img23.png", "well_D2_img44.png", "well_D4_img15.png", "well_G7_img68.png"]
    imgs = ["well_C4_img71.png"]
    for img_name in imgs:
        # image_rgb = load_image(img_name)
        image_rgb = load_image(img_name)
        sam = load_sam_model()
        img_h, img_w = image_rgb.shape[:2]

        mask_generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=16,            # points^2 total masks (can increase with higher comp. power)
            pred_iou_thresh=0.8,          # Lower to include fish masks with moderate confidence
            stability_score_thresh=0.8,   # Lower to handle reflections or fuzzy edges
            min_mask_region_area=40000,    # Filter out small noise (e.g., reflections)
            crop_n_layers=0,              
            crop_nms_thresh=0.4,          # Low probability of overlapping masks
            points_per_batch=5           # Adjust for memory constraints if needed
        )


        # crop imgs for 11/7 dataset
        # image_rgb, img_h, img_w = crop_img_by_center(image_rgb, 0.7, img_h, img_w)
        # cv2.imwrite(f"{output_dir_sampled_imgs}/{img_name}.png", image_rgb)

        masks = mask_generator.generate(image_rgb)
        filtered_masks = [
            mask for mask in masks 
            if LOWER_PIX_BOUND < mask['area'] < UPPER_PIX_BOUND
            if not mask_touches_corner(mask['segmentation'], img_h, img_w)
            ]

        # filtered_masks = masks

        segmented_image_bgrs = []

        output_dir = f"{output_dir_seg}/{img_name}_segmented_masks"
        os.makedirs(output_dir, exist_ok=True)

        for i, mask in enumerate(filtered_masks):
            segmented_image = image_rgb.copy()
            segmented_image[~mask['segmentation']] = 0
            segmented_image_bgrs.append(cv2.cvtColor(segmented_image, cv2.COLOR_RGB2BGR))

            output_path = os.path.join(output_dir, f"mask_{i+1}.png")
            cv2.imwrite(output_path, segmented_image_bgrs[i])
            print(
                f"Saved mask {i+1}\n"
                f"  ├─ Area           : {mask['area']:,} px\n"
                f"  ├─ Predicted IoU  : {mask['predicted_iou']:.3f}\n"
                f"  ├─ Stability      : {mask['stability_score']:.3f}\n"
                f"  ├─ Crop Box       : {mask['crop_box']} (x,y,w,h)\n"
                f"  ├─ Point Coords   : {mask['point_coords']}\n")
        
        # Select "best prediction"-- highest IoU & stability
        fish = FishSkeletonImage()
        fish.img_name = img_name
        fish.image_rgb = image_rgb

        if not filtered_masks:
            severities[img_name] = -1
            continue
        fish.mask_segmentation = filtered_masks[0]['segmentation']
        fish.segmented_image_bgr = segmented_image_bgrs[0]

        skeletonize_and_fit_fish(fish)
        plot_figures(fish)

        severities[img_name] = fish.severity
    
    for key in sorted(severities):
        print(f"{key}: {severities[key]:.2f}")

    real_severities = np.array([v for v in severities.values() if v != -1])
    avg_severity = np.average(real_severities)
    print(f"\nAVG: {avg_severity}")


def load_sam_model():
    checkpoint_path = model_name
    model_type = "vit_h" 
    return sam_model_registry[model_type](checkpoint=checkpoint_path)

def load_image(img_name):
    image_path = f"{input_img_dir}/{img_name}"
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    cv2.resize(image_rgb, (1024, 1024))
    return image_rgb

def load_video(video_name):
    video_path = f"03_HR__20251107_164845_790/{video_name}"
    cap = cv2.VideoCapture(video_path)
    _, frame = cap.read()
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cv2.resize(image_rgb, (1024, 1024))
    return image_rgb

def mask_touches_corner(mask_bool, img_h, img_w):
    """mask_bool: 2-D bool array (H×W) from mask['segmentation']"""
    corners = [(0, 0), (0, img_w-1), (img_h-1, 0), (img_h-1, img_w-1)]
    return any(mask_bool[r, c] for r, c in corners)

def crop_img_by_center(img, percent, img_h, img_w):
    lower, upper = (1 - percent)/2, (1 + percent)/2
    img = img[int(lower*img_h):int(upper*img_h), int(lower*img_w):int(upper*img_w)]
    return img, int(img_h*percent), int(img_w*percent)

def skeletonize_mask(mask_segmentation):
    fish_binary = mask_segmentation.astype(np.uint8) * 255
    fish_binary_bool = fish_binary // 255
    skeleton = skeletonize(fish_binary_bool).astype(np.uint8) * 255

    ys, xs = np.where(skeleton > 0)
    midline_points = np.column_stack((xs, ys))

    return fish_binary, skeleton, midline_points

def rotate_major_axis(midline_points):
    # PCA to align points along major axis
    center = midline_points.mean(axis=0)
    centered = midline_points - center
    U, S, Vt = np.linalg.svd(centered)
    major_axis = Vt[0]
    angle = np.arctan2(major_axis[1], abs(major_axis[0]))

    # Rotate to align major axis with x-axis
    cos, sin = np.cos(-angle), np.sin(-angle)
    rot_matrix = np.array([[cos, sin], [-sin, cos]])
    rotated = centered @ rot_matrix.T

    return rotated, center, cos, sin

def sort_skeleton(rotated):
    # Sort by x-coordinate for polynomial fitting
    sort_idx = np.argsort(rotated[:, 0])
    x_sorted = rotated[sort_idx, 0]
    y_sorted = rotated[sort_idx, 1]

    # Connect head to tail linearly
    x0, y0 = x_sorted[0], y_sorted[0]
    xn, yn = x_sorted[-1], y_sorted[-1]
    lin_connector = np.linspace([x0, y0], [xn, yn], num=100)

    return x_sorted, y_sorted, lin_connector

def fit_poly(x_sorted, y_sorted):
    degree = 4
    coeffs = np.polyfit(x_sorted, y_sorted, degree)
    p = np.poly1d(coeffs)
    print(f"Polynomial coefficients (highest degree first): {coeffs}")

    x_fit = np.linspace(x_sorted.min(), x_sorted.max(), 100)
    y_fit = p(x_fit)

    return x_fit, y_fit

def undo_rotation(fit_rotated, center, cos, sin):
    rot_back = np.array([[cos, -sin], [sin, cos]])
    fit_original = (fit_rotated @ rot_back.T) + center
    return fit_original

def skeletonize_and_fit_fish(fish: FishSkeletonImage):
    """
    Process a binary fish mask:
      - Extract skeleton
      - PCA (align points along major axis)
      - Fit 4th-order polynomial
      - Determine bend severity
    """
    mask_segmentation = fish.mask_segmentation

    # EXTRACT SKELETON
    fish_binary, skeleton, midline_points = skeletonize_mask(mask_segmentation)

    # PCA
    rotated, center, cos, sin = rotate_major_axis(midline_points)

    # POLY FITTING
    x_sorted, y_sorted, lin_connector = sort_skeleton(rotated)
    x_fit, y_fit = fit_poly(x_sorted, y_sorted)
    fit_rotated = np.column_stack((x_fit, y_fit))
    fit_original = undo_rotation(fit_rotated, center, cos, sin)

    # SEVERITY
    severity = curvature_severity(x_fit, y_fit, lin_connector)
    print(f"Severity (degree-4) = {severity:.6f}")

    fish.fish_binary = fish_binary
    fish.skeleton = skeleton
    fish.lin_connector = lin_connector

    fish.x_sorted = x_sorted
    fish.y_sorted = y_sorted
    fish.midline_points = midline_points
    fish.fit_rotated = fit_rotated
    fish.fit_original = fit_original

    fish.severity = severity


def plot_figures(fish: FishSkeletonImage):
    # Draw polynomial midline (blue)
    segmented_image_bgr_poly_fit = fish.segmented_image_bgr.copy()
    fit_points = fish.fit_original.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(segmented_image_bgr_poly_fit, [fit_points], isClosed=False, color=(255, 255, 255), thickness=6)

    x_fit, y_fit = fish.fit_rotated.T

    # Display results
    _, axs = plt.subplots(1, 4, figsize=(20, 5))  # 1 row, 4 cols

    axs[0].imshow(fish.image_rgb)
    axs[0].set_title("Original Image")
    axs[0].axis("off")

    axs[1].imshow(cv2.cvtColor(segmented_image_bgr_poly_fit, cv2.COLOR_BGR2RGB))
    axs[1].set_title("Segmented Fish + Polynomial Midline")
    axs[1].axis("off")

    axs[2].imshow(fish.skeleton, cmap="gray")
    axs[2].imshow(fish.fish_binary, cmap="gray")
    axs[2].scatter(fish.midline_points[:, 0], fish.midline_points[:, 1], c="orange", s=5, alpha=0.5)
    axs[2].set_title("Skeleton Overlayed on Fish Binary")
    axs[2].axis("off")

    axs[3].scatter(fish.x_sorted, fish.y_sorted, c="red", s=5, alpha=0.5, label="Skeleton")
    axs[3].scatter(fish.lin_connector[:, 0], fish.lin_connector[:, 1], s=5, alpha=0.5, c="green", label="Linear Fit")
    axs[3].plot(x_fit, y_fit, "b-", linewidth=2, label=f"Severity: {fish.severity:.3g}")
    axs[3].set_title(f"Poly Fit")
    axs[3].set_ylim(-400, 400)
    axs[3].legend()
    axs[3].grid(True, alpha=0.3)

    # plt.show()
    plt.savefig(f'{output_dir_fits}/{fish.img_name}.png')
    plt.close()

def curvature_severity(x_fit, y_fit, lin_connector):
    integral = np.trapz(np.abs(y_fit - lin_connector[:, 1]), x_fit)
    normalizer = np.hypot(x_fit[-1] - x_fit[0], y_fit[-1] - y_fit[0])

    return integral/normalizer

if __name__ == "__main__":
    main()