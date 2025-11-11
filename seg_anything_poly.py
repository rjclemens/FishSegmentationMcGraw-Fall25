import numpy as np
import cv2
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
import os
from skimage.morphology import skeletonize
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev

# Ensure output directory exists
# img_name = 'well_A6_img01'
# img_name = 'well_E1_img98'
# img_name = 'well_A9_img41'
# img_name = 'well_B3_img53'
# img_name = 'well_G6_img71'
# img_name = 'img03'
# output_dir = f"{img_name}_segmented_masks1"
# os.makedirs(output_dir, exist_ok=True)

def load_sam_model():
    checkpoint_path = "sam_vit_h_4b8939.pth"  
    model_type = "vit_h" 
    return sam_model_registry[model_type](checkpoint=checkpoint_path)

def load_image(img_name):
    image_path = f"ALL_IMGS_LABELED/{img_name}"
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    cv2.resize(image_rgb, (1024, 1024))
    return image_rgb

def mask_touches_corner(mask_bool, img_h, img_w):
    """mask_bool: 2-D bool array (H×W) from mask['segmentation']"""
    # corners = (0,0), (0,W-1), (H-1,0), (H-1,W-1)
    corners = [(0, 0), (0, img_w-1), (img_h-1, 0), (img_h-1, img_w-1)]
    return any(mask_bool[r, c] for r, c in corners)

def main():
    imgs = os.listdir("ALL_IMGS_LABELED")
    for img_name in imgs:
        image_rgb = load_image(img_name)
        sam = load_sam_model()
        img_h, img_w = image_rgb.shape[:2]

        mask_generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=16,           # Low density grid; fewer masks
            pred_iou_thresh=0.8,          # Lower to include fish masks with moderate confidence
            stability_score_thresh=0.8,   # Lower to handle reflections or fuzzy edges
            min_mask_region_area=40000,    # Filter out small noise (e.g., reflections)
            crop_n_layers=0,              
            crop_nms_thresh=0.4,          # Low probability of overlapping masks
            points_per_batch=5           # Adjust for memory constraints if needed
        )

        masks = mask_generator.generate(image_rgb)
        filtered_masks = [
            mask for mask in masks 
            if 30000 < mask['area'] < 120000
            if not mask_touches_corner(mask['segmentation'], img_h, img_w)
            ]

        segmented_image_bgrs = []

        output_dir = f"ALL_IMGS_SEGMENTED/{img_name}_segmented_masks"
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
        
        # Skeletonize mask with highest IoU and stability
        skeletonize_and_fit_fish(img_name, image_rgb, filtered_masks[0]['segmentation'], segmented_image_bgrs[0])


def skeletonize_and_fit_fish(img_name, image_rgb, mask_segmentation, segmented_image_bgr):
    """
    Process a binary fish mask:
      - Extract skeleton
      - PCA (align points along major axis)
      - Fit 2nd-order polynomial

    Args:
        image_rgb (np.ndarray): Original image
        mask (np.ndarray): Binary mask (H, W), bool or uint8
        segmented_image_bgr (np.ndarray): Image of segmented fish

    Returns:
        poly_coeffs: [a, b, c] for y = a*x^2 + b*x + c (or x = a*y^2 + ...)
    """

    # skeletonize binary mask
    fish_binary = mask_segmentation.astype(np.uint8) * 255
    fish_binary_bool = fish_binary // 255
    skeleton = skeletonize(fish_binary_bool).astype(np.uint8) * 255

    # Get all skeleton points (across all segments)
    ys, xs = np.where(skeleton > 0)
    if len(xs) < 10:
        # Fallback to contour points if skeleton is too sparse
        contours, _ = cv2.findContours(fish_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError("No contours found. Check fish_binary.png.")
        fish_contour = max(contours, key=cv2.contourArea)
        contour_points = fish_contour.squeeze()
        step = max(1, len(contour_points) // 50)
        midline_points = contour_points[::step]
        print(f"Using {len(midline_points)} contour points as fallback")
    else:
        midline_points = np.column_stack((xs, ys))
        print(f"Using {len(midline_points)} skeleton points from all segments")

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

    # Sort by x-coordinate for polynomial fitting
    sort_idx = np.argsort(rotated[:, 0])
    x_sorted = rotated[sort_idx, 0]
    y_sorted = rotated[sort_idx, 1]

    # Fit polynomial (degree 2) to interpolate across gaps
    degree = 2
    coeffs = np.polyfit(x_sorted, y_sorted, degree)
    p = np.poly1d(coeffs)
    print(f"Polynomial coefficients (highest degree first): {coeffs}")

    # Generate smooth fitted curve
    x_fit = np.linspace(x_sorted.min(), x_sorted.max(), 100)
    y_fit = p(x_fit)
    fit_rotated = np.column_stack((x_fit, y_fit))

    # Rotate back to original coordinates
    rot_back = np.array([[cos, -sin], [sin, cos]])
    fit_original = (fit_rotated @ rot_back.T) + center

    # Draw polynomial midline (blue)
    segmented_image_bgr_poly_fit = segmented_image_bgr.copy()
    fit_points = fit_original.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(segmented_image_bgr_poly_fit, [fit_points], isClosed=False, color=(255, 255, 255), thickness=6)

    # Save outputs
    cv2.imwrite("fish_segmented_polynomial_fit.png", segmented_image_bgr_poly_fit)
    np.save("polynomial_coefficients.npy", coeffs)
    np.savetxt("midline_points.txt", fit_original, fmt='%d')

    # Display results
    _, axs = plt.subplots(1, 4, figsize=(20, 5))  # 1 row, 4 cols

    axs[0].imshow(image_rgb)
    axs[0].set_title("Original Image")
    axs[0].axis("off")

    axs[1].imshow(cv2.cvtColor(segmented_image_bgr_poly_fit, cv2.COLOR_BGR2RGB))
    axs[1].set_title("Segmented Fish + Polynomial Midline")
    axs[1].axis("off")

    axs[2].imshow(skeleton, cmap="gray")
    axs[2].imshow(fish_binary, cmap="gray")
    axs[2].scatter(midline_points[:, 0], midline_points[:, 1], c="orange", s=1)
    axs[2].set_title("Skeleton Overlayed on Fish Binary")
    axs[2].axis("off")

    axs[3].scatter(x_sorted, y_sorted, c="red", s=5, alpha=0.5, label="Skeleton")
    axs[3].plot(x_fit, y_fit, "b-", linewidth=2, label=f"Severity: {abs(coeffs[0]):.2g}")
    axs[3].set_title(f"Poly Fit")
    axs[3].set_ylim(-200, 200)
    axs[3].legend()
    axs[3].grid(True, alpha=0.3)

    # plt.show()
    plt.savefig(f'ALL_IMGS_FITTED/{img_name}')


def fit_parametric_curve(x, y, s=0, k=3, n_points=200):
    """
    Fit a smooth 2D parametric curve to noisy/scattered points (x, y).
    
    Parameters:
        x, y : array-like, same length
        s : float, smoothing factor (0 = interpolate, >0 = smooth)
        k : int, spline degree (3 = cubic, common choice)
        n_points : int, number of points in output curve
    
    Returns:
        t : array, parameter (can be arc length approximated)
        x_fit, y_fit : smooth fitted curve
        spline : tuple (tck, u) for re-evaluation
        eval_func : callable t -> (x(t), y(t))
    """
    # 1. Parameterize by cumulative arc length (better than index)
    dx = np.diff(x)
    dy = np.diff(y)
    dist = np.sqrt(dx**2 + dy**2)
    t = np.concatenate([[0], np.cumsum(dist)])  # arc length parameter
    t = t / t[-1]  # normalize to [0,1]

    # 2. Fit B-spline (handles loops, asymmetry, sharp turns)
    tck, u = splprep([x, y], u=t, s=s, k=k, per=False)

    # 3. Evaluate on uniform parameter grid
    t_new = np.linspace(0, 1, n_points)
    x_fit, y_fit = splev(t_new, tck)

    # 4. Return callable: t (0..1) -> (x, y)
    def curve_func(t):
        return splev(t, tck)

    return t_new, np.array(x_fit), np.array(y_fit), (tck, u), curve_func

def curve_sharpness(curve_func, n=500):
    t = np.linspace(0, 1, n)
    x, y = curve_func(t)
    kappa = np.abs(np.gradient(np.gradient(x)) * np.gradient(y) - np.gradient(x) * np.gradient(np.gradient(y))) / (np.gradient(x)**2 + np.gradient(y)**2)**1.5
    idx_max = np.nanargmax(kappa)
    t_max = idx_max/n
    print(t_max, kappa[idx_max])
    return t_max, kappa[idx_max]

if __name__ == "__main__":
    main()