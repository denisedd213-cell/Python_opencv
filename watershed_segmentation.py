"""
Watershed Segmentation Module

This module implements image segmentation using the watershed algorithm
to identify and separate touching objects in an image.
"""

import numpy as np
import cv2


# ============================================================================
# Configuration Constants
# ============================================================================

IMAGE_PATH = "touching_objects.png"
THRESHOLD_VALUE = 120
MORPH_KERNEL_SIZE = (3, 3)
MORPH_ITERATIONS = 1
DILATION_ITERATIONS = 3
DISTANCE_RATIO = 0.70
WATERSHED_BOUNDARY_COLOR = (0, 0, 255)  # Red in BGR format


# ============================================================================
# Image Processing Functions
# ============================================================================

def load_and_convert_to_grayscale(image_path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load an image and convert it to grayscale.

    Args:
        image_path (str): Path to the image file.

    Returns:
        tuple: Original BGR image and grayscale image.

    Raises:
        FileNotFoundError: If the image file is not found.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image, gray


def apply_binary_threshold(gray: np.ndarray, threshold_value: int) -> np.ndarray:
    """
    Apply binary thresholding with Otsu's automatic optimization.

    Args:
        gray (np.ndarray): Grayscale image.
        threshold_value (int): Initial threshold value.

    Returns:
        np.ndarray: Binary inverted image.
    """
    _, binary = cv2.threshold(
        gray, threshold_value, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return binary


def remove_noise(binary: np.ndarray, kernel_size: tuple, iterations: int) -> np.ndarray:
    """
    Remove noise using morphological opening (erosion followed by dilation).

    Args:
        binary (np.ndarray): Binary image.
        kernel_size (tuple): Size of the morphological kernel.
        iterations (int): Number of iterations to apply.

    Returns:
        np.ndarray: Denoised binary image.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=iterations)
    return opened


def extract_sure_background(
    opened: np.ndarray, kernel_size: tuple, iterations: int
) -> np.ndarray:
    """
    Extract sure background region through dilation.

    Args:
        opened (np.ndarray): Morphologically opened image.
        kernel_size (tuple): Size of the dilation kernel.
        iterations (int): Number of dilation iterations.

    Returns:
        np.ndarray: Sure background region.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    sure_bg = cv2.dilate(opened, kernel, iterations=iterations)
    return sure_bg


def extract_sure_foreground(opened: np.ndarray, ratio: float) -> np.ndarray:
    """
    Extract sure foreground region using distance transform.

    Args:
        opened (np.ndarray): Morphologically opened image.
        ratio (float): Ratio multiplier for distance transform threshold (0.0-1.0).

    Returns:
        np.ndarray: Sure foreground region as uint8.
    """
    dist_transform = cv2.distanceTransform(opened, cv2.DIST_L2, cv2.DIST_5)
    threshold = ratio * dist_transform.max()
    _, sure_fg = cv2.threshold(dist_transform, threshold, 255, 0)
    return np.uint8(sure_fg)


def calculate_unknown_boundary(sure_bg: np.ndarray, sure_fg: np.ndarray) -> np.ndarray:
    """
    Calculate the unknown boundary region (Sure BG minus Sure FG).

    Args:
        sure_bg (np.ndarray): Sure background region.
        sure_fg (np.ndarray): Sure foreground region.

    Returns:
        np.ndarray: Unknown boundary region.
    """
    unknown = cv2.subtract(sure_bg, sure_fg)
    return unknown


def label_markers(sure_fg: np.ndarray, unknown: np.ndarray) -> np.ndarray:
    """
    Create and label connected components for watershed algorithm.

    Args:
        sure_fg (np.ndarray): Sure foreground region.
        unknown (np.ndarray): Unknown boundary region.

    Returns:
        np.ndarray: Labeled markers for watershed algorithm.
    """
    _, markers = cv2.connectedComponents(sure_fg)

    # Background is labeled 1, not 0
    markers = markers + 1

    # Mark unknown boundaries as 0
    markers[unknown == 255] = 0

    return markers


def apply_watershed(image: np.ndarray, markers: np.ndarray) -> np.ndarray:
    """
    Apply watershed algorithm to segment image.

    Args:
        image (np.ndarray): Original BGR image.
        markers (np.ndarray): Labeled markers.

    Returns:
        np.ndarray: Image with watershed boundaries marked.
    """
    markers = cv2.watershed(image, markers)
    return markers


def highlight_boundaries(image: np.ndarray, markers: np.ndarray, color: tuple) -> np.ndarray:
    """
    Highlight watershed boundaries in the image.

    Args:
        image (np.ndarray): Original BGR image.
        markers (np.ndarray): Watershed markers with boundaries as -1.
        color (tuple): RGB color for boundary lines.

    Returns:
        np.ndarray: Image with highlighted boundaries.
    """
    result = image.copy()
    result[markers == -1] = color
    return result


def display_result(result: np.ndarray, window_name: str = "Segmented Boundaries") -> None:
    """
    Display the segmentation result and wait for user input.

    Args:
        result (np.ndarray): Result image to display.
        window_name (str): Name of the display window.
    """
    cv2.imshow(window_name, result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ============================================================================
# Main Pipeline Function
# ============================================================================

def segment_image_watershed(
    image_path: str,
    threshold_value: int = THRESHOLD_VALUE,
    morph_kernel_size: tuple = MORPH_KERNEL_SIZE,
    morph_iterations: int = MORPH_ITERATIONS,
    dilation_iterations: int = DILATION_ITERATIONS,
    distance_ratio: float = DISTANCE_RATIO,
    boundary_color: tuple = WATERSHED_BOUNDARY_COLOR,
) -> np.ndarray:
    """
    Execute complete watershed segmentation pipeline.

    Args:
        image_path (str): Path to the input image.
        threshold_value (int): Binary threshold value.
        morph_kernel_size (tuple): Morphological kernel size.
        morph_iterations (int): Morphological opening iterations.
        dilation_iterations (int): Background dilation iterations.
        distance_ratio (float): Distance transform ratio multiplier.
        boundary_color (tuple): Color for boundary lines (BGR).

    Returns:
        np.ndarray: Segmented image with highlighted boundaries.
    """
    # Step 1: Load and convert to grayscale
    image, gray = load_and_convert_to_grayscale(image_path)

    # Step 2: Binary thresholding
    binary = apply_binary_threshold(gray, threshold_value)

    # Step 3: Noise removal
    opened = remove_noise(binary, morph_kernel_size, morph_iterations)

    # Step 4: Sure background extraction
    sure_bg = extract_sure_background(opened, morph_kernel_size, dilation_iterations)

    # Step 5 & 6: Sure foreground extraction
    sure_fg = extract_sure_foreground(opened, distance_ratio)

    # Step 7: Unknown boundary calculation
    unknown = calculate_unknown_boundary(sure_bg, sure_fg)

    # Step 8: Marker labeling
    markers = label_markers(sure_fg, unknown)

    # Step 9: Watershed algorithm
    markers = apply_watershed(image, markers)

    # Step 10: Highlight boundaries
    result = highlight_boundaries(image, markers, boundary_color)

    return result


# ============================================================================
# Entry Point
# ============================================================================

def main() -> None:
    """
    Main entry point for the watershed segmentation application.
    """
    try:
        print("Starting watershed segmentation...")
        segmented_image = segment_image_watershed(IMAGE_PATH)
        print("Segmentation complete. Displaying result...")
        display_result(segmented_image)
        print("Done!")
    except FileNotFoundError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


if __name__ == "__main__":
    main()
