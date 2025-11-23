import pygame
import sys
import os
import json
from tkinter import filedialog
import tkinter as tk
from tkinter import simpledialog
from video_extraction import extract_frames_from_video

# SAM-2 imports
try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from hydra import initialize_config_dir, compose
    from hydra.core.global_hydra import GlobalHydra
    import torch
    import numpy as np
    from PIL import Image
    import sam2
    SAM2_AVAILABLE = True
except ImportError:
    SAM2_AVAILABLE = False
    print("Warning: SAM-2 not available. Install segment-anything-2 to use segmentation features.")
    import numpy as np
    from PIL import Image

# Initialize Pygame
pygame.init()

# Window dimensions
WINDOW_WIDTH = 1300
WINDOW_HEIGHT = 700

# Workspace dimensions (black box)
WORKSPACE_WIDTH = 1000
WORKSPACE_HEIGHT = 500

# Stage dimensions (white box)
STAGE_SIZE = 464

# Colors
SHELF_COLOR = (128, 128, 128)  # Midtone grey - the shelf
WORKSPACE_COLOR = (0, 0, 0)  # Black - the workspace
STAGE_COLOR = (255, 255, 255)  # White - the stage
BUTTON_COLOR = (200, 200, 200)  # Light grey for button
BUTTON_TEXT_COLOR = (0, 0, 0)  # Black text

# Create the window
screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
pygame.display.set_caption("Animation Editor")

# Calculate workspace position to center it
workspace_x = (WINDOW_WIDTH - WORKSPACE_WIDTH) // 2
workspace_y = (WINDOW_HEIGHT - WORKSPACE_HEIGHT) // 2

# Calculate stage position (centered vertically, right justified within workspace)
# Stage position relative to workspace (0, 0 is top-left of workspace)
stage_rel_x = WORKSPACE_WIDTH - STAGE_SIZE
stage_rel_y = (WORKSPACE_HEIGHT - STAGE_SIZE) // 2

# Camera/viewport for workspace (zoom and pan)
zoom = 1.0
pan_x = 0.0
pan_y = 0.0
is_panning = False
last_mouse_pos = (0, 0)

# Create a surface for the workspace content
workspace_surface = pygame.Surface((WORKSPACE_WIDTH, WORKSPACE_HEIGHT))

# Button dimensions and position
BUTTON_SIZE = 25
BUTTON_X = 10
BUTTON_Y = 10
LF_BUTTON_X = BUTTON_X + BUTTON_SIZE + 5  # Next to LS button
BUTTON1_X = LF_BUTTON_X + BUTTON_SIZE + 5  # Next to LF button
BUTTON2_X = BUTTON1_X + BUTTON_SIZE + 5  # Next to button 1
# Top shelf F+ and F- buttons (beneath LS button)
F_PLUS_BUTTON_X = BUTTON_X  # Beneath LS button
F_PLUS_BUTTON_Y = BUTTON_Y + BUTTON_SIZE + 5
F_MINUS_BUTTON_X = F_PLUS_BUTTON_X + BUTTON_SIZE + 5  # To the right of F+ button
F_MINUS_BUTTON_Y = F_PLUS_BUTTON_Y
FLIP_H_BUTTON_X = F_MINUS_BUTTON_X + BUTTON_SIZE + 5  # To the right of F- button
FLIP_H_BUTTON_Y = F_PLUS_BUTTON_Y
FLIP_V_BUTTON_X = FLIP_H_BUTTON_X + BUTTON_SIZE + 5  # To the right of flip H button
FLIP_V_BUTTON_Y = F_PLUS_BUTTON_Y
SEGMENT_BUTTON_X = FLIP_V_BUTTON_X + BUTTON_SIZE + 5  # To the right of flip V button
SEGMENT_BUTTON_Y = F_PLUS_BUTTON_Y
TRACK_BUTTON_X = F_PLUS_BUTTON_X  # Underneath F+ button
TRACK_BUTTON_Y = F_PLUS_BUTTON_Y + BUTTON_SIZE + 5
VIDEO_EXTRACT_BUTTON_X = F_MINUS_BUTTON_X  # Below F- button
VIDEO_EXTRACT_BUTTON_Y = F_MINUS_BUTTON_Y + BUTTON_SIZE + 5
MOVE_BUTTON_X = F_MINUS_BUTTON_X  # Below video extract button (same column)
MOVE_BUTTON_Y = VIDEO_EXTRACT_BUTTON_Y + BUTTON_SIZE + 5
BATCH_RESIZE_BUTTON_X = MOVE_BUTTON_X + BUTTON_SIZE + 5  # To the right of MV button
BATCH_RESIZE_BUTTON_Y = MOVE_BUTTON_Y
ANIMATE_BUTTON_SIZE = 32  # Larger size for animate button
# Transfer button position will be set after LOAD_FOLDER_BUTTON is defined
# Button positions will be set after constants are defined

# Stage image
stage_image = None

# Frame images (background) - list of frame objects
frames = []  # Each frame: {'image': pygame.Surface, 'x': float, 'y': float, 'width': float, 'height': float, 'selected': bool}
selected_frame_index = None  # Index of currently selected frame, or None

# Shelf images (top and bottom shelves)
# Top shelf items: {'image': pygame.Surface, 'width': float, 'height': float}
# Bottom shelf items: {'image': pygame.Surface, 'width': float, 'height': float, 'rel_x': float, 'rel_y': float}
#   where rel_x and rel_y are position relative to stage
top_shelf_images = []  # List of shelf items on top shelf
bottom_shelf_images = []  # List of shelf items on bottom shelf
top_shelf_scale_factor = 10.0  # Top shelf images are shrunk by this factor (variable)
bottom_shelf_scale_factor = 10.0  # Bottom shelf images are shrunk by this factor (variable)
selected_shelf = None  # 'top' or 'bottom' or None
selected_shelf_index = None  # Index of selected shelf image
top_shelf_scroll = 0  # Scroll offset for top shelf
bottom_shelf_scroll = 0  # Scroll offset for bottom shelf
TOP_SHELF_MAX_X = 1150  # Maximum x position for top shelf images
BOTTOM_SHELF_MAX_X = 1150  # Maximum x position for bottom shelf images
TOP_SHELF_BOTTOM_Y = 99  # Bottom y position of top shelf
BOTTOM_SHELF_TOP_Y = 601  # Top y position of bottom shelf
SCROLLBAR_X = 1150  # X position of scrollbar (left side starts here)
SCROLLBAR_WIDTH = 40
SCROLLBAR_HEIGHT = 80

# Bottom shelf F+ and F- buttons (on the left side of bottom shelf)
BOTTOM_F_PLUS_BUTTON_X = BUTTON_X  # Same x as other left-side buttons
BOTTOM_F_PLUS_BUTTON_Y = BOTTOM_SHELF_TOP_Y + 5  # Just below the bottom shelf top
BOTTOM_F_MINUS_BUTTON_X = BOTTOM_F_PLUS_BUTTON_X + BUTTON_SIZE + 5  # To the right of bottom F+ button
BOTTOM_F_MINUS_BUTTON_Y = BOTTOM_F_PLUS_BUTTON_Y

# F button to the right of top shelf scrollbar
LOAD_FOLDER_BUTTON_X = SCROLLBAR_X + SCROLLBAR_WIDTH + 5  # To the right of top scrollbar
LOAD_FOLDER_BUTTON_Y = TOP_SHELF_BOTTOM_Y - SCROLLBAR_HEIGHT // 2 - BUTTON_SIZE // 2  # Vertically centered with scrollbar
# Transfer button next to load folder button
TRANSFER_BUTTON_X = LOAD_FOLDER_BUTTON_X + BUTTON_SIZE + 5  # To the right of load folder button
TRANSFER_BUTTON_Y = LOAD_FOLDER_BUTTON_Y
# Polygon tool button on right shelf (below transfer button or in a convenient location)
POLYGON_TOOL_BUTTON_X = TRANSFER_BUTTON_X
POLYGON_TOOL_BUTTON_Y = TRANSFER_BUTTON_Y + BUTTON_SIZE + 5
# A, S and L buttons to the right of bottom shelf scrollbar
ANIMATE_BUTTON_X = SCROLLBAR_X + SCROLLBAR_WIDTH + 5  # To the right of bottom scrollbar
ANIMATE_BUTTON_Y = BOTTOM_SHELF_TOP_Y + SCROLLBAR_HEIGHT // 2 - ANIMATE_BUTTON_SIZE // 2  # Vertically centered with scrollbar
FRAME_STEP_BUTTON_X = ANIMATE_BUTTON_X  # Below animate button (same column)
FRAME_STEP_BUTTON_Y = ANIMATE_BUTTON_Y + ANIMATE_BUTTON_SIZE + 5
FRAME_STEP_BUTTON_SIZE = ANIMATE_BUTTON_SIZE  # Same size as animate button
SAVE_ANIM_BUTTON_X = ANIMATE_BUTTON_X + ANIMATE_BUTTON_SIZE + 5  # Next to animate button
SAVE_ANIM_BUTTON_Y = BOTTOM_SHELF_TOP_Y + SCROLLBAR_HEIGHT // 2 - BUTTON_SIZE // 2  # Vertically centered with scrollbar
LOAD_ANIM_BUTTON_X = SAVE_ANIM_BUTTON_X + BUTTON_SIZE + 5  # Next to save button
LOAD_ANIM_BUTTON_Y = SAVE_ANIM_BUTTON_Y
SAVE_STAGE_BUTTON_X = LOAD_ANIM_BUTTON_X + BUTTON_SIZE + 5  # Next to load animation button
SAVE_STAGE_BUTTON_Y = SAVE_ANIM_BUTTON_Y

# Debug mode
debug_mode = False  # Toggle with F1

# Animation state
is_animating = False
is_frame_step_mode = False  # Frame-by-frame mode
animation_frame_index = 0
animation_timer = 0
animation_fps = 10.0  # Animation frames per second (adjustable)
error_message_timer = 0
ERROR_MESSAGE_DURATION = 3000  # 3 seconds in milliseconds

# Polygon tool state
is_polygon_tool_active = False
polygon_points = []  # List of (x, y) tuples in workspace coordinates
polygon_closed = False  # Whether polygon is closed (last point on first point)
polygon_fixed = False  # Whether polygon is fixed (Enter pressed)
dragging_polygon_point = None  # Index of point being dragged, or None
polygon_point_radius = 2  # Visual radius of polygon points (smaller to avoid line clicks)

# SAM-2 model state
sam2_model = None
sam2_predictor = None
sam2_mask_generator = None

def load_sam2_model(checkpoint_path=None, model_cfg="sam2_hiera_t.yaml"):
    """Load SAM-2 pre-trained model weights"""
    global sam2_model, sam2_predictor, sam2_mask_generator
    
    if not SAM2_AVAILABLE:
        print("SAM-2 is not available. Please install segment-anything-2.")
        return False
    
    try:
        # Default checkpoint paths (user should download these)
        if checkpoint_path is None:
            # Try to find checkpoint in common locations
            possible_paths = [
                "checkpoints/sam2_hiera_tiny.pt",
                "sam2_hiera_tiny.pt",
                os.path.join(os.path.expanduser("~"), "checkpoints", "sam2_hiera_tiny.pt"),
            ]
            checkpoint_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    checkpoint_path = path
                    break
            
            if checkpoint_path is None:
                print("SAM-2 checkpoint not found. Please download from:")
                print("https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt")
                return False
        
        # Build SAM-2 model
        # Use absolute path for checkpoint
        checkpoint_path = os.path.abspath(checkpoint_path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize Hydra with SAM-2 config directory if not already initialized
        sam2_dir = os.path.dirname(sam2.__file__)
        config_dir = os.path.join(sam2_dir, "configs")
        
        # Clear any existing Hydra instance
        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
        
        # Initialize Hydra with the config directory
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            # Config files are in sam2/configs/sam2/sam2_hiera_t.yaml
            # So the config name should be "sam2/sam2_hiera_t" (relative to configs dir)
            config_name = "sam2/sam2_hiera_t"  # Path relative to configs directory
            sam2_model = build_sam2(config_name, checkpoint_path, device=device)
            sam2_predictor = SAM2ImagePredictor(sam2_model)
            sam2_mask_generator = SAM2AutomaticMaskGenerator(sam2_model)
        
        print(f"SAM-2 model loaded successfully from {checkpoint_path}")
        return True
    except Exception as e:
        print(f"Error loading SAM-2 model: {e}")
        import traceback
        traceback.print_exc()
        return False

# Attempt to load SAM-2 model on startup (optional - can be loaded later)
# load_sam2_model()

def segment_image_with_points(pygame_image, control_points, frame):
    """Segment image using control points for precise area selection"""
    try:
        # Convert pygame image to numpy array (RGB)
        img_array = pygame.surfarray.array3d(pygame_image)
        img_array = np.transpose(img_array, (1, 0, 2))
        img_rgb = img_array[:, :, ::-1].astype(np.uint8)
        
        h, w = img_rgb.shape[:2]
        
        # Set image in predictor
        sam2_predictor.set_image(img_rgb)
        
        # Convert control points from workspace coordinates to image coordinates
        # Control points are relative to the frame's position
        frame_x = frame['x']
        frame_y = frame['y']
        frame_w = frame['width']
        frame_h = frame['height']
        
        point_coords = []
        point_labels = []
        
        for cp_x, cp_y, is_positive in control_points:
            # Convert workspace coordinates to image coordinates
            # Points are relative to frame position
            img_x = int((cp_x - frame_x) * (w / frame_w))
            img_y = int((cp_y - frame_y) * (h / frame_h))
            
            # Clamp to image bounds
            img_x = max(0, min(w - 1, img_x))
            img_y = max(0, min(h - 1, img_y))
            
            point_coords.append([img_x, img_y])
            point_labels.append(1 if is_positive else 0)
        
        if len(point_coords) == 0:
            return None
        
        point_coords = np.array(point_coords)
        point_labels = np.array(point_labels)
        
        # Predict masks with control points
        masks, scores, _ = sam2_predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True,
        )
        
        if len(masks) == 0:
            return None
        
        # Use the best mask (highest score)
        best_idx = np.argmax(scores)
        best_mask = masks[best_idx]
        
        # Apply mask to image
        return apply_mask_to_image(pygame_image, best_mask)
        
    except Exception as e:
        print(f"Error in segment_image_with_points: {e}")
        import traceback
        traceback.print_exc()
        return None

def segment_image_subject(pygame_image):
    """Segment the main subject from an image using SAM-2 and return as pygame surface with transparency"""
    global sam2_predictor
    
    if not SAM2_AVAILABLE or sam2_predictor is None:
        print("SAM-2 model not loaded. Please load the model first.")
        return None
    
    try:
        # Convert pygame surface to numpy array (RGB)
        img_array = pygame.surfarray.array3d(pygame_image)
        # Transpose from (width, height, channels) to (height, width, channels)
        img_array = np.transpose(img_array, (1, 0, 2))
        # Convert to RGB (pygame uses different channel order)
        img_rgb = img_array[:, :, ::-1].astype(np.uint8)  # BGR to RGB
        
        h, w = img_rgb.shape[:2]
        
        # Use point-based prediction instead of automatic mask generator
        # This gives us more control and better results for main subjects
        print("Setting image in predictor...")
        sam2_predictor.set_image(img_rgb)
        
        # Try multiple points to find the main subject
        # Start with center point, then try a grid of points
        foreground_points = [
            [w // 2, h // 2],  # Center
            [w // 4, h // 2],  # Left center
            [3 * w // 4, h // 2],  # Right center
            [w // 2, h // 4],  # Top center
            [w // 2, 3 * h // 4],  # Bottom center
        ]
        
        # Background points (corners and edges) to exclude background
        background_points = [
            [10, 10],  # Top-left corner
            [w - 10, 10],  # Top-right corner
            [10, h - 10],  # Bottom-left corner
            [w - 10, h - 10],  # Bottom-right corner
            [w // 2, 10],  # Top edge
            [w // 2, h - 10],  # Bottom edge
            [10, h // 2],  # Left edge
            [w - 10, h // 2],  # Right edge
        ]
        
        all_masks = []
        all_scores = []
        
        print("Generating masks from multiple points with background exclusion...")
        for fg_point in foreground_points:
            # Use foreground point with background exclusion
            point_coords = np.array([fg_point] + background_points[:4])  # Use first 4 background points
            point_labels = np.array([1] + [0] * 4)  # 1 = foreground, 0 = background
            
            masks, scores, _ = sam2_predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=True,
            )
            
            # Use the best mask for this point
            if len(masks) > 0 and len(scores) > 0:
                best_idx = np.argmax(scores)
                all_masks.append(masks[best_idx])
                all_scores.append(scores[best_idx])
        
        # Also try without background points (in case background exclusion is too aggressive)
        print("Trying without background exclusion...")
        for fg_point in foreground_points[:3]:  # Just try center and a couple others
            point_coords = np.array([fg_point])
            point_labels = np.array([1])
            
            masks, scores, _ = sam2_predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=True,
            )
            
            if len(masks) > 0 and len(scores) > 0:
                best_idx = np.argmax(scores)
                all_masks.append(masks[best_idx])
                all_scores.append(scores[best_idx])
        
        if not all_masks:
            print("No masks generated from points")
            return None
        
        masks = [{'segmentation': mask, 'area': np.sum(mask), 'stability_score': score} 
                 for mask, score in zip(all_masks, all_scores)]
        
        if not masks:
            print("No masks generated")
            return None
        
        print(f"Generated {len(masks)} masks")
        
        # Filter and select the best mask (main subject)
        h, w = img_rgb.shape[:2]
        total_pixels = h * w
        
        # Filter out masks that are too small (< 3% of image) - these are likely shadows, small objects, or noise
        # Also filter out masks that are too large (> 80% of image) - these likely include too much background
        min_area = total_pixels * 0.03  # At least 3% of image
        max_area = total_pixels * 0.80  # At most 80% of image (stricter to avoid background)
        
        valid_masks = [m for m in masks if min_area <= m['area'] <= max_area]
        
        if not valid_masks:
            print("No valid masks found in size range, trying with lower threshold...")
            # Fallback: use at least 2% of image
            min_area = total_pixels * 0.02
            valid_masks = [m for m in masks if min_area <= m['area'] <= max_area]
        
        if not valid_masks:
            print("Still no valid masks, using all masks")
            valid_masks = masks
        
        # Select mask with best combination of area, stability, and compactness
        # Prefer masks that are focused on the subject (not including too much background)
        def mask_score(mask_data):
            area_ratio = mask_data['area'] / total_pixels
            stability = mask_data.get('stability_score', 0.5)  # Default if not present
            
            # Calculate compactness (how centered/tight the mask is)
            # Get bounding box of mask
            mask = mask_data['segmentation']
            rows = np.any(mask, axis=1)
            cols = np.any(mask, axis=0)
            if not np.any(rows) or not np.any(cols):
                compactness = 0.0
            else:
                y_min, y_max = np.where(rows)[0][[0, -1]]
                x_min, x_max = np.where(cols)[0][[0, -1]]
                bbox_area = (x_max - x_min + 1) * (y_max - y_min + 1)
                mask_area = np.sum(mask)
                # Compactness: how much of the bounding box is filled (higher = more compact)
                compactness = mask_area / bbox_area if bbox_area > 0 else 0.0
                
                # Also check if mask is reasonably centered
                center_x, center_y = w // 2, h // 2
                bbox_center_x = (x_min + x_max) // 2
                bbox_center_y = (y_min + y_max) // 2
                distance_from_center = np.sqrt((bbox_center_x - center_x)**2 + (bbox_center_y - center_y)**2)
                max_distance = np.sqrt(w**2 + h**2) / 2
                centrality = 1.0 - (distance_from_center / max_distance)  # 1.0 = centered, 0.0 = far from center
            
            # Strongly prefer masks that are 10-50% of image (typical for main subjects)
            if 0.10 <= area_ratio <= 0.50:
                area_score = 1.0
            elif area_ratio < 0.10:
                # Heavily penalize small masks (shadows, small objects)
                area_score = (area_ratio / 0.10) ** 2  # Quadratic penalty
            else:
                # Heavily penalize large masks (likely includes background)
                area_score = max(0.05, (0.80 - area_ratio) / 0.30) ** 2  # Quadratic penalty
            
            # Combine: area (50%), stability (30%), compactness (15%), centrality (5%)
            combined_score = (area_score * 0.5 + 
                            stability * 0.3 + 
                            compactness * 0.15 + 
                            centrality * 0.05)
            
            # Bonus for masks in the sweet spot (15-35% of image) with good compactness
            if 0.15 <= area_ratio <= 0.35 and compactness > 0.6:
                combined_score *= 1.3
            
            # Heavy penalty for masks that are too large (likely background included)
            if area_ratio > 0.60:
                combined_score *= 0.3
            
            return combined_score
        
        # Sort by score and take the best one
        scored_masks = [(mask_score(m), m) for m in valid_masks]
        scored_masks.sort(reverse=True, key=lambda x: x[0])
        
        best_mask_data = scored_masks[0][1]
        best_mask = best_mask_data['segmentation']
        
        area_ratio = best_mask_data['area'] / total_pixels
        print(f"Selected mask: area={best_mask_data['area']} ({area_ratio*100:.1f}% of image), stability={best_mask_data.get('stability_score', 'N/A'):.3f}, score={scored_masks[0][0]:.3f}")
        
        # Also print top 3 for debugging
        if len(scored_masks) > 1:
            print(f"Top 3 masks:")
            for i, (score, mask_data) in enumerate(scored_masks[:3]):
                area_ratio = mask_data['area'] / total_pixels
                print(f"  {i+1}. Area: {mask_data['area']} ({area_ratio*100:.1f}%), Stability: {mask_data.get('stability_score', 'N/A'):.3f}, Score: {score:.3f}")
        
        # Apply mask directly to original pygame image to preserve colors
        # Create a new surface with per-pixel alpha from the original image
        width, height = pygame_image.get_size()
        segmented_surface = pygame.Surface((width, height), pygame.SRCALPHA)
        
        # Get the original image as array (preserving original colors)
        # pygame.surfarray.array3d returns (width, height, 3) for RGB
        img_array = pygame.surfarray.array3d(pygame_image)
        
        # Convert mask to match pygame array format (width, height)
        # best_mask is (height, width) from SAM-2, so we need to transpose it
        mask_transposed = best_mask.T.astype(np.uint8)  # Now (width, height), uint8
        
        # Create RGBA array from original image
        # Reshape to ensure correct dimensions
        rgba_array = np.zeros((width, height, 4), dtype=np.uint8)
        rgba_array[:, :, 0] = img_array[:, :, 0]  # R
        rgba_array[:, :, 1] = img_array[:, :, 1]  # G
        rgba_array[:, :, 2] = img_array[:, :, 2]  # B
        rgba_array[:, :, 3] = mask_transposed * 255  # Alpha from mask (0-255)
        
        # Ensure array is contiguous and correct shape
        rgba_array = np.ascontiguousarray(rgba_array.reshape((width, height, 4)), dtype=np.uint8)
        
        # Verify dimensions match
        if rgba_array.shape != (width, height, 4):
            print(f"Warning: Array shape mismatch. Expected ({width}, {height}, 4), got {rgba_array.shape}")
            rgba_array = rgba_array.reshape((width, height, 4))
        
        # Blit the array to the surface
        try:
            pygame.surfarray.blit_array(segmented_surface, rgba_array)
        except ValueError as e:
            # Fallback: use pixel-by-pixel approach
            print(f"Array blit failed, using pixel-by-pixel approach: {e}")
            for y in range(height):
                for x in range(width):
                    if mask_transposed[x, y]:
                        color = pygame_image.get_at((x, y))
                        color = (color[0], color[1], color[2], int(mask_transposed[x, y] * 255))
                        segmented_surface.set_at((x, y), color)
        
        print("Segmentation complete!")
        return segmented_surface
        
    except Exception as e:
        print(f"Error segmenting image: {e}")
        import traceback
        traceback.print_exc()
        return None

def apply_mask_to_image(pygame_image, mask):
    """Apply a mask to a pygame image and return a new surface with transparency"""
    width, height = pygame_image.get_size()
    segmented_surface = pygame.Surface((width, height), pygame.SRCALPHA)
    
    # Get the original image as array
    img_array = pygame.surfarray.array3d(pygame_image)
    
    # Convert mask to match pygame array format (width, height)
    mask_transposed = mask.T.astype(np.uint8)
    
    # Create RGBA array from original image
    rgba_array = np.zeros((width, height, 4), dtype=np.uint8)
    rgba_array[:, :, 0] = img_array[:, :, 0]  # R
    rgba_array[:, :, 1] = img_array[:, :, 1]  # G
    rgba_array[:, :, 2] = img_array[:, :, 2]  # B
    rgba_array[:, :, 3] = mask_transposed * 255  # Alpha from mask
    
    # Ensure array is contiguous
    rgba_array = np.ascontiguousarray(rgba_array.reshape((width, height, 4)), dtype=np.uint8)
    
    # Blit the array to the surface
    try:
        pygame.surfarray.blit_array(segmented_surface, rgba_array)
    except ValueError:
        # Fallback: pixel-by-pixel
        for y in range(height):
            for x in range(width):
                if mask_transposed[x, y]:
                    color = pygame_image.get_at((x, y))
                    color = (color[0], color[1], color[2], int(mask_transposed[x, y] * 255))
                    segmented_surface.set_at((x, y), color)
    
    return segmented_surface

def create_polygon_mask(polygon_points, frame, target_width, target_height):
    """Create a boolean mask from polygon points for a given frame and target image size"""
    try:
        # Convert polygon points from workspace coordinates to image coordinates
        # Polygon points are relative to the frame's position in workspace
        frame_x = frame['x']
        frame_y = frame['y']
        frame_w = frame['width']
        frame_h = frame['height']
        
        # Scale polygon points to target image size
        scale_x = target_width / frame_w
        scale_y = target_height / frame_h
        
        # Convert polygon points to image coordinates
        image_points = []
        for px, py in polygon_points:
            # Convert from workspace coordinates to frame-relative coordinates
            rel_x = px - frame_x
            rel_y = py - frame_y
            
            # Scale to target image size
            img_x = int(rel_x * scale_x)
            img_y = int(rel_y * scale_y)
            
            # Clamp to image bounds
            img_x = max(0, min(target_width - 1, img_x))
            img_y = max(0, min(target_height - 1, img_y))
            
            image_points.append([img_x, img_y])
        
        if len(image_points) < 3:
            return None
        
        # Create mask using numpy
        mask = np.zeros((target_height, target_width), dtype=bool)
        
        # Use PIL/Pillow to create polygon mask (more reliable)
        try:
            from PIL import ImageDraw
            pil_image = Image.new('L', (target_width, target_height), 0)
            ImageDraw.Draw(pil_image).polygon(image_points, fill=255)
            mask = np.array(pil_image) > 0
        except (ImportError, AttributeError):
            # Fallback: use pygame to draw polygon
            temp_surface = pygame.Surface((target_width, target_height))
            temp_surface.fill((0, 0, 0))
            pygame.draw.polygon(temp_surface, (255, 255, 255), image_points)
            mask_array = pygame.surfarray.array2d(temp_surface)
            mask = mask_array > 0
        
        return mask
    except Exception as e:
        print(f"Error creating polygon mask: {e}")
        import traceback
        traceback.print_exc()
        return None

def segment_with_polygon(pygame_image, polygon_points, frame):
    """Segment an image using a polygon mask"""
    try:
        width, height = pygame_image.get_size()
        
        # Create mask from polygon points
        mask = create_polygon_mask(polygon_points, frame, width, height)
        if mask is None:
            return None
        
        # Apply mask to image
        segmented_surface = apply_mask_to_image(pygame_image, mask)
        return segmented_surface
    except Exception as e:
        print(f"Error segmenting with polygon: {e}")
        import traceback
        traceback.print_exc()
        return None

def track_subject_across_images(reference_image, reference_mask, target_image):
    """Track the subject from reference image to target image using SAM-2"""
    global sam2_predictor
    
    if not SAM2_AVAILABLE or sam2_predictor is None:
        return None
    
    try:
        # Convert target image to RGB
        img_array = pygame.surfarray.array3d(target_image)
        img_array = np.transpose(img_array, (1, 0, 2))
        img_rgb = img_array[:, :, ::-1].astype(np.uint8)
        
        h, w = img_rgb.shape[:2]
        
        # Set target image in predictor
        sam2_predictor.set_image(img_rgb)
        
        # Simple center point approach - same as reference segmentation
        center_point = np.array([[w // 2, h // 2]])
        point_labels = np.array([1])
        masks, scores, _ = sam2_predictor.predict(
            point_coords=center_point,
            point_labels=point_labels,
            multimask_output=True,
        )
        
        if len(masks) > 0 and len(scores) > 0:
            # Use the best mask
            best_idx = np.argmax(scores)
            return masks[best_idx]
        
        return None
        
    except Exception as e:
        print(f"Error tracking subject: {e}")
        import traceback
        traceback.print_exc()
        return None
is_dragging_frame = False
is_resizing_frame = None  # 'top', 'right', 'bottom', 'left', or None
drag_start_pos = (0, 0)
drag_start_frame_pos = (0, 0)
drag_start_frame_size = (0, 0)

# Batch resize mode for bottom shelf images (deprecated - now uses dialog)

# Resize handle size
HANDLE_SIZE = 8

# Initialize font for button text
font = pygame.font.Font(None, 20)

# Main game loop
running = True
clock = pygame.time.Clock()

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # Left mouse button
                mouse_x, mouse_y = event.pos
                
                # Check buttons first (before shelf/workspace click detection)
                button_clicked = False
                
                # Check if upward arrow button is clicked (button 1)
                if (BUTTON1_X <= mouse_x <= BUTTON1_X + BUTTON_SIZE and
                      BUTTON_Y <= mouse_y <= BUTTON_Y + BUTTON_SIZE):
                    # Move selected frame to top shelf
                    if selected_frame_index is not None:
                        frame = frames[selected_frame_index]
                        # Create a copy of the image and store its current size (top shelf only needs scaling)
                        shelf_item = {
                            'image': frame['image'].copy(),
                            'width': frame['width'],
                            'height': frame['height']
                        }
                        top_shelf_images.append(shelf_item)
                    button_clicked = True
                
                # Check if downward arrow button is clicked (button 2)
                elif (BUTTON2_X <= mouse_x <= BUTTON2_X + BUTTON_SIZE and
                      BUTTON_Y <= mouse_y <= BUTTON_Y + BUTTON_SIZE):
                    # Move selected frame to bottom shelf
                    if selected_frame_index is not None:
                        frame = frames[selected_frame_index]
                        # Calculate position relative to stage
                        stage_rel_x = WORKSPACE_WIDTH - STAGE_SIZE
                        stage_rel_y = (WORKSPACE_HEIGHT - STAGE_SIZE) // 2
                        rel_x = frame['x'] - stage_rel_x
                        rel_y = frame['y'] - stage_rel_y
                        # Create a copy of the image and store its current size with default position (top-left of stage)
                        shelf_item = {
                            'image': frame['image'].copy(),
                            'width': frame['width'],
                            'height': frame['height'],
                            'rel_x': 0.0,  # Default: top-left of stage
                            'rel_y': 0.0   # Default: top-left of stage
                        }
                        bottom_shelf_images.append(shelf_item)
                    button_clicked = True
                
                # If arrow button was clicked, skip shelf/workspace detection
                if button_clicked:
                    continue
                
                # Check buttons first (before shelf/workspace detection that might deselect)
                button_clicked_early = False
                
                # Check if move button is clicked (check early to preserve selection)
                if (MOVE_BUTTON_X <= mouse_x <= MOVE_BUTTON_X + BUTTON_SIZE and
                      MOVE_BUTTON_Y <= mouse_y <= MOVE_BUTTON_Y + BUTTON_SIZE):
                    # Show dialog to set top-left position for all bottom shelf images
                    if len(bottom_shelf_images) > 0:
                        root = tk.Tk()
                        root.withdraw()
                        
                        # Get X coordinate
                        x_str = simpledialog.askstring(
                            "Move All Images",
                            "Enter top-left X coordinate (relative to stage):",
                            initialvalue="0"
                        )
                        
                        # Get Y coordinate
                        y_str = None
                        if x_str:
                            y_str = simpledialog.askstring(
                                "Move All Images",
                                "Enter top-left Y coordinate (relative to stage):",
                                initialvalue="0"
                            )
                        
                        root.destroy()
                        
                        if x_str and y_str:
                            try:
                                new_x = float(x_str)
                                new_y = float(y_str)
                                
                                # Apply to all bottom shelf images
                                for shelf_item in bottom_shelf_images:
                                    shelf_item['rel_x'] = new_x
                                    shelf_item['rel_y'] = new_y
                                
                                print(f"Set top-left position for all bottom shelf images: ({new_x:.1f}, {new_y:.1f})")
                            except ValueError:
                                print("Invalid coordinates. Please enter numbers.")
                    else:
                        print("No images on bottom shelf to move")
                    button_clicked_early = True
                
                # Check if transfer button is clicked (transfer all top shelf to bottom shelf)
                elif (TRANSFER_BUTTON_X <= mouse_x <= TRANSFER_BUTTON_X + BUTTON_SIZE and
                      TRANSFER_BUTTON_Y <= mouse_y <= TRANSFER_BUTTON_Y + BUTTON_SIZE):
                    # Transfer all top shelf images to bottom shelf
                    if len(top_shelf_images) > 0:
                        transferred_count = 0
                        for shelf_item in top_shelf_images:
                            # Create a copy for bottom shelf with default position
                            bottom_item = {
                                'image': shelf_item['image'].copy(),
                                'width': shelf_item['width'],
                                'height': shelf_item['height'],
                                'rel_x': 0.0,  # Default: top-left of stage
                                'rel_y': 0.0   # Default: top-left of stage
                            }
                            bottom_shelf_images.append(bottom_item)
                            transferred_count += 1
                        
                        # Clear top shelf
                        top_shelf_images.clear()
                        print(f"Transferred {transferred_count} images from top shelf to bottom shelf")
                    else:
                        print("No images on top shelf to transfer")
                    button_clicked_early = True
                
                # Check if polygon tool button is clicked
                elif (POLYGON_TOOL_BUTTON_X <= mouse_x <= POLYGON_TOOL_BUTTON_X + BUTTON_SIZE and
                      POLYGON_TOOL_BUTTON_Y <= mouse_y <= POLYGON_TOOL_BUTTON_Y + BUTTON_SIZE):
                    # Toggle polygon tool
                    if is_polygon_tool_active:
                        # Deactivating polygon tool - extract polygon region from selected frame
                        if polygon_closed and not polygon_fixed and selected_frame_index is not None and len(polygon_points) >= 3:
                            # Get the selected frame
                            selected_frame = frames[selected_frame_index]
                            
                            print("Extracting polygon region from selected frame...")
                            
                            # Get frame dimensions
                            frame_width, frame_height = selected_frame['image'].get_size()
                            
                            # Convert polygon points from workspace coordinates to image coordinates
                            frame_x = selected_frame['x']
                            frame_y = selected_frame['y']
                            image_points = []
                            for px, py in polygon_points:
                                # Convert from workspace coordinates to frame-relative coordinates
                                rel_x = px - frame_x
                                rel_y = py - frame_y
                                # Clamp to image bounds
                                img_x = max(0, min(frame_width - 1, int(rel_x)))
                                img_y = max(0, min(frame_height - 1, int(rel_y)))
                                image_points.append((img_x, img_y))
                            
                            # Calculate bounding box of polygon points with 2 pixel padding
                            if len(image_points) > 0:
                                min_x = min(p[0] for p in image_points) - 2
                                max_x = max(p[0] for p in image_points) + 2
                                min_y = min(p[1] for p in image_points) - 2
                                max_y = max(p[1] for p in image_points) + 2
                                
                                # Clamp to image bounds
                                min_x = max(0, min_x)
                                min_y = max(0, min_y)
                                max_x = min(frame_width, max_x)
                                max_y = min(frame_height, max_y)
                                
                                # Calculate crop dimensions
                                crop_width = max_x - min_x
                                crop_height = max_y - min_y
                                
                                # Create polygon mask for the selected frame
                                mask = create_polygon_mask(polygon_points, selected_frame, frame_width, frame_height)
                                
                                if mask is not None:
                                    # Apply mask to extract the polygon region
                                    extracted_img = apply_mask_to_image(selected_frame['image'], mask)
                                    
                                    if extracted_img is not None:
                                        # Crop the extracted image to the bounding box
                                        cropped_img = pygame.Surface((crop_width, crop_height), pygame.SRCALPHA)
                                        cropped_img.blit(extracted_img, (0, 0), (min_x, min_y, crop_width, crop_height))
                                        
                                        # Add to bottom shelf with default position
                                        extracted_shelf_item = {
                                            'image': cropped_img,
                                            'width': float(crop_width),
                                            'height': float(crop_height),
                                            'rel_x': 0.0,
                                            'rel_y': 0.0
                                        }
                                        bottom_shelf_images.append(extracted_shelf_item)
                                        print(f"Extracted and cropped polygon region ({crop_width}x{crop_height}) added to bottom shelf!")
                                        
                                        # Lock the polygon
                                        polygon_fixed = True
                                    else:
                                        print("Warning: Failed to apply mask to frame.")
                                else:
                                    print("Warning: Failed to create polygon mask.")
                            else:
                                print("Warning: No polygon points to extract.")
                        else:
                            if not polygon_closed:
                                print("Polygon not closed. Close it first (Press Enter) before deactivating.")
                            elif selected_frame_index is None:
                                print("No frame selected. Select a frame first.")
                            elif len(polygon_points) < 3:
                                print(f"Need at least 3 points. Currently have {len(polygon_points)} points.")
                        is_polygon_tool_active = False
                    else:
                        # Activating polygon tool
                        polygon_points.clear()
                        polygon_closed = False
                        polygon_fixed = False
                        dragging_polygon_point = None
                        is_polygon_tool_active = True
                        print("Polygon tool activated. Click on selected image to add points. Press Enter to close polygon.")
                    button_clicked_early = True
                
                # Check if batch resize button is clicked (check early to preserve selection)
                elif (BATCH_RESIZE_BUTTON_X <= mouse_x <= BATCH_RESIZE_BUTTON_X + BUTTON_SIZE and
                      BATCH_RESIZE_BUTTON_Y <= mouse_y <= BATCH_RESIZE_BUTTON_Y + BUTTON_SIZE):
                    # Show dialog to get new dimensions for batch resize
                    if len(bottom_shelf_images) > 0:
                        root = tk.Tk()
                        root.withdraw()
                        
                        # Get width
                        width_str = simpledialog.askstring(
                            "Batch Resize",
                            "Enter new width (pixels):",
                            initialvalue="100"
                        )
                        
                        # Get height
                        height_str = None
                        if width_str:
                            height_str = simpledialog.askstring(
                                "Batch Resize",
                                "Enter new height (pixels):",
                                initialvalue="100"
                            )
                        
                        root.destroy()
                        
                        if width_str and height_str:
                            try:
                                new_width = float(width_str)
                                new_height = float(height_str)
                                
                                if new_width > 0 and new_height > 0:
                                    # Calculate scale factors from first image (or use 1.0 if no images have size)
                                    if len(bottom_shelf_images) > 0:
                                        first_item = bottom_shelf_images[0]
                                        old_width = first_item['width']
                                        old_height = first_item['height']
                                        
                                        # Calculate scale factors
                                        scale_x = new_width / old_width if old_width > 0 else 1.0
                                        scale_y = new_height / old_height if old_height > 0 else 1.0
                                        
                                        # Apply to all bottom shelf images
                                        for shelf_item in bottom_shelf_images:
                                            shelf_item['width'] = shelf_item['width'] * scale_x
                                            shelf_item['height'] = shelf_item['height'] * scale_y
                                        
                                        print(f"Applied batch resize to all bottom shelf images: new size ({new_width:.1f}, {new_height:.1f}), scale factors ({scale_x:.2f}, {scale_y:.2f})")
                                    else:
                                        print("No images on bottom shelf to resize")
                                else:
                                    print("Dimensions must be greater than 0")
                            except ValueError:
                                print("Invalid dimensions. Please enter numbers.")
                    else:
                        print("No images on bottom shelf to resize")
                    button_clicked_early = True
                
                # Check if animate button is clicked
                if (ANIMATE_BUTTON_X <= mouse_x <= ANIMATE_BUTTON_X + ANIMATE_BUTTON_SIZE and
                      ANIMATE_BUTTON_Y <= mouse_y <= ANIMATE_BUTTON_Y + ANIMATE_BUTTON_SIZE):
                    # Toggle animation
                    if is_animating:
                        is_animating = False
                        animation_frame_index = 0
                        animation_timer = 0
                    else:
                        # Get all bottom shelf items that have position data
                        valid_animation_frames = []
                        for shelf_item in bottom_shelf_images:
                            if 'rel_x' in shelf_item and 'rel_y' in shelf_item:
                                valid_animation_frames.append(shelf_item)
                        
                        if len(valid_animation_frames) > 0:
                            is_animating = True
                            is_frame_step_mode = False  # Exit frame step mode when playing
                            animation_frame_index = 0
                            animation_timer = 0
                        else:
                            # Show error message
                            error_message_timer = ERROR_MESSAGE_DURATION
                    button_clicked_early = True
                
                # Check if frame step button is clicked
                elif (FRAME_STEP_BUTTON_X <= mouse_x <= FRAME_STEP_BUTTON_X + FRAME_STEP_BUTTON_SIZE and
                      FRAME_STEP_BUTTON_Y <= mouse_y <= FRAME_STEP_BUTTON_Y + FRAME_STEP_BUTTON_SIZE):
                    # Enter frame-by-frame mode
                    # Get all bottom shelf items that have position data
                    valid_animation_frames = []
                    for shelf_item in bottom_shelf_images:
                        if 'rel_x' in shelf_item and 'rel_y' in shelf_item:
                            valid_animation_frames.append(shelf_item)
                    
                    if len(valid_animation_frames) > 0:
                        is_frame_step_mode = True
                        is_animating = False  # Stop animation if playing
                        animation_frame_index = 0  # Start at first frame
                        animation_timer = 0
                        print("Frame-by-frame mode: Use Left/Right arrow keys to navigate")
                    else:
                        # Show error message
                        error_message_timer = ERROR_MESSAGE_DURATION
                    button_clicked_early = True
                
                # Check if save animation button is clicked
                elif (SAVE_ANIM_BUTTON_X <= mouse_x <= SAVE_ANIM_BUTTON_X + BUTTON_SIZE and
                      SAVE_ANIM_BUTTON_Y <= mouse_y <= SAVE_ANIM_BUTTON_Y + BUTTON_SIZE):
                    # Get all bottom shelf items that have position data
                    valid_animation_frames = []
                    for shelf_item in bottom_shelf_images:
                        if 'rel_x' in shelf_item and 'rel_y' in shelf_item:
                            valid_animation_frames.append(shelf_item)
                    
                    if len(valid_animation_frames) > 0:
                        # Ask for animation name
                        root = tk.Tk()
                        root.withdraw()
                        animation_name = simpledialog.askstring("Save Animation", "Enter animation name:")
                        root.destroy()
                        
                        if animation_name:
                            # Get application directory
                            app_dir = os.path.dirname(os.path.abspath(__file__))
                            animation_folder = os.path.join(app_dir, animation_name)
                            
                            # Create folder if it doesn't exist
                            os.makedirs(animation_folder, exist_ok=True)
                            
                            # Save each frame and create metadata
                            frames_data = []
                            for i, shelf_item in enumerate(valid_animation_frames):
                                # Scale image to the size it appears in the animation
                                scaled_width = int(shelf_item['width'])
                                scaled_height = int(shelf_item['height'])
                                scaled_image = pygame.transform.scale(shelf_item['image'], 
                                                                     (scaled_width, scaled_height))
                                
                                # Save scaled image
                                frame_filename = f"{animation_name}{i}.png"
                                frame_path = os.path.join(animation_folder, frame_filename)
                                pygame.image.save(scaled_image, frame_path)
                                
                                # Store metadata
                                frame_data = {
                                    'filename': frame_filename,
                                    'width': shelf_item['width'],
                                    'height': shelf_item['height'],
                                    'rel_x': shelf_item.get('rel_x', 0),
                                    'rel_y': shelf_item.get('rel_y', 0)
                                }
                                frames_data.append(frame_data)
                            
                            # Save JSON metadata
                            json_path = os.path.join(animation_folder, f"{animation_name}.json")
                            with open(json_path, 'w') as f:
                                json.dump({
                                    'animation_name': animation_name,
                                    'frame_count': len(frames_data),
                                    'frames': frames_data
                                }, f, indent=2)
                    else:
                        # Show error message
                        error_message_timer = ERROR_MESSAGE_DURATION
                    button_clicked_early = True
                
                # Check if flip horizontal button is clicked
                elif (FLIP_H_BUTTON_X <= mouse_x <= FLIP_H_BUTTON_X + BUTTON_SIZE and
                      FLIP_H_BUTTON_Y <= mouse_y <= FLIP_H_BUTTON_Y + BUTTON_SIZE):
                    # Flip selected frame horizontally
                    if selected_frame_index is not None:
                        frame = frames[selected_frame_index]
                        frame['image'] = pygame.transform.flip(frame['image'], True, False)
                    button_clicked_early = True
                
                # Check if flip vertical button is clicked
                elif (FLIP_V_BUTTON_X <= mouse_x <= FLIP_V_BUTTON_X + BUTTON_SIZE and
                      FLIP_V_BUTTON_Y <= mouse_y <= FLIP_V_BUTTON_Y + BUTTON_SIZE):
                    # Flip selected frame vertically
                    if selected_frame_index is not None:
                        frame = frames[selected_frame_index]
                        frame['image'] = pygame.transform.flip(frame['image'], False, True)
                    button_clicked_early = True
                
                # Check if segment button is clicked
                elif (SEGMENT_BUTTON_X <= mouse_x <= SEGMENT_BUTTON_X + BUTTON_SIZE and
                      SEGMENT_BUTTON_Y <= mouse_y <= SEGMENT_BUTTON_Y + BUTTON_SIZE):
                    # Segment selected frame and add to bottom shelf
                    if selected_frame_index is not None:
                        frame = frames[selected_frame_index]
                        # Load SAM-2 model if not already loaded
                        if sam2_mask_generator is None:
                            print("Loading SAM-2 model...")
                            if not load_sam2_model():
                                print("Failed to load SAM-2 model. Cannot segment image.")
                                button_clicked_early = True
                                continue
                        
                        # Segment the image
                        print("Segmenting image...")
                        segmented_surface = segment_image_subject(frame['image'])
                        
                        if segmented_surface is not None:
                            # Get current frame size
                            current_width = frame['width']
                            current_height = frame['height']
                            
                            # Create shelf item for bottom shelf with default position (top-left of stage)
                            shelf_item = {
                                'image': segmented_surface,
                                'width': float(current_width),
                                'height': float(current_height),
                                'rel_x': 0.0,  # Default: top-left of stage
                                'rel_y': 0.0   # Default: top-left of stage
                            }
                            bottom_shelf_images.append(shelf_item)
                            print("Segmented subject added to bottom shelf!")
                        else:
                            print("Failed to segment image.")
                    else:
                        print("Please select an image in the workspace first.")
                    button_clicked_early = True
                
                # Check if track button is clicked (batch track across top shelf images)
                elif (TRACK_BUTTON_X <= mouse_x <= TRACK_BUTTON_X + BUTTON_SIZE and
                      TRACK_BUTTON_Y <= mouse_y <= TRACK_BUTTON_Y + BUTTON_SIZE):
                    # Track subject from selected workspace image across all top shelf images
                    if selected_frame_index is None:
                        print("Please select a workspace image first to use as reference for tracking.")
                        button_clicked_early = True
                        continue
                    
                    if len(top_shelf_images) == 0:
                        print("No images in top shelf to track.")
                        button_clicked_early = True
                        continue
                    
                    # Load SAM-2 model if not already loaded
                    if sam2_predictor is None:
                        print("Loading SAM-2 model...")
                        if not load_sam2_model():
                            print("Failed to load SAM-2 model. Cannot track images.")
                            button_clicked_early = True
                            continue
                    
                    # Get reference image from selected workspace frame
                    reference_frame = frames[selected_frame_index]
                    reference_image = reference_frame['image']
                    
                    print(f"Tracking subject from selected workspace image across {len(top_shelf_images)} top shelf images...")
                    print("Segmenting selected workspace image as reference...")
                    
                    # Convert reference image to RGB for segmentation
                    img_array = pygame.surfarray.array3d(reference_image)
                    img_array = np.transpose(img_array, (1, 0, 2))
                    img_rgb = img_array[:, :, ::-1].astype(np.uint8)
                    
                    h, w = img_rgb.shape[:2]
                    sam2_predictor.set_image(img_rgb)
                    
                    # Simple center point approach - this was working perfectly before
                    center_point = np.array([[w // 2, h // 2]])
                    point_labels = np.array([1])
                    masks, scores, _ = sam2_predictor.predict(
                        point_coords=center_point,
                        point_labels=point_labels,
                        multimask_output=True,
                    )
                    
                    if len(masks) == 0:
                        print("Failed to segment reference image.")
                        button_clicked_early = True
                        continue
                    
                    # Use best mask from reference image
                    best_idx = np.argmax(scores)
                    reference_mask = masks[best_idx]
                    
                    # Track and segment all top shelf images
                    for i, shelf_item in enumerate(top_shelf_images, start=1):
                        target_image = shelf_item['image']
                        
                        # Track subject to this image
                        tracked_mask = track_subject_across_images(reference_image, reference_mask, target_image)
                        
                        if tracked_mask is not None:
                            # Apply mask to target image
                            segmented = apply_mask_to_image(target_image, tracked_mask)
                            
                            # Add to bottom shelf with default position
                            tracked_shelf_item = {
                                'image': segmented,
                                'width': float(shelf_item['width']),
                                'height': float(shelf_item['height']),
                                'rel_x': 0.0,  # Default: top-left of stage
                                'rel_y': 0.0   # Default: top-left of stage
                            }
                            bottom_shelf_images.append(tracked_shelf_item)
                            print(f"Processed image {i}/{len(top_shelf_images)}")
                        else:
                            print(f"Warning: Failed to track subject in image {i}, skipping...")
                    
                    print(f"Tracking complete! Added {len(bottom_shelf_images)} segmented images to bottom shelf.")
                    button_clicked_early = True
                
                # Check if save stage button is clicked
                elif (SAVE_STAGE_BUTTON_X <= mouse_x <= SAVE_STAGE_BUTTON_X + BUTTON_SIZE and
                      SAVE_STAGE_BUTTON_Y <= mouse_y <= SAVE_STAGE_BUTTON_Y + BUTTON_SIZE):
                    # Capture the stage area with all visible content
                    stage_rel_x = WORKSPACE_WIDTH - STAGE_SIZE
                    stage_rel_y = (WORKSPACE_HEIGHT - STAGE_SIZE) // 2
                    
                    # Create a surface to render the stage at 1:1 scale
                    stage_capture = pygame.Surface((STAGE_SIZE, STAGE_SIZE))
                    stage_capture.fill(STAGE_COLOR)  # White background
                    
                    # Draw stage image if loaded
                    if stage_image:
                        scaled_stage_img = pygame.transform.scale(stage_image, (STAGE_SIZE, STAGE_SIZE))
                        stage_capture.blit(scaled_stage_img, (0, 0))
                    
                    # Draw animation frames if animating or in frame step mode
                    if (is_animating or is_frame_step_mode):
                        valid_animation_frames = []
                        for shelf_item in bottom_shelf_images:
                            if 'rel_x' in shelf_item and 'rel_y' in shelf_item:
                                valid_animation_frames.append(shelf_item)
                        
                        if len(valid_animation_frames) > 0:
                            shelf_item = valid_animation_frames[animation_frame_index]
                            # Calculate position relative to stage
                            anim_rel_x = shelf_item.get('rel_x', 0)
                            anim_rel_y = shelf_item.get('rel_y', 0)
                            anim_w = shelf_item['width']
                            anim_h = shelf_item['height']
                            
                            # Check if animation frame overlaps with stage
                            if (anim_rel_x + anim_w > 0 and anim_rel_x < STAGE_SIZE and
                                anim_rel_y + anim_h > 0 and anim_rel_y < STAGE_SIZE):
                                # Calculate draw position (clamp to stage bounds)
                                draw_x = max(0, int(anim_rel_x))
                                draw_y = max(0, int(anim_rel_y))
                                draw_w = min(anim_w, STAGE_SIZE - draw_x)
                                draw_h = min(anim_h, STAGE_SIZE - draw_y)
                                
                                # Scale and draw animation frame
                                if draw_w > 0 and draw_h > 0:
                                    scaled_anim = pygame.transform.scale(shelf_item['image'], (int(draw_w), int(draw_h)))
                                    stage_capture.blit(scaled_anim, (draw_x, draw_y))
                    
                    # Draw workspace frames that overlap with stage
                    for frame in frames:
                        # Calculate frame position relative to stage
                        frame_rel_x = frame['x'] - stage_rel_x
                        frame_rel_y = frame['y'] - stage_rel_y
                        frame_w = frame['width']
                        frame_h = frame['height']
                        
                        # Check if frame overlaps with stage
                        if (frame_rel_x + frame_w > 0 and frame_rel_x < STAGE_SIZE and
                            frame_rel_y + frame_h > 0 and frame_rel_y < STAGE_SIZE):
                            # Calculate draw position (clamp to stage bounds)
                            draw_x = max(0, int(frame_rel_x))
                            draw_y = max(0, int(frame_rel_y))
                            draw_w = min(frame_w, STAGE_SIZE - draw_x)
                            draw_h = min(frame_h, STAGE_SIZE - draw_y)
                            
                            # Scale and draw frame
                            if draw_w > 0 and draw_h > 0:
                                scaled_frame = pygame.transform.scale(frame['image'], (int(draw_w), int(draw_h)))
                                stage_capture.blit(scaled_frame, (draw_x, draw_y))
                    
                    # Add captured stage to bottom shelf
                    stage_shelf_item = {
                        'image': stage_capture,
                        'width': float(STAGE_SIZE),
                        'height': float(STAGE_SIZE),
                        'rel_x': 0.0,  # Default position at top-left of stage
                        'rel_y': 0.0
                    }
                    bottom_shelf_images.append(stage_shelf_item)
                    print(f"Stage captured and added to bottom shelf!")
                    button_clicked_early = True
                
                # Check if load animation button is clicked
                elif (LOAD_ANIM_BUTTON_X <= mouse_x <= LOAD_ANIM_BUTTON_X + BUTTON_SIZE and
                      LOAD_ANIM_BUTTON_Y <= mouse_y <= LOAD_ANIM_BUTTON_Y + BUTTON_SIZE):
                    # Open folder dialog to load animation
                    root = tk.Tk()
                    root.withdraw()
                    folder_path = filedialog.askdirectory(title="Load Animation Folder")
                    root.destroy()
                    
                    if folder_path:
                        try:
                            # Find JSON file in folder
                            json_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
                            if json_files:
                                json_file = json_files[0]  # Use first JSON file found
                                json_path = os.path.join(folder_path, json_file)
                                
                                # Load JSON metadata
                                with open(json_path, 'r') as f:
                                    animation_data = json.load(f)
                                
                                # Load all frames in order
                                for frame_data in animation_data.get('frames', []):
                                    frame_filename = frame_data['filename']
                                    frame_path = os.path.join(folder_path, frame_filename)
                                    
                                    if os.path.exists(frame_path):
                                        # Load image
                                        loaded_img = pygame.image.load(frame_path)
                                        
                                        # Create shelf item with metadata
                                        shelf_item = {
                                            'image': loaded_img,
                                            'width': float(frame_data.get('width', loaded_img.get_width())),
                                            'height': float(frame_data.get('height', loaded_img.get_height())),
                                            'rel_x': float(frame_data.get('rel_x', 0)),
                                            'rel_y': float(frame_data.get('rel_y', 0))
                                        }
                                        bottom_shelf_images.append(shelf_item)
                        except Exception as e:
                            print(f"Error loading animation: {e}")
                    button_clicked_early = True
                
                # Check if load folder button is clicked
                elif (LOAD_FOLDER_BUTTON_X <= mouse_x <= LOAD_FOLDER_BUTTON_X + BUTTON_SIZE and
                      LOAD_FOLDER_BUTTON_Y <= mouse_y <= LOAD_FOLDER_BUTTON_Y + BUTTON_SIZE):
                    # Open folder dialog to load images
                    root = tk.Tk()
                    root.withdraw()
                    folder_path = filedialog.askdirectory(title="Load Image Folder")
                    root.destroy()
                    
                    if folder_path:
                        try:
                            # Get all image files from folder, sorted by name
                            image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.gif']
                            image_files = []
                            for file in os.listdir(folder_path):
                                if any(file.lower().endswith(ext) for ext in image_extensions):
                                    image_files.append(file)
                            
                            # Sort files by name to ensure consistent order
                            image_files.sort()
                            
                            # Load each image and add to top shelf
                            for image_file in image_files:
                                image_path = os.path.join(folder_path, image_file)
                                try:
                                    loaded_img = pygame.image.load(image_path)
                                    
                                    # Create shelf item for top shelf (only needs image, width, height)
                                    shelf_item = {
                                        'image': loaded_img,
                                        'width': float(loaded_img.get_width()),
                                        'height': float(loaded_img.get_height())
                                    }
                                    top_shelf_images.append(shelf_item)
                                except Exception as e:
                                    print(f"Error loading image {image_file}: {e}")
                        except Exception as e:
                            print(f"Error loading folder: {e}")
                    button_clicked_early = True
                
                # If button was clicked, skip shelf/workspace detection
                if button_clicked_early:
                    continue
                
                # Check if clicking on shelf images
                # Deselect workspace frames first
                for frame in frames:
                    frame['selected'] = False
                selected_frame_index = None
                
                # Check top shelf images (accounting for scroll)
                TOP_SHELF_BOTTOM_Y = 99
                TOP_SHELF_ROW_HEIGHT = 50
                
                # Calculate scroll offset
                total_width = 150
                for shelf_item in top_shelf_images:
                    scaled_width = max(1, int(shelf_item['width'] / top_shelf_scale_factor))
                    total_width += scaled_width + 5
                max_visible_width = TOP_SHELF_MAX_X - 150
                needs_scrolling = total_width > max_visible_width
                if needs_scrolling:
                    max_scroll = total_width - max_visible_width
                    top_shelf_scroll = min(top_shelf_scroll, max_scroll)
                else:
                    top_shelf_scroll = 0
                
                # Check first row (visible area)
                current_x = 150 - top_shelf_scroll
                visible_row_y = TOP_SHELF_BOTTOM_Y
                shelf_clicked = False
                overflow_start_index = None
                
                for i, shelf_item in enumerate(top_shelf_images):
                    scaled_width = max(1, int(shelf_item['width'] / top_shelf_scale_factor))
                    scaled_height = max(1, int(shelf_item['height'] / top_shelf_scale_factor))
                    top_shelf_y = visible_row_y - scaled_height
                    
                    if current_x + scaled_width > TOP_SHELF_MAX_X:
                        overflow_start_index = i
                        break
                    
                    if (current_x <= mouse_x <= current_x + scaled_width and
                        top_shelf_y <= mouse_y <= top_shelf_y + scaled_height):
                        selected_shelf = 'top'
                        selected_shelf_index = i
                        shelf_clicked = True
                        break
                    current_x += scaled_width + 5
                
                # Check overflow row if not clicked and scrolled
                if not shelf_clicked and overflow_start_index is not None and top_shelf_scroll > 0:
                    overflow_row_y = TOP_SHELF_BOTTOM_Y - TOP_SHELF_ROW_HEIGHT
                    current_x = 150
                    for i in range(overflow_start_index, len(top_shelf_images)):
                        shelf_item = top_shelf_images[i]
                        scaled_width = max(1, int(shelf_item['width'] / top_shelf_scale_factor))
                        scaled_height = max(1, int(shelf_item['height'] / top_shelf_scale_factor))
                        overflow_y = overflow_row_y - scaled_height
                        
                        if (current_x <= mouse_x <= current_x + scaled_width and
                            overflow_y <= mouse_y <= overflow_y + scaled_height):
                            selected_shelf = 'top'
                            selected_shelf_index = i
                            shelf_clicked = True
                            break
                        current_x += scaled_width + 5
                        if current_x > TOP_SHELF_MAX_X:
                            break
                
                # Check bottom shelf images if not clicked on top (accounting for scroll)
                if not shelf_clicked:
                    BOTTOM_SHELF_TOP_Y = 601
                    BOTTOM_SHELF_ROW_HEIGHT = 50
                    
                    # Calculate scroll offset
                    bottom_total_width = 150
                    for shelf_item in bottom_shelf_images:
                        scaled_width = max(1, int(shelf_item['width'] / bottom_shelf_scale_factor))
                        bottom_total_width += scaled_width + 5
                    bottom_max_visible_width = BOTTOM_SHELF_MAX_X - 150
                    bottom_needs_scrolling = bottom_total_width > bottom_max_visible_width
                    if bottom_needs_scrolling:
                        bottom_max_scroll = bottom_total_width - bottom_max_visible_width
                        bottom_shelf_scroll = min(bottom_shelf_scroll, bottom_max_scroll)
                    else:
                        bottom_shelf_scroll = 0
                    
                    # Check first row (visible area)
                    current_x = 150 - bottom_shelf_scroll
                    visible_row_y = BOTTOM_SHELF_TOP_Y
                    bottom_overflow_start_index = None
                    
                    for i, shelf_item in enumerate(bottom_shelf_images):
                        scaled_width = max(1, int(shelf_item['width'] / bottom_shelf_scale_factor))
                        scaled_height = max(1, int(shelf_item['height'] / bottom_shelf_scale_factor))
                        bottom_shelf_y = visible_row_y
                        
                        if current_x + scaled_width > BOTTOM_SHELF_MAX_X:
                            bottom_overflow_start_index = i
                            break
                        
                        if (current_x <= mouse_x <= current_x + scaled_width and
                            bottom_shelf_y <= mouse_y <= bottom_shelf_y + scaled_height):
                            selected_shelf = 'bottom'
                            selected_shelf_index = i
                            shelf_clicked = True
                            # Don't enter batch resize mode on left click - only on right click
                            break
                        current_x += scaled_width + 5
                    
                    # Check overflow row if not clicked and scrolled
                    if not shelf_clicked and bottom_overflow_start_index is not None and bottom_shelf_scroll > 0:
                        bottom_overflow_row_y = BOTTOM_SHELF_TOP_Y + BOTTOM_SHELF_ROW_HEIGHT
                        current_x = 150
                        for i in range(bottom_overflow_start_index, len(bottom_shelf_images)):
                            shelf_item = bottom_shelf_images[i]
                            scaled_width = max(1, int(shelf_item['width'] / bottom_shelf_scale_factor))
                            scaled_height = max(1, int(shelf_item['height'] / bottom_shelf_scale_factor))
                            overflow_y = bottom_overflow_row_y
                            
                            if (current_x <= mouse_x <= current_x + scaled_width and
                                overflow_y <= mouse_y <= overflow_y + scaled_height):
                                selected_shelf = 'bottom'
                                selected_shelf_index = i
                                shelf_clicked = True
                                break
                            current_x += scaled_width + 5
                            if current_x > BOTTOM_SHELF_MAX_X:
                                break
                
                # Check if clicking in workspace
                clicking_in_workspace = (workspace_x <= mouse_x <= workspace_x + WORKSPACE_WIDTH and
                                        workspace_y <= mouse_y <= workspace_y + WORKSPACE_HEIGHT)
                
                # If not clicked on shelf and not clicking in workspace, deselect shelf
                # But don't deselect if a button was clicked (button_clicked_early would have caused continue)
                if not shelf_clicked and not clicking_in_workspace and not button_clicked_early:
                    selected_shelf = None
                    selected_shelf_index = None
                
                # Check if top shelf F+ button is clicked
                if (F_PLUS_BUTTON_X <= mouse_x <= F_PLUS_BUTTON_X + BUTTON_SIZE and
                    F_PLUS_BUTTON_Y <= mouse_y <= F_PLUS_BUTTON_Y + BUTTON_SIZE):
                    # Decrease top shelf scale factor (makes images larger)
                    top_shelf_scale_factor = max(1.0, top_shelf_scale_factor - 1.0)
                    button_clicked_early = True
                
                # Check if top shelf F- button is clicked
                elif (F_MINUS_BUTTON_X <= mouse_x <= F_MINUS_BUTTON_X + BUTTON_SIZE and
                      F_MINUS_BUTTON_Y <= mouse_y <= F_MINUS_BUTTON_Y + BUTTON_SIZE):
                    # Increase top shelf scale factor (makes images smaller)
                    top_shelf_scale_factor = max(1.0, top_shelf_scale_factor + 1.0)
                    button_clicked_early = True
                
                # Check if bottom shelf F+ button is clicked
                elif (BOTTOM_F_PLUS_BUTTON_X <= mouse_x <= BOTTOM_F_PLUS_BUTTON_X + BUTTON_SIZE and
                      BOTTOM_F_PLUS_BUTTON_Y <= mouse_y <= BOTTOM_F_PLUS_BUTTON_Y + BUTTON_SIZE):
                    # Decrease bottom shelf scale factor (makes images larger)
                    bottom_shelf_scale_factor = max(1.0, bottom_shelf_scale_factor - 1.0)
                    button_clicked_early = True
                
                # Check if bottom shelf F- button is clicked
                elif (BOTTOM_F_MINUS_BUTTON_X <= mouse_x <= BOTTOM_F_MINUS_BUTTON_X + BUTTON_SIZE and
                      BOTTOM_F_MINUS_BUTTON_Y <= mouse_y <= BOTTOM_F_MINUS_BUTTON_Y + BUTTON_SIZE):
                    # Increase bottom shelf scale factor (makes images smaller)
                    bottom_shelf_scale_factor = max(1.0, bottom_shelf_scale_factor + 1.0)
                    button_clicked_early = True
                
                # Check if video extract button is clicked
                elif (VIDEO_EXTRACT_BUTTON_X <= mouse_x <= VIDEO_EXTRACT_BUTTON_X + BUTTON_SIZE and
                      VIDEO_EXTRACT_BUTTON_Y <= mouse_y <= VIDEO_EXTRACT_BUTTON_Y + BUTTON_SIZE):
                    # Open file dialog to load video
                    root = tk.Tk()
                    root.withdraw()
                    video_path = filedialog.askopenfilename(
                        title="Load Video File",
                        filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.webm")]
                    )
                    root.destroy()
                    
                    if video_path:
                        try:
                            # Ask for frame interval
                            root = tk.Tk()
                            root.withdraw()
                            frame_interval_str = simpledialog.askstring(
                                "Frame Interval",
                                "Extract every Nth frame:\n(1 = all frames, 2 = every other, 4 = every 4th, etc.)",
                                initialvalue="1"
                            )
                            root.destroy()
                            
                            if frame_interval_str:
                                try:
                                    frame_interval = int(frame_interval_str)
                                    if frame_interval < 1:
                                        frame_interval = 1
                                    
                                    # Get video name for output folder
                                    video_name = os.path.splitext(os.path.basename(video_path))[0]
                                    app_dir = os.path.dirname(os.path.abspath(__file__))
                                    output_folder = os.path.join(app_dir, video_name)
                                    
                                    # Extract frames
                                    print(f"Extracting frames from video: {video_path}")
                                    pygame_frames = extract_frames_from_video(video_path, output_folder, frame_interval)
                                    
                                    if pygame_frames:
                                        # Add frames to top shelf
                                        for frame_surface in pygame_frames:
                                            shelf_item = {
                                                'image': frame_surface,
                                                'width': float(frame_surface.get_width()),
                                                'height': float(frame_surface.get_height())
                                            }
                                            top_shelf_images.append(shelf_item)
                                        
                                        print(f"Added {len(pygame_frames)} frames to top shelf!")
                                    else:
                                        print("Failed to extract frames from video.")
                                        
                                except ValueError:
                                    print("Invalid frame interval. Must be a number.")
                        except Exception as e:
                            print(f"Error processing video: {e}")
                            import traceback
                            traceback.print_exc()
                    button_clicked_early = True
                
                # Check if LS button is clicked
                elif (BUTTON_X <= mouse_x <= BUTTON_X + BUTTON_SIZE and
                      BUTTON_Y <= mouse_y <= BUTTON_Y + BUTTON_SIZE):
                    # Open file dialog to load image
                    root = tk.Tk()
                    root.withdraw()  # Hide the main window
                    file_path = filedialog.askopenfilename(
                        title="Load Stage Image",
                        filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.gif")]
                    )
                    root.destroy()
                    
                    if file_path:
                        try:
                            loaded_img = pygame.image.load(file_path)
                            # Scale image to fit stage size
                            stage_image = pygame.transform.scale(loaded_img, (STAGE_SIZE, STAGE_SIZE))
                        except Exception as e:
                            print(f"Error loading image: {e}")
                            stage_image = None
                
                # Check if LF button is clicked
                elif (LF_BUTTON_X <= mouse_x <= LF_BUTTON_X + BUTTON_SIZE and
                      BUTTON_Y <= mouse_y <= BUTTON_Y + BUTTON_SIZE):
                    # Open file dialog to load frame image
                    root = tk.Tk()
                    root.withdraw()
                    file_path = filedialog.askopenfilename(
                        title="Load Frame Image",
                        filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.gif")]
                    )
                    root.destroy()
                    
                    if file_path:
                        try:
                            loaded_img = pygame.image.load(file_path)
                            # Add new frame to list
                            new_frame = {
                                'image': loaded_img,
                                'x': 100.0,
                                'y': 100.0,
                                'width': float(loaded_img.get_width()),
                                'height': float(loaded_img.get_height()),
                                'selected': False
                            }
                            frames.append(new_frame)
                            # Select the newly added frame
                            selected_frame_index = len(frames) - 1
                            frames[selected_frame_index]['selected'] = True
                        except Exception as e:
                            print(f"Error loading image: {e}")
                # Check if clicking on workspace (for frame selection/moving/resizing)
                elif (workspace_x <= mouse_x <= workspace_x + WORKSPACE_WIDTH and
                      workspace_y <= mouse_y <= workspace_y + WORKSPACE_HEIGHT):
                    # Convert mouse position to workspace coordinates
                    ws_mouse_x = (mouse_x - workspace_x) / zoom - pan_x
                    ws_mouse_y = (mouse_y - workspace_y) / zoom - pan_y
                    
                    mouse_ws_x = mouse_x - workspace_x
                    mouse_ws_y = mouse_y - workspace_y
                    
                    # Check if a shelf image is selected - if so, bring it into workspace
                    if selected_shelf is not None and selected_shelf_index is not None:
                        # Get the selected shelf item
                        shelf_list = top_shelf_images if selected_shelf == 'top' else bottom_shelf_images
                        shelf_item = shelf_list[selected_shelf_index]
                        
                        # Calculate stage position
                        stage_rel_x = WORKSPACE_WIDTH - STAGE_SIZE
                        stage_rel_y = (WORKSPACE_HEIGHT - STAGE_SIZE) // 2
                        
                        # Create a new frame from the shelf image
                        if selected_shelf == 'bottom' and 'rel_x' in shelf_item:
                            # Bottom shelf: restore position relative to stage
                            new_frame = {
                                'image': shelf_item['image'].copy(),
                                'x': stage_rel_x + shelf_item['rel_x'],
                                'y': stage_rel_y + shelf_item['rel_y'],
                                'width': shelf_item['width'],
                                'height': shelf_item['height'],
                                'selected': True
                            }
                        else:
                            # Top shelf: center at click position
                            new_frame = {
                                'image': shelf_item['image'].copy(),
                                'x': ws_mouse_x - shelf_item['width'] / 2,  # Center at click position
                                'y': ws_mouse_y - shelf_item['height'] / 2,
                                'width': shelf_item['width'],
                                'height': shelf_item['height'],
                                'selected': True
                            }
                        frames.append(new_frame)
                        selected_frame_index = len(frames) - 1
                        
                        # Deselect shelf image
                        selected_shelf = None
                        selected_shelf_index = None
                        # Skip frame selection logic since we just added a frame
                    else:
                        # Normal workspace frame selection
                        # Deselect all frames and shelf images first
                        for frame in frames:
                            frame['selected'] = False
                        selected_frame_index = None
                        selected_shelf = None
                        selected_shelf_index = None
                        
                        # Check frames in reverse order (top to bottom) to select the topmost one
                        clicked_frame = None
                        clicked_frame_index = None
                        handle_clicked = None
                        
                        for i in range(len(frames) - 1, -1, -1):
                            frame = frames[i]
                            transformed_frame_x = (frame['x'] + pan_x) * zoom
                            transformed_frame_y = (frame['y'] + pan_y) * zoom
                            transformed_frame_w = frame['width'] * zoom
                            transformed_frame_h = frame['height'] * zoom
                            
                            handle_half = HANDLE_SIZE / 2
                            handle_threshold = HANDLE_SIZE
                            
                            # Check each handle
                            top_handle_y = transformed_frame_y
                            right_handle_x = transformed_frame_x + transformed_frame_w
                            bottom_handle_y = transformed_frame_y + transformed_frame_h
                            left_handle_x = transformed_frame_x
                            mid_x = transformed_frame_x + transformed_frame_w / 2
                            mid_y = transformed_frame_y + transformed_frame_h / 2
                            
                            # Check handles first
                            if abs(mouse_ws_x - mid_x) < handle_threshold and abs(mouse_ws_y - top_handle_y) < handle_threshold:
                                handle_clicked = 'top'
                                clicked_frame = frame
                                clicked_frame_index = i
                                break
                            elif abs(mouse_ws_x - right_handle_x) < handle_threshold and abs(mouse_ws_y - mid_y) < handle_threshold:
                                handle_clicked = 'right'
                                clicked_frame = frame
                                clicked_frame_index = i
                                break
                            elif abs(mouse_ws_x - mid_x) < handle_threshold and abs(mouse_ws_y - bottom_handle_y) < handle_threshold:
                                handle_clicked = 'bottom'
                                clicked_frame = frame
                                clicked_frame_index = i
                                break
                            elif abs(mouse_ws_x - left_handle_x) < handle_threshold and abs(mouse_ws_y - mid_y) < handle_threshold:
                                handle_clicked = 'left'
                                clicked_frame = frame
                                clicked_frame_index = i
                                break
                            # Check if clicking on frame itself
                            elif (transformed_frame_x <= mouse_ws_x <= transformed_frame_x + transformed_frame_w and
                                  transformed_frame_y <= mouse_ws_y <= transformed_frame_y + transformed_frame_h):
                                clicked_frame = frame
                                clicked_frame_index = i
                                break
                        
                        if clicked_frame:
                            clicked_frame['selected'] = True
                            selected_frame_index = clicked_frame_index
                            
                            # If polygon tool is active, check if we should add a point instead of dragging/resizing
                            if is_polygon_tool_active and not polygon_fixed:
                                # Check if clicking on the frame (use workspace coordinates)
                                frame = clicked_frame
                                if (frame['x'] <= ws_mouse_x <= frame['x'] + frame['width'] and
                                    frame['y'] <= ws_mouse_y <= frame['y'] + frame['height']):
                                    # Check if clicking on an existing polygon point
                                    point_threshold = (polygon_point_radius * 3) / zoom  # Larger threshold for easier clicking
                                    point_clicked = False
                                    for i, (px, py) in enumerate(polygon_points):
                                        if abs(ws_mouse_x - px) < point_threshold and abs(ws_mouse_y - py) < point_threshold:
                                            # Start dragging this point
                                            dragging_polygon_point = i
                                            point_clicked = True
                                            is_dragging_frame = False
                                            is_resizing_frame = None
                                            print(f"Started dragging polygon point {i}")
                                            break
                                    
                                    # If not clicking on a point, check if clicking on a line segment (if polygon is closed)
                                    if not point_clicked and polygon_closed and len(polygon_points) >= 3:
                                        # Check if clicking near any line segment
                                        line_threshold = 5.0 / zoom  # Distance threshold for clicking on a line (smaller to avoid accidental clicks)
                                        line_clicked = False
                                        insert_index = None
                                        
                                        # Check all line segments
                                        for i in range(len(polygon_points)):
                                            # Get line segment endpoints
                                            p1_x, p1_y = polygon_points[i]
                                            p2_x, p2_y = polygon_points[(i + 1) % len(polygon_points)]
                                            
                                            # Calculate distance from click point to line segment
                                            # Vector from p1 to p2
                                            dx = p2_x - p1_x
                                            dy = p2_y - p1_y
                                            line_length_sq = dx * dx + dy * dy
                                            
                                            if line_length_sq > 0:
                                                # Vector from p1 to click point
                                                t = ((ws_mouse_x - p1_x) * dx + (ws_mouse_y - p1_y) * dy) / line_length_sq
                                                t = max(0, min(1, t))  # Clamp to [0, 1]
                                                
                                                # Closest point on line segment
                                                closest_x = p1_x + t * dx
                                                closest_y = p1_y + t * dy
                                                
                                                # Distance from click to closest point on line
                                                dist_sq = (ws_mouse_x - closest_x) ** 2 + (ws_mouse_y - closest_y) ** 2
                                                dist = (dist_sq) ** 0.5
                                                
                                                if dist < line_threshold:
                                                    # Clicked on this line segment - insert point here
                                                    insert_index = i + 1
                                                    line_clicked = True
                                                    break
                                        
                                        if line_clicked:
                                            # Insert new point at the clicked location on the line
                                            polygon_points.insert(insert_index, (ws_mouse_x, ws_mouse_y))
                                            is_dragging_frame = False
                                            is_resizing_frame = None
                                            print(f"Added new point on line segment at ({ws_mouse_x:.1f}, {ws_mouse_y:.1f}). Total points: {len(polygon_points)}")
                                        else:
                                            # Not clicking on a line, check if clicking on first point to close polygon
                                            first_px, first_py = polygon_points[0]
                                            if abs(ws_mouse_x - first_px) < point_threshold and abs(ws_mouse_y - first_py) < point_threshold:
                                                # Already closed, do nothing
                                                is_dragging_frame = False
                                                is_resizing_frame = None
                                            else:
                                                # Clicked somewhere else, do nothing
                                                is_dragging_frame = False
                                                is_resizing_frame = None
                                    elif not point_clicked and len(polygon_points) >= 3:
                                        # Polygon not closed yet, check if clicking on first point to close
                                        first_px, first_py = polygon_points[0]
                                        if abs(ws_mouse_x - first_px) < point_threshold and abs(ws_mouse_y - first_py) < point_threshold:
                                            # Close the polygon
                                            polygon_closed = True
                                            is_dragging_frame = False
                                            is_resizing_frame = None
                                            print("Polygon closed! Press Enter to fix it, or drag points to adjust.")
                                        else:
                                            # Add new point
                                            polygon_points.append((ws_mouse_x, ws_mouse_y))
                                            is_dragging_frame = False
                                            is_resizing_frame = None
                                            print(f"Added polygon point {len(polygon_points)} at ({ws_mouse_x:.1f}, {ws_mouse_y:.1f}). Total points: {len(polygon_points)}")
                                    elif not point_clicked:
                                        # Add new point
                                        polygon_points.append((ws_mouse_x, ws_mouse_y))
                                        is_dragging_frame = False
                                        is_resizing_frame = None
                                        print(f"Added polygon point {len(polygon_points)} at ({ws_mouse_x:.1f}, {ws_mouse_y:.1f}). Total points: {len(polygon_points)}")
                                else:
                                    # Clicked outside frame bounds, allow normal dragging/resizing
                                    is_dragging_frame = (handle_clicked is None)
                                    is_resizing_frame = handle_clicked
                                    drag_start_pos = (mouse_x, mouse_y)
                                    drag_start_frame_pos = (clicked_frame['x'], clicked_frame['y'])
                                    drag_start_frame_size = (clicked_frame['width'], clicked_frame['height'])
                            else:
                                is_dragging_frame = (handle_clicked is None)
                                is_resizing_frame = handle_clicked
                                drag_start_pos = (mouse_x, mouse_y)
                                drag_start_frame_pos = (clicked_frame['x'], clicked_frame['y'])
                                drag_start_frame_size = (clicked_frame['width'], clicked_frame['height'])
            elif event.button == 2:  # Middle mouse button
                is_panning = True
                last_mouse_pos = event.pos
        
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:  # Left mouse button
                is_dragging_frame = False
                is_resizing_frame = None
                dragging_polygon_point = None  # Release polygon point when mouse button is released
            elif event.button == 2:  # Middle mouse button
                is_panning = False
        
        elif event.type == pygame.MOUSEMOTION:
            if is_panning:
                # Calculate pan delta
                dx = event.pos[0] - last_mouse_pos[0]
                dy = event.pos[1] - last_mouse_pos[1]
                pan_x += dx / zoom
                pan_y += dy / zoom
                last_mouse_pos = event.pos
            elif dragging_polygon_point is not None and is_polygon_tool_active and not polygon_fixed:
                # Move polygon point
                mouse_x, mouse_y = event.pos
                mouse_ws_x = (mouse_x - workspace_x) / zoom - pan_x
                mouse_ws_y = (mouse_y - workspace_y) / zoom - pan_y
                polygon_points[dragging_polygon_point] = (mouse_ws_x, mouse_ws_y)
            elif is_dragging_frame and selected_frame_index is not None:
                # Move selected frame
                frame = frames[selected_frame_index]
                dx = (event.pos[0] - drag_start_pos[0]) / zoom
                dy = (event.pos[1] - drag_start_pos[1]) / zoom
                frame['x'] = drag_start_frame_pos[0] + dx
                frame['y'] = drag_start_frame_pos[1] + dy
            elif is_resizing_frame and selected_frame_index is not None:
                # Resize selected frame
                frame = frames[selected_frame_index]
                dx = (event.pos[0] - drag_start_pos[0]) / zoom
                dy = (event.pos[1] - drag_start_pos[1]) / zoom
                
                if is_resizing_frame == 'top':
                    frame['height'] = max(10, drag_start_frame_size[1] - dy)
                    frame['y'] = drag_start_frame_pos[1] + (drag_start_frame_size[1] - frame['height'])
                elif is_resizing_frame == 'right':
                    frame['width'] = max(10, drag_start_frame_size[0] + dx)
                elif is_resizing_frame == 'bottom':
                    frame['height'] = max(10, drag_start_frame_size[1] + dy)
                elif is_resizing_frame == 'left':
                    frame['width'] = max(10, drag_start_frame_size[0] - dx)
                    frame['x'] = drag_start_frame_pos[0] + (drag_start_frame_size[0] - frame['width'])
        
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_d:
                # Delete polygon point while dragging it (D key)
                if dragging_polygon_point is not None and is_polygon_tool_active and not polygon_fixed:
                    if len(polygon_points) > 3:  # Keep at least 3 points
                        deleted_point = polygon_points.pop(dragging_polygon_point)
                        dragging_polygon_point = None
                        print(f"Deleted polygon point. Remaining points: {len(polygon_points)}")
                        # If we had 3 points and now have 2, polygon is no longer closed
                        if len(polygon_points) < 3:
                            polygon_closed = False
                    else:
                        print("Cannot delete point - polygon needs at least 3 points")
            elif event.key == pygame.K_DELETE:
                if selected_frame_index is not None:
                    # Delete selected frame
                    frames.pop(selected_frame_index)
                    selected_frame_index = None
                elif selected_shelf is not None and selected_shelf_index is not None:
                    # Delete selected shelf image
                    if selected_shelf == 'top':
                        top_shelf_images.pop(selected_shelf_index)
                    else:
                        bottom_shelf_images.pop(selected_shelf_index)
                    selected_shelf = None
                    selected_shelf_index = None
            elif event.key == pygame.K_LEFT:
                if is_frame_step_mode:
                    # Step backward through animation frames
                    valid_animation_frames = []
                    for shelf_item in bottom_shelf_images:
                        if 'rel_x' in shelf_item and 'rel_y' in shelf_item:
                            valid_animation_frames.append(shelf_item)
                    
                    if len(valid_animation_frames) > 0:
                        animation_frame_index = (animation_frame_index - 1) % len(valid_animation_frames)
                        print(f"Frame {animation_frame_index + 1}/{len(valid_animation_frames)}")
                elif selected_shelf is not None and selected_shelf_index is not None:
                    # Shift shelf image left (swap with previous)
                    shelf_list = top_shelf_images if selected_shelf == 'top' else bottom_shelf_images
                    if selected_shelf_index > 0:
                        shelf_list[selected_shelf_index], shelf_list[selected_shelf_index - 1] = \
                            shelf_list[selected_shelf_index - 1], shelf_list[selected_shelf_index]
                        selected_shelf_index -= 1
            elif event.key == pygame.K_RIGHT:
                if is_frame_step_mode:
                    # Step forward through animation frames
                    valid_animation_frames = []
                    for shelf_item in bottom_shelf_images:
                        if 'rel_x' in shelf_item and 'rel_y' in shelf_item:
                            valid_animation_frames.append(shelf_item)
                    
                    if len(valid_animation_frames) > 0:
                        animation_frame_index = (animation_frame_index + 1) % len(valid_animation_frames)
                        print(f"Frame {animation_frame_index + 1}/{len(valid_animation_frames)}")
                elif selected_shelf is not None and selected_shelf_index is not None:
                    # Shift shelf image right (swap with next)
                    shelf_list = top_shelf_images if selected_shelf == 'top' else bottom_shelf_images
                    if selected_shelf_index < len(shelf_list) - 1:
                        shelf_list[selected_shelf_index], shelf_list[selected_shelf_index + 1] = \
                            shelf_list[selected_shelf_index + 1], shelf_list[selected_shelf_index]
                        selected_shelf_index += 1
            elif event.key == pygame.K_UP:
                # Increase animation FPS
                animation_fps = min(60.0, animation_fps + 1.0)
            elif event.key == pygame.K_DOWN:
                # Decrease animation FPS
                animation_fps = max(1.0, animation_fps - 1.0)
            elif event.key == pygame.K_F1:
                # Toggle debug mode
                debug_mode = not debug_mode
                print(f"Debug mode: {'ON' if debug_mode else 'OFF'}")
            elif event.key == pygame.K_RETURN or event.key == pygame.K_KP_ENTER:
                # Close polygon
                if is_polygon_tool_active and not polygon_fixed:
                    if not polygon_closed:
                        # Close the polygon by connecting last point to first point
                        if len(polygon_points) >= 3:
                            polygon_closed = True
                            print(f"Polygon closed with {len(polygon_points)} points! Click polygon tool button to lock it.")
                        else:
                            print(f"Need at least 3 points to close polygon. Currently have {len(polygon_points)} points.")
                    else:
                        print("Polygon is already closed. Click polygon tool button to lock it.")
        
        elif event.type == pygame.MOUSEWHEEL:
            mouse_x, mouse_y = pygame.mouse.get_pos()
            
            # Check if mouse is over top shelf scrollbar area
            TOP_SHELF_BOTTOM_Y = 99
            if (SCROLLBAR_X <= mouse_x <= SCROLLBAR_X + SCROLLBAR_WIDTH and
                TOP_SHELF_BOTTOM_Y - SCROLLBAR_HEIGHT <= mouse_y <= TOP_SHELF_BOTTOM_Y):
                # Scroll top shelf
                scroll_amount = event.y * 20  # Scroll speed
                top_shelf_scroll = max(0, top_shelf_scroll - scroll_amount)
            # Check if mouse is over bottom shelf scrollbar area
            BOTTOM_SHELF_TOP_Y = 601
            if (SCROLLBAR_X <= mouse_x <= SCROLLBAR_X + SCROLLBAR_WIDTH and
                BOTTOM_SHELF_TOP_Y <= mouse_y <= BOTTOM_SHELF_TOP_Y + SCROLLBAR_HEIGHT):
                # Scroll bottom shelf
                scroll_amount = event.y * 20  # Scroll speed
                bottom_shelf_scroll = max(0, bottom_shelf_scroll - scroll_amount)
            # Check if mouse is over workspace
            elif (workspace_x <= mouse_x <= workspace_x + WORKSPACE_WIDTH and
                workspace_y <= mouse_y <= workspace_y + WORKSPACE_HEIGHT):
                
                # Get mouse position relative to workspace
                rel_x = (mouse_x - workspace_x) / zoom - pan_x
                rel_y = (mouse_y - workspace_y) / zoom - pan_y
                
                # Zoom in/out
                zoom_factor = 1.1 if event.y > 0 else 1 / 1.1
                new_zoom = zoom * zoom_factor
                
                # Clamp zoom (optional: set min/max zoom limits)
                new_zoom = max(0.1, min(10.0, new_zoom))
                
                # Adjust pan to zoom towards mouse position
                pan_x = (mouse_x - workspace_x) / new_zoom - rel_x
                pan_y = (mouse_y - workspace_y) / new_zoom - rel_y
                
                zoom = new_zoom
    
    # Get valid animation frames (all bottom shelf items with position data)
    valid_animation_frames = []
    for shelf_item in bottom_shelf_images:
        if 'rel_x' in shelf_item and 'rel_y' in shelf_item:
            valid_animation_frames.append(shelf_item)
    
    # Update animation
    if is_animating and len(valid_animation_frames) > 0:
        # Calculate frame duration from FPS (milliseconds per frame)
        animation_frame_duration = 1000.0 / animation_fps
        animation_timer += clock.get_time()
        if animation_timer >= animation_frame_duration:
            animation_timer = 0
            animation_frame_index = (animation_frame_index + 1) % len(valid_animation_frames)
    elif is_animating and len(valid_animation_frames) == 0:
        # Stop animation if no valid frames
        is_animating = False
        animation_frame_index = 0
        animation_timer = 0
    
    # Update error message timer
    if error_message_timer > 0:
        error_message_timer -= clock.get_time()
        if error_message_timer < 0:
            error_message_timer = 0
    
    # Fill shelf (grey background)
    screen.fill(SHELF_COLOR)
    
    # Draw top shelf images (above workspace)
    # Bottom of top shelf images always at y=99
    TOP_SHELF_BOTTOM_Y = 99
    TOP_SHELF_ROW_HEIGHT = 50  # Height for second row when overflow
    
    # Calculate total width needed for all images
    total_width = 150  # Start with padding
    for shelf_item in top_shelf_images:
        scaled_width = max(1, int(shelf_item['width'] / top_shelf_scale_factor))
        total_width += scaled_width + 5
    
    # Calculate if we need scrolling
    max_visible_width = TOP_SHELF_MAX_X - 150
    needs_scrolling = total_width > max_visible_width
    
    # Calculate max scroll (how far we can scroll)
    if needs_scrolling:
        max_scroll = total_width - max_visible_width
        top_shelf_scroll = min(top_shelf_scroll, max_scroll)
    else:
        top_shelf_scroll = 0
        max_scroll = 0
    
    # Draw images on first row (visible area)
    current_x = 150 - top_shelf_scroll  # Apply scroll offset
    visible_row_y = TOP_SHELF_BOTTOM_Y
    overflow_start_index = None
    
    for i, shelf_item in enumerate(top_shelf_images):
        scaled_width = max(1, int(shelf_item['width'] / top_shelf_scale_factor))
        scaled_height = max(1, int(shelf_item['height'] / top_shelf_scale_factor))
        top_shelf_y = visible_row_y - scaled_height
        
        # Check if this image would go past the max x position
        if current_x + scaled_width > TOP_SHELF_MAX_X:
            overflow_start_index = i
            break
        
        # Only draw if visible (within bounds)
        if current_x + scaled_width > 0 and current_x < TOP_SHELF_MAX_X:
            scaled_img = pygame.transform.scale(shelf_item['image'], (scaled_width, scaled_height))
            screen.blit(scaled_img, (current_x, top_shelf_y))
            # Draw outline (blue if selected, black otherwise)
            outline_color = (0, 0, 255) if (selected_shelf == 'top' and selected_shelf_index == i) else (0, 0, 0)
            pygame.draw.rect(screen, outline_color, 
                            (current_x, top_shelf_y, scaled_width, scaled_height), 2)
        
        current_x += scaled_width + 5
    
    # Draw overflow images on second row if scrolled
    if overflow_start_index is not None and top_shelf_scroll > 0:
        overflow_row_y = TOP_SHELF_BOTTOM_Y - TOP_SHELF_ROW_HEIGHT
        current_x = 150  # Start position for overflow row
        for i in range(overflow_start_index, len(top_shelf_images)):
            shelf_item = top_shelf_images[i]
            scaled_width = max(1, int(shelf_item['width'] / top_shelf_scale_factor))
            scaled_height = max(1, int(shelf_item['height'] / top_shelf_scale_factor))
            overflow_y = overflow_row_y - scaled_height
            
            # Only draw if visible
            if current_x + scaled_width > 0 and current_x < TOP_SHELF_MAX_X:
                scaled_img = pygame.transform.scale(shelf_item['image'], (scaled_width, scaled_height))
                screen.blit(scaled_img, (current_x, overflow_y))
                # Draw outline (blue if selected, black otherwise)
                outline_color = (0, 0, 255) if (selected_shelf == 'top' and selected_shelf_index == i) else (0, 0, 0)
                pygame.draw.rect(screen, outline_color, 
                                (current_x, overflow_y, scaled_width, scaled_height), 2)
            
            current_x += scaled_width + 5
            if current_x > TOP_SHELF_MAX_X:
                break
    
    # Draw top shelf scrollbar (always visible)
    scrollbar_y = TOP_SHELF_BOTTOM_Y - SCROLLBAR_HEIGHT
    # Draw scrollbar background
    pygame.draw.rect(screen, (200, 200, 200), 
                    (SCROLLBAR_X, scrollbar_y, SCROLLBAR_WIDTH, SCROLLBAR_HEIGHT))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (SCROLLBAR_X, scrollbar_y, SCROLLBAR_WIDTH, SCROLLBAR_HEIGHT), 1)
    
    # Draw scrollbar thumb if scrolling is needed
    if needs_scrolling and max_scroll > 0:
        thumb_height = max(20, int(SCROLLBAR_HEIGHT * (max_visible_width / total_width)))
        thumb_y = scrollbar_y + int((SCROLLBAR_HEIGHT - thumb_height) * (top_shelf_scroll / max_scroll))
        pygame.draw.rect(screen, (100, 100, 100), 
                        (SCROLLBAR_X + 4, thumb_y, SCROLLBAR_WIDTH - 8, thumb_height))
    
    # Draw bottom shelf images (below workspace)
    # Top of bottom shelf images always at y=601
    BOTTOM_SHELF_TOP_Y = 601
    BOTTOM_SHELF_ROW_HEIGHT = 50  # Height for second row when overflow
    
    # Calculate total width needed for all bottom shelf images
    bottom_total_width = 150  # Start with padding
    for shelf_item in bottom_shelf_images:
        scaled_width = max(1, int(shelf_item['width'] / bottom_shelf_scale_factor))
        bottom_total_width += scaled_width + 5
    
    # Calculate if we need scrolling for bottom shelf
    bottom_max_visible_width = BOTTOM_SHELF_MAX_X - 150
    bottom_needs_scrolling = bottom_total_width > bottom_max_visible_width
    
    # Calculate max scroll for bottom shelf
    if bottom_needs_scrolling:
        bottom_max_scroll = bottom_total_width - bottom_max_visible_width
        bottom_shelf_scroll = min(bottom_shelf_scroll, bottom_max_scroll)
    else:
        bottom_shelf_scroll = 0
        bottom_max_scroll = 0
    
    # Draw images on first row (visible area)
    current_x = 150 - bottom_shelf_scroll  # Apply scroll offset
    visible_row_y = BOTTOM_SHELF_TOP_Y
    bottom_overflow_start_index = None
    
    for i, shelf_item in enumerate(bottom_shelf_images):
        scaled_width = max(1, int(shelf_item['width'] / bottom_shelf_scale_factor))
        scaled_height = max(1, int(shelf_item['height'] / bottom_shelf_scale_factor))
        bottom_shelf_y = visible_row_y
        
        # Check if this image would go past the max x position
        if current_x + scaled_width > BOTTOM_SHELF_MAX_X:
            bottom_overflow_start_index = i
            break
        
        # Only draw if visible (within bounds)
        if current_x + scaled_width > 0 and current_x < BOTTOM_SHELF_MAX_X:
            scaled_img = pygame.transform.scale(shelf_item['image'], (scaled_width, scaled_height))
            screen.blit(scaled_img, (current_x, bottom_shelf_y))
            # Draw outline (blue if selected, black otherwise)
            outline_color = (0, 0, 255) if (selected_shelf == 'bottom' and selected_shelf_index == i) else (0, 0, 0)
            pygame.draw.rect(screen, outline_color, 
                            (current_x, bottom_shelf_y, scaled_width, scaled_height), 2)
        
        current_x += scaled_width + 5
    
    # Draw overflow images on second row if scrolled
    if bottom_overflow_start_index is not None and bottom_shelf_scroll > 0:
        bottom_overflow_row_y = BOTTOM_SHELF_TOP_Y + BOTTOM_SHELF_ROW_HEIGHT
        current_x = 150  # Start position for overflow row
        for i in range(bottom_overflow_start_index, len(bottom_shelf_images)):
            shelf_item = bottom_shelf_images[i]
            scaled_width = max(1, int(shelf_item['width'] / bottom_shelf_scale_factor))
            scaled_height = max(1, int(shelf_item['height'] / bottom_shelf_scale_factor))
            overflow_y = bottom_overflow_row_y
            
            # Only draw if visible
            if current_x + scaled_width > 0 and current_x < BOTTOM_SHELF_MAX_X:
                scaled_img = pygame.transform.scale(shelf_item['image'], (scaled_width, scaled_height))
                screen.blit(scaled_img, (current_x, overflow_y))
                # Draw outline (blue if selected, black otherwise)
                outline_color = (0, 0, 255) if (selected_shelf == 'bottom' and selected_shelf_index == i) else (0, 0, 0)
                pygame.draw.rect(screen, outline_color, 
                                (current_x, overflow_y, scaled_width, scaled_height), 2)
            
            current_x += scaled_width + 5
            if current_x > BOTTOM_SHELF_MAX_X:
                break
    
    # Draw bottom shelf scrollbar (always visible)
    bottom_scrollbar_y = BOTTOM_SHELF_TOP_Y
    # Draw scrollbar background
    pygame.draw.rect(screen, (200, 200, 200), 
                    (SCROLLBAR_X, bottom_scrollbar_y, SCROLLBAR_WIDTH, SCROLLBAR_HEIGHT))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (SCROLLBAR_X, bottom_scrollbar_y, SCROLLBAR_WIDTH, SCROLLBAR_HEIGHT), 1)
    
    # Draw scrollbar thumb if scrolling is needed
    if bottom_needs_scrolling and bottom_max_scroll > 0:
        thumb_height = max(20, int(SCROLLBAR_HEIGHT * (bottom_max_visible_width / bottom_total_width)))
        thumb_y = bottom_scrollbar_y + int((SCROLLBAR_HEIGHT - thumb_height) * (bottom_shelf_scroll / bottom_max_scroll))
        pygame.draw.rect(screen, (100, 100, 100), 
                        (SCROLLBAR_X + 4, thumb_y, SCROLLBAR_WIDTH - 8, thumb_height))
    
    # Clear workspace surface
    workspace_surface.fill(WORKSPACE_COLOR)
    
    # Draw stage on workspace surface (with zoom and pan transformations)
    # Transform stage coordinates
    transformed_stage_x = (stage_rel_x + pan_x) * zoom
    transformed_stage_y = (stage_rel_y + pan_y) * zoom
    transformed_stage_size = STAGE_SIZE * zoom
    
    # Only draw if visible within workspace bounds
    if (transformed_stage_x + transformed_stage_size > 0 and 
        transformed_stage_x < WORKSPACE_WIDTH and
        transformed_stage_y + transformed_stage_size > 0 and 
        transformed_stage_y < WORKSPACE_HEIGHT):
        # Draw stage background
        pygame.draw.rect(workspace_surface, STAGE_COLOR, 
                        (transformed_stage_x, transformed_stage_y, 
                         transformed_stage_size, transformed_stage_size))
        
        # Draw stage image if loaded (always draw this first)
        if stage_image:
            scaled_image = pygame.transform.scale(stage_image, 
                                                  (int(transformed_stage_size), 
                                                   int(transformed_stage_size)))
            workspace_surface.blit(scaled_image, 
                                  (transformed_stage_x, transformed_stage_y))
        
        # Draw animation frames on top of stage image if animating or in frame step mode
        if (is_animating or is_frame_step_mode) and len(valid_animation_frames) > 0:
            # Draw current animation frame on stage
            shelf_item = valid_animation_frames[animation_frame_index]
            # Calculate position on stage using stored relative position
            # rel_x and rel_y are relative to stage position in workspace coordinates
            anim_x = stage_rel_x + shelf_item.get('rel_x', 0)
            anim_y = stage_rel_y + shelf_item.get('rel_y', 0)
            anim_w = shelf_item['width']
            anim_h = shelf_item['height']
            
            # Transform animation frame coordinates (same transformation as stage)
            # Apply pan and zoom to match workspace view
            transformed_anim_x = (anim_x + pan_x) * zoom
            transformed_anim_y = (anim_y + pan_y) * zoom
            transformed_anim_w = anim_w * zoom
            transformed_anim_h = anim_h * zoom
            
            # Draw animation frame if visible within workspace bounds
            # This ensures it's drawn even when zoomed/panned
            if (transformed_anim_x + transformed_anim_w > 0 and 
                transformed_anim_x < WORKSPACE_WIDTH and
                transformed_anim_y + transformed_anim_h > 0 and 
                transformed_anim_y < WORKSPACE_HEIGHT):
                # Scale image to transformed size
                scaled_anim = pygame.transform.scale(shelf_item['image'], 
                                                     (int(transformed_anim_w), 
                                                      int(transformed_anim_h)))
                workspace_surface.blit(scaled_anim, 
                                     (transformed_anim_x, transformed_anim_y))
        
        # Draw error message on top if showing
        if error_message_timer > 0:
            error_font = pygame.font.Font(None, 48)
            error_text = error_font.render("nothing on stage", True, (255, 0, 0))
            error_text_rect = error_text.get_rect(center=(transformed_stage_x + transformed_stage_size // 2,
                                                          transformed_stage_y + transformed_stage_size // 2))
            workspace_surface.blit(error_text, error_text_rect)
    
    # Draw all frame images (in front of stage)
    for i, frame in enumerate(frames):
        transformed_frame_x = (frame['x'] + pan_x) * zoom
        transformed_frame_y = (frame['y'] + pan_y) * zoom
        transformed_frame_w = frame['width'] * zoom
        transformed_frame_h = frame['height'] * zoom
        
        # Only draw if visible within workspace bounds
        if (transformed_frame_x + transformed_frame_w > 0 and 
            transformed_frame_x < WORKSPACE_WIDTH and
            transformed_frame_y + transformed_frame_h > 0 and 
            transformed_frame_y < WORKSPACE_HEIGHT):
            # Draw frame image
            scaled_frame = pygame.transform.scale(frame['image'], 
                                                  (int(transformed_frame_w), 
                                                   int(transformed_frame_h)))
            workspace_surface.blit(scaled_frame, 
                                  (transformed_frame_x, transformed_frame_y))
            
            # Draw red outline if selected
            if frame['selected']:
                pygame.draw.rect(workspace_surface, (255, 0, 0), 
                               (transformed_frame_x, transformed_frame_y, 
                                transformed_frame_w, transformed_frame_h), 2)
                
                # Draw resize handles at midpoints
                mid_x = transformed_frame_x + transformed_frame_w / 2
                mid_y = transformed_frame_y + transformed_frame_h / 2
                handle_half = HANDLE_SIZE / 2
                
                # Top handle
                pygame.draw.rect(workspace_surface, (255, 0, 0), 
                               (mid_x - handle_half, transformed_frame_y - handle_half, 
                                HANDLE_SIZE, HANDLE_SIZE))
                # Right handle
                pygame.draw.rect(workspace_surface, (255, 0, 0), 
                               (transformed_frame_x + transformed_frame_w - handle_half, 
                                mid_y - handle_half, HANDLE_SIZE, HANDLE_SIZE))
                # Bottom handle
                pygame.draw.rect(workspace_surface, (255, 0, 0), 
                               (mid_x - handle_half, 
                                transformed_frame_y + transformed_frame_h - handle_half, 
                                HANDLE_SIZE, HANDLE_SIZE))
                # Left handle
                pygame.draw.rect(workspace_surface, (255, 0, 0), 
                               (transformed_frame_x - handle_half, mid_y - handle_half, 
                                HANDLE_SIZE, HANDLE_SIZE))
                
                # Draw polygon if polygon tool is active and this is the selected frame
                # Check both selected_frame_index and frame['selected'] to handle cases where visual selection exists
                frame_is_selected = (i == selected_frame_index) or (frame['selected'] and selected_frame_index is None)
                if is_polygon_tool_active and frame_is_selected and len(polygon_points) > 0:
                    # Transform polygon points to screen coordinates (same transformation as frame)
                    transformed_poly_points = []
                    for px, py in polygon_points:
                        transformed_px = (px + pan_x) * zoom
                        transformed_py = (py + pan_y) * zoom
                        transformed_poly_points.append((int(transformed_px), int(transformed_py)))
                    
                    # Draw lines between consecutive points
                    if len(transformed_poly_points) > 1:
                        for j in range(len(transformed_poly_points) - 1):
                            pygame.draw.line(workspace_surface, (255, 0, 0), 
                                           transformed_poly_points[j], 
                                           transformed_poly_points[j + 1], 2)
                        
                        # If polygon is closed, draw line from last to first point
                        if polygon_closed:
                            pygame.draw.line(workspace_surface, (255, 0, 0), 
                                           transformed_poly_points[-1], 
                                           transformed_poly_points[0], 2)
                    
                    # Draw polygon points (make them more visible) - draw even if only one point
                    for j, (px, py) in enumerate(transformed_poly_points):
                        # First point is slightly larger if polygon is closed
                        point_radius = max(1, int(polygon_point_radius * zoom))  # Minimum 1 pixel
                        if j == 0 and polygon_closed:
                            point_radius = max(2, int(point_radius * 1.2))  # Slightly larger when closed
                        # Draw filled circle (bright red)
                        pygame.draw.circle(workspace_surface, (255, 0, 0), 
                                         (px, py), point_radius)
                        # Draw black outline (thicker)
                        pygame.draw.circle(workspace_surface, (0, 0, 0), 
                                         (px, py), point_radius, 2)
    
    # Draw LS button on shelf
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (BUTTON_X, BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (BUTTON_X, BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    button_text = font.render("LS", True, BUTTON_TEXT_COLOR)
    text_rect = button_text.get_rect(center=(BUTTON_X + BUTTON_SIZE // 2, 
                                             BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(button_text, text_rect)
    
    # Draw F+ button (beneath LS button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (F_PLUS_BUTTON_X, F_PLUS_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (F_PLUS_BUTTON_X, F_PLUS_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    f_plus_text = font.render("F+", True, BUTTON_TEXT_COLOR)
    f_plus_text_rect = f_plus_text.get_rect(center=(F_PLUS_BUTTON_X + BUTTON_SIZE // 2, 
                                                     F_PLUS_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(f_plus_text, f_plus_text_rect)
    
    # Draw animate button (to the right of bottom shelf scrollbar) - 32x32 with red triangle
    animate_button_color = (255, 200, 200) if is_animating else BUTTON_COLOR
    pygame.draw.rect(screen, animate_button_color, 
                    (ANIMATE_BUTTON_X, ANIMATE_BUTTON_Y, ANIMATE_BUTTON_SIZE, ANIMATE_BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (ANIMATE_BUTTON_X, ANIMATE_BUTTON_Y, ANIMATE_BUTTON_SIZE, ANIMATE_BUTTON_SIZE), 1)  # Border
    # Draw big red triangle pointing right, outlined in black
    triangle_points = [
        (ANIMATE_BUTTON_X + 6, ANIMATE_BUTTON_Y + 6),  # Left top
        (ANIMATE_BUTTON_X + 6, ANIMATE_BUTTON_Y + ANIMATE_BUTTON_SIZE - 6),  # Left bottom
        (ANIMATE_BUTTON_X + ANIMATE_BUTTON_SIZE - 6, ANIMATE_BUTTON_Y + ANIMATE_BUTTON_SIZE // 2),  # Right point (center)
    ]
    pygame.draw.polygon(screen, (255, 0, 0), triangle_points)  # Red fill
    pygame.draw.polygon(screen, (0, 0, 0), triangle_points, 2)  # Black outline
    
    # Draw frame step button (below animate button) - 32x32 with red arrow and vertical line
    frame_step_button_color = (255, 200, 200) if is_frame_step_mode else BUTTON_COLOR
    pygame.draw.rect(screen, frame_step_button_color, 
                    (FRAME_STEP_BUTTON_X, FRAME_STEP_BUTTON_Y, FRAME_STEP_BUTTON_SIZE, FRAME_STEP_BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (FRAME_STEP_BUTTON_X, FRAME_STEP_BUTTON_Y, FRAME_STEP_BUTTON_SIZE, FRAME_STEP_BUTTON_SIZE), 1)  # Border
    # Draw vertical line (pause indicator) on the left
    pygame.draw.line(screen, (255, 0, 0), 
                    (FRAME_STEP_BUTTON_X + 8, FRAME_STEP_BUTTON_Y + 6), 
                    (FRAME_STEP_BUTTON_X + 8, FRAME_STEP_BUTTON_Y + FRAME_STEP_BUTTON_SIZE - 6), 3)  # Red vertical line
    pygame.draw.line(screen, (255, 0, 0), 
                    (FRAME_STEP_BUTTON_X + 12, FRAME_STEP_BUTTON_Y + 6), 
                    (FRAME_STEP_BUTTON_X + 12, FRAME_STEP_BUTTON_Y + FRAME_STEP_BUTTON_SIZE - 6), 3)  # Red vertical line
    # Draw red triangle pointing right on the right side
    step_triangle_points = [
        (FRAME_STEP_BUTTON_X + 18, FRAME_STEP_BUTTON_Y + 8),  # Left top
        (FRAME_STEP_BUTTON_X + 18, FRAME_STEP_BUTTON_Y + FRAME_STEP_BUTTON_SIZE - 8),  # Left bottom
        (FRAME_STEP_BUTTON_X + FRAME_STEP_BUTTON_SIZE - 6, FRAME_STEP_BUTTON_Y + FRAME_STEP_BUTTON_SIZE // 2),  # Right point (center)
    ]
    pygame.draw.polygon(screen, (255, 0, 0), step_triangle_points)  # Red fill
    pygame.draw.polygon(screen, (0, 0, 0), step_triangle_points, 2)  # Black outline
    
    # Draw save animation button (next to animate button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (SAVE_ANIM_BUTTON_X, SAVE_ANIM_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (SAVE_ANIM_BUTTON_X, SAVE_ANIM_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    save_text = font.render("S", True, BUTTON_TEXT_COLOR)
    save_text_rect = save_text.get_rect(center=(SAVE_ANIM_BUTTON_X + BUTTON_SIZE // 2, 
                                                SAVE_ANIM_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(save_text, save_text_rect)
    
    # Draw load animation button (next to save button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (LOAD_ANIM_BUTTON_X, LOAD_ANIM_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (LOAD_ANIM_BUTTON_X, LOAD_ANIM_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    load_text = font.render("L", True, BUTTON_TEXT_COLOR)
    load_text_rect = load_text.get_rect(center=(LOAD_ANIM_BUTTON_X + BUTTON_SIZE // 2, 
                                                LOAD_ANIM_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(load_text, load_text_rect)
    
    # Draw save stage button (next to load animation button) - yellow background
    pygame.draw.rect(screen, (255, 255, 0),  # Yellow background
                    (SAVE_STAGE_BUTTON_X, SAVE_STAGE_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (SAVE_STAGE_BUTTON_X, SAVE_STAGE_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    save_stage_text = font.render("SS", True, (0, 0, 0))  # Black text on yellow
    save_stage_text_rect = save_stage_text.get_rect(center=(SAVE_STAGE_BUTTON_X + BUTTON_SIZE // 2, 
                                                            SAVE_STAGE_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(save_stage_text, save_stage_text_rect)
    
    # Draw load folder button (next to load animation button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (LOAD_FOLDER_BUTTON_X, LOAD_FOLDER_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (LOAD_FOLDER_BUTTON_X, LOAD_FOLDER_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    load_folder_text = font.render("F", True, BUTTON_TEXT_COLOR)
    load_folder_text_rect = load_folder_text.get_rect(center=(LOAD_FOLDER_BUTTON_X + BUTTON_SIZE // 2, 
                                                              LOAD_FOLDER_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(load_folder_text, load_folder_text_rect)
    
    # Draw transfer button (next to load folder button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (TRANSFER_BUTTON_X, TRANSFER_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (TRANSFER_BUTTON_X, TRANSFER_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    transfer_text = font.render("T→", True, BUTTON_TEXT_COLOR)
    transfer_text_rect = transfer_text.get_rect(center=(TRANSFER_BUTTON_X + BUTTON_SIZE // 2, 
                                                         TRANSFER_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(transfer_text, transfer_text_rect)
    
    # Draw polygon tool button (below transfer button)
    polygon_button_color = (255, 200, 200) if is_polygon_tool_active else BUTTON_COLOR
    pygame.draw.rect(screen, polygon_button_color, 
                    (POLYGON_TOOL_BUTTON_X, POLYGON_TOOL_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (POLYGON_TOOL_BUTTON_X, POLYGON_TOOL_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    # Draw a simple polygon shape on the button (triangle as example)
    poly_points = [
        (POLYGON_TOOL_BUTTON_X + BUTTON_SIZE // 2, POLYGON_TOOL_BUTTON_Y + 6),  # Top
        (POLYGON_TOOL_BUTTON_X + 6, POLYGON_TOOL_BUTTON_Y + BUTTON_SIZE - 6),  # Bottom left
        (POLYGON_TOOL_BUTTON_X + BUTTON_SIZE - 6, POLYGON_TOOL_BUTTON_Y + BUTTON_SIZE - 6),  # Bottom right
    ]
    pygame.draw.polygon(screen, (255, 0, 0), poly_points, 2)  # Red outline, unfilled
    
    # Draw F- button (to the right of F+ button) - TOP SHELF ONLY
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (F_MINUS_BUTTON_X, F_MINUS_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (F_MINUS_BUTTON_X, F_MINUS_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    f_minus_text = font.render("F-", True, BUTTON_TEXT_COLOR)
    f_minus_text_rect = f_minus_text.get_rect(center=(F_MINUS_BUTTON_X + BUTTON_SIZE // 2, 
                                                       F_MINUS_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(f_minus_text, f_minus_text_rect)
    
    # Draw bottom shelf F+ button (to the right of bottom scrollbar)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (BOTTOM_F_PLUS_BUTTON_X, BOTTOM_F_PLUS_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (BOTTOM_F_PLUS_BUTTON_X, BOTTOM_F_PLUS_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    bottom_f_plus_text = font.render("F+", True, BUTTON_TEXT_COLOR)
    bottom_f_plus_text_rect = bottom_f_plus_text.get_rect(center=(BOTTOM_F_PLUS_BUTTON_X + BUTTON_SIZE // 2, 
                                                                   BOTTOM_F_PLUS_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(bottom_f_plus_text, bottom_f_plus_text_rect)
    
    # Draw bottom shelf F- button (to the right of bottom F+ button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (BOTTOM_F_MINUS_BUTTON_X, BOTTOM_F_MINUS_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (BOTTOM_F_MINUS_BUTTON_X, BOTTOM_F_MINUS_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    bottom_f_minus_text = font.render("F-", True, BUTTON_TEXT_COLOR)
    bottom_f_minus_text_rect = bottom_f_minus_text.get_rect(center=(BOTTOM_F_MINUS_BUTTON_X + BUTTON_SIZE // 2, 
                                                                     BOTTOM_F_MINUS_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(bottom_f_minus_text, bottom_f_minus_text_rect)
    
    # Draw video extract button (below F- button) with jagged saw pattern
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (VIDEO_EXTRACT_BUTTON_X, VIDEO_EXTRACT_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (VIDEO_EXTRACT_BUTTON_X, VIDEO_EXTRACT_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    
    # Draw jagged saw pattern (grey with black outline)
    saw_points = []
    num_teeth = 4
    tooth_width = BUTTON_SIZE / num_teeth
    for i in range(num_teeth * 2 + 1):
        x = VIDEO_EXTRACT_BUTTON_X + (i * tooth_width / 2)
        if i % 2 == 0:
            y = VIDEO_EXTRACT_BUTTON_Y + BUTTON_SIZE // 4  # Top
        else:
            y = VIDEO_EXTRACT_BUTTON_Y + 3 * BUTTON_SIZE // 4  # Bottom
        saw_points.append((x, y))
    
    # Draw filled saw pattern
    if len(saw_points) > 2:
        pygame.draw.polygon(screen, (150, 150, 150), saw_points)  # Grey fill
        pygame.draw.lines(screen, (0, 0, 0), False, saw_points, 1)  # Black outline
    
    # Draw move button (below video extract button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (MOVE_BUTTON_X, MOVE_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (MOVE_BUTTON_X, MOVE_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    # Draw "MV" text for Move
    move_text = font.render("MV", True, BUTTON_TEXT_COLOR)
    move_text_rect = move_text.get_rect(center=(MOVE_BUTTON_X + BUTTON_SIZE // 2, 
                                                 MOVE_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(move_text, move_text_rect)
    
    # Draw batch resize button (to the right of move button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (BATCH_RESIZE_BUTTON_X, BATCH_RESIZE_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (BATCH_RESIZE_BUTTON_X, BATCH_RESIZE_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    # Draw "BR" text for Batch Resize
    batch_resize_text = font.render("BR", True, BUTTON_TEXT_COLOR)
    batch_resize_text_rect = batch_resize_text.get_rect(center=(BATCH_RESIZE_BUTTON_X + BUTTON_SIZE // 2, 
                                                               BATCH_RESIZE_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(batch_resize_text, batch_resize_text_rect)
    
    # Draw flip horizontal button (to the right of F- button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (FLIP_H_BUTTON_X, FLIP_H_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (FLIP_H_BUTTON_X, FLIP_H_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    flip_h_text = font.render("H", True, BUTTON_TEXT_COLOR)
    flip_h_text_rect = flip_h_text.get_rect(center=(FLIP_H_BUTTON_X + BUTTON_SIZE // 2, 
                                                     FLIP_H_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(flip_h_text, flip_h_text_rect)
    
    # Draw flip vertical button (to the right of flip H button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (FLIP_V_BUTTON_X, FLIP_V_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (FLIP_V_BUTTON_X, FLIP_V_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    flip_v_text = font.render("V", True, BUTTON_TEXT_COLOR)
    flip_v_text_rect = flip_v_text.get_rect(center=(FLIP_V_BUTTON_X + BUTTON_SIZE // 2, 
                                                     FLIP_V_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(flip_v_text, flip_v_text_rect)
    
    # Draw segment button (to the right of flip V button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (SEGMENT_BUTTON_X, SEGMENT_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (SEGMENT_BUTTON_X, SEGMENT_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    segment_text = font.render("S", True, BUTTON_TEXT_COLOR)
    segment_text_rect = segment_text.get_rect(center=(SEGMENT_BUTTON_X + BUTTON_SIZE // 2, 
                                                      SEGMENT_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(segment_text, segment_text_rect)
    
    # Draw track button (to the right of segment button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (TRACK_BUTTON_X, TRACK_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (TRACK_BUTTON_X, TRACK_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    track_text = font.render("T", True, BUTTON_TEXT_COLOR)
    track_text_rect = track_text.get_rect(center=(TRACK_BUTTON_X + BUTTON_SIZE // 2, 
                                                  TRACK_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(track_text, track_text_rect)
    
    # Draw LF button on shelf
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (LF_BUTTON_X, BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (LF_BUTTON_X, BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    lf_button_text = font.render("LF", True, BUTTON_TEXT_COLOR)
    lf_text_rect = lf_button_text.get_rect(center=(LF_BUTTON_X + BUTTON_SIZE // 2, 
                                                    BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(lf_button_text, lf_text_rect)
    
    # Draw first button (green on top, red on bottom)
    pygame.draw.rect(screen, (0, 255, 0), 
                    (BUTTON1_X, BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE // 2))  # Green top
    pygame.draw.rect(screen, (255, 0, 0), 
                    (BUTTON1_X, BUTTON_Y + BUTTON_SIZE // 2, BUTTON_SIZE, BUTTON_SIZE // 2))  # Red bottom
    pygame.draw.rect(screen, (0, 0, 0), 
                    (BUTTON1_X, BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    # Draw horizontal line across middle
    pygame.draw.line(screen, (0, 0, 0), 
                    (BUTTON1_X, BUTTON_Y + BUTTON_SIZE // 2), 
                    (BUTTON1_X + BUTTON_SIZE, BUTTON_Y + BUTTON_SIZE // 2), 1)
    # Draw upward-facing arrow (from bottom to top)
    arrow_center_x = BUTTON1_X + BUTTON_SIZE // 2
    arrow_top_y = BUTTON_Y + 4
    arrow_bottom_y = BUTTON_Y + BUTTON_SIZE - 4
    arrow_width = 6
    arrow_points = [
        (arrow_center_x, arrow_top_y),  # Top point
        (arrow_center_x - arrow_width // 2, arrow_top_y + arrow_width),  # Left side
        (arrow_center_x - arrow_width // 4, arrow_top_y + arrow_width),  # Left inner
        (arrow_center_x - arrow_width // 4, arrow_bottom_y),  # Left base
        (arrow_center_x + arrow_width // 4, arrow_bottom_y),  # Right base
        (arrow_center_x + arrow_width // 4, arrow_top_y + arrow_width),  # Right inner
        (arrow_center_x + arrow_width // 2, arrow_top_y + arrow_width),  # Right side
    ]
    pygame.draw.polygon(screen, (0, 0, 0), arrow_points)
    
    # Draw second button (red on top, green on bottom)
    pygame.draw.rect(screen, (255, 0, 0), 
                    (BUTTON2_X, BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE // 2))  # Red top
    pygame.draw.rect(screen, (0, 255, 0), 
                    (BUTTON2_X, BUTTON_Y + BUTTON_SIZE // 2, BUTTON_SIZE, BUTTON_SIZE // 2))  # Green bottom
    pygame.draw.rect(screen, (0, 0, 0), 
                    (BUTTON2_X, BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    # Draw horizontal line across middle
    pygame.draw.line(screen, (0, 0, 0), 
                    (BUTTON2_X, BUTTON_Y + BUTTON_SIZE // 2), 
                    (BUTTON2_X + BUTTON_SIZE, BUTTON_Y + BUTTON_SIZE // 2), 1)
    # Draw downward-facing arrow (from top to bottom)
    arrow_center_x = BUTTON2_X + BUTTON_SIZE // 2
    arrow_top_y = BUTTON_Y + 4
    arrow_bottom_y = BUTTON_Y + BUTTON_SIZE - 4
    arrow_width = 6
    arrow_points = [
        (arrow_center_x, arrow_bottom_y),  # Bottom point
        (arrow_center_x - arrow_width // 2, arrow_bottom_y - arrow_width),  # Left side
        (arrow_center_x - arrow_width // 4, arrow_bottom_y - arrow_width),  # Left inner
        (arrow_center_x - arrow_width // 4, arrow_top_y),  # Left base
        (arrow_center_x + arrow_width // 4, arrow_top_y),  # Right base
        (arrow_center_x + arrow_width // 4, arrow_bottom_y - arrow_width),  # Right inner
        (arrow_center_x + arrow_width // 2, arrow_bottom_y - arrow_width),  # Right side
    ]
    pygame.draw.polygon(screen, (0, 0, 0), arrow_points)
    
    # Blit workspace surface to screen
    screen.blit(workspace_surface, (workspace_x, workspace_y))
    
    # Display coordinates and mouse position in debug mode (F1)
    if debug_mode:
        # Display mouse coordinates
        mouse_x, mouse_y = pygame.mouse.get_pos()
        mouse_coord_text = font.render(f"Mouse: ({mouse_x}, {mouse_y})", True, (255, 255, 255))
        mouse_text_bg = pygame.Surface((mouse_coord_text.get_width() + 10, mouse_coord_text.get_height() + 4))
        mouse_text_bg.fill((0, 0, 0))
        mouse_text_bg.set_alpha(200)
        screen.blit(mouse_text_bg, (10, 10))
        screen.blit(mouse_coord_text, (15, 12))
        
        # Display coordinates of selected image (relative to stage)
        y_offset = 35
        if selected_frame_index is not None:
            frame = frames[selected_frame_index]
            # Calculate position relative to stage
            stage_rel_x = WORKSPACE_WIDTH - STAGE_SIZE
            stage_rel_y = (WORKSPACE_HEIGHT - STAGE_SIZE) // 2
            rel_x = frame['x'] - stage_rel_x
            rel_y = frame['y'] - stage_rel_y
            coord_text = font.render(f"Frame: X: {rel_x:.1f}, Y: {rel_y:.1f}", True, (255, 255, 255))
            # Draw background for text
            text_bg = pygame.Surface((coord_text.get_width() + 10, coord_text.get_height() + 4))
            text_bg.fill((0, 0, 0))
            text_bg.set_alpha(200)
            screen.blit(text_bg, (10, y_offset))
            screen.blit(coord_text, (15, y_offset + 2))
        elif selected_shelf is not None and selected_shelf_index is not None:
            # Show coordinates for selected shelf image
            shelf_list = top_shelf_images if selected_shelf == 'top' else bottom_shelf_images
            shelf_item = shelf_list[selected_shelf_index]
            if selected_shelf == 'bottom' and 'rel_x' in shelf_item and 'rel_y' in shelf_item:
                coord_text = font.render(f"Shelf: X: {shelf_item['rel_x']:.1f}, Y: {shelf_item['rel_y']:.1f}", True, (255, 255, 255))
                # Draw background for text
                text_bg = pygame.Surface((coord_text.get_width() + 10, coord_text.get_height() + 4))
                text_bg.fill((0, 0, 0))
                text_bg.set_alpha(200)
                screen.blit(text_bg, (10, y_offset))
                screen.blit(coord_text, (15, y_offset + 2))
    
    # Display tooltip for button hover
    mouse_x, mouse_y = pygame.mouse.get_pos()
    tooltip_text = None
    
    # Check which button is being hovered
    if (BUTTON_X <= mouse_x <= BUTTON_X + BUTTON_SIZE and BUTTON_Y <= mouse_y <= BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Load Stage: Load an image for the stage background"
    elif (LF_BUTTON_X <= mouse_x <= LF_BUTTON_X + BUTTON_SIZE and BUTTON_Y <= mouse_y <= BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Load Frame: Load an image into the workspace"
    elif (BUTTON1_X <= mouse_x <= BUTTON1_X + BUTTON_SIZE and BUTTON_Y <= mouse_y <= BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Send to Top Shelf: Move selected workspace image to top shelf"
    elif (BUTTON2_X <= mouse_x <= BUTTON2_X + BUTTON_SIZE and BUTTON_Y <= mouse_y <= BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Send to Bottom Shelf: Move selected workspace image to bottom shelf"
    elif (F_PLUS_BUTTON_X <= mouse_x <= F_PLUS_BUTTON_X + BUTTON_SIZE and F_PLUS_BUTTON_Y <= mouse_y <= F_PLUS_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "F+: Increase shelf image size (decrease scale factor)"
    elif (F_MINUS_BUTTON_X <= mouse_x <= F_MINUS_BUTTON_X + BUTTON_SIZE and F_MINUS_BUTTON_Y <= mouse_y <= F_MINUS_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "F-: Decrease shelf image size (increase scale factor)"
    elif (VIDEO_EXTRACT_BUTTON_X <= mouse_x <= VIDEO_EXTRACT_BUTTON_X + BUTTON_SIZE and VIDEO_EXTRACT_BUTTON_Y <= mouse_y <= VIDEO_EXTRACT_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Extract Video: Extract frames from a video file to top shelf"
    elif (MOVE_BUTTON_X <= mouse_x <= MOVE_BUTTON_X + BUTTON_SIZE and MOVE_BUTTON_Y <= mouse_y <= MOVE_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Move: Set top-left position for all bottom shelf images"
    elif (BATCH_RESIZE_BUTTON_X <= mouse_x <= BATCH_RESIZE_BUTTON_X + BUTTON_SIZE and BATCH_RESIZE_BUTTON_Y <= mouse_y <= BATCH_RESIZE_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Batch Resize: Resize all bottom shelf images to specified dimensions"
    elif (FLIP_H_BUTTON_X <= mouse_x <= FLIP_H_BUTTON_X + BUTTON_SIZE and FLIP_H_BUTTON_Y <= mouse_y <= FLIP_H_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Flip Horizontal: Flip selected workspace image horizontally"
    elif (FLIP_V_BUTTON_X <= mouse_x <= FLIP_V_BUTTON_X + BUTTON_SIZE and FLIP_V_BUTTON_Y <= mouse_y <= FLIP_V_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Flip Vertical: Flip selected workspace image vertically"
    elif (SEGMENT_BUTTON_X <= mouse_x <= SEGMENT_BUTTON_X + BUTTON_SIZE and SEGMENT_BUTTON_Y <= mouse_y <= SEGMENT_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Segment: Extract subject from selected workspace image using AI"
    elif (TRACK_BUTTON_X <= mouse_x <= TRACK_BUTTON_X + BUTTON_SIZE and TRACK_BUTTON_Y <= mouse_y <= TRACK_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Track: Track subject across all top shelf images using AI"
    elif (ANIMATE_BUTTON_X <= mouse_x <= ANIMATE_BUTTON_X + ANIMATE_BUTTON_SIZE and ANIMATE_BUTTON_Y <= mouse_y <= ANIMATE_BUTTON_Y + ANIMATE_BUTTON_SIZE):
        tooltip_text = "Animate: Play animation of bottom shelf images on stage"
    elif (SAVE_ANIM_BUTTON_X <= mouse_x <= SAVE_ANIM_BUTTON_X + BUTTON_SIZE and SAVE_ANIM_BUTTON_Y <= mouse_y <= SAVE_ANIM_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Save Animation: Save bottom shelf images as animation frames"
    elif (LOAD_ANIM_BUTTON_X <= mouse_x <= LOAD_ANIM_BUTTON_X + BUTTON_SIZE and LOAD_ANIM_BUTTON_Y <= mouse_y <= LOAD_ANIM_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Load Animation: Load a previously saved animation"
    elif (SAVE_STAGE_BUTTON_X <= mouse_x <= SAVE_STAGE_BUTTON_X + BUTTON_SIZE and SAVE_STAGE_BUTTON_Y <= mouse_y <= SAVE_STAGE_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Save Stage: Capture the stage and all visible content to bottom shelf"
    elif (LOAD_FOLDER_BUTTON_X <= mouse_x <= LOAD_FOLDER_BUTTON_X + BUTTON_SIZE and LOAD_FOLDER_BUTTON_Y <= mouse_y <= LOAD_FOLDER_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Load Folder: Load all images from a folder to top shelf"
    elif (TRANSFER_BUTTON_X <= mouse_x <= TRANSFER_BUTTON_X + BUTTON_SIZE and TRANSFER_BUTTON_Y <= mouse_y <= TRANSFER_BUTTON_Y + BUTTON_SIZE):
        tooltip_text = "Transfer: Move all images from top shelf to bottom shelf"
    
    # Draw tooltip if hovering over a button
    if tooltip_text:
        tooltip_font = pygame.font.Font(None, 18)
        tooltip_surface = tooltip_font.render(tooltip_text, True, (255, 255, 255))
        tooltip_bg = pygame.Surface((tooltip_surface.get_width() + 12, tooltip_surface.get_height() + 8))
        tooltip_bg.fill((0, 0, 0))
        tooltip_bg.set_alpha(230)
        # Position tooltip near mouse but keep it on screen
        tooltip_x = min(mouse_x + 15, WINDOW_WIDTH - tooltip_bg.get_width() - 10)
        tooltip_y = min(mouse_y + 15, WINDOW_HEIGHT - tooltip_bg.get_height() - 10)
        screen.blit(tooltip_bg, (tooltip_x, tooltip_y))
        screen.blit(tooltip_surface, (tooltip_x + 6, tooltip_y + 4))
    
    # Update the display
    pygame.display.flip()
    clock.tick(60)

# Quit Pygame
pygame.quit()
sys.exit()

