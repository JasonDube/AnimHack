import pygame
import sys
import os
import json
from tkinter import filedialog
import tkinter as tk
from tkinter import simpledialog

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
ANIMATE_BUTTON_SIZE = 32  # Larger size for animate button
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
shelf_scale_factor = 10.0  # Images are shrunk by this factor (variable)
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

# F button to the right of top shelf scrollbar
LOAD_FOLDER_BUTTON_X = SCROLLBAR_X + SCROLLBAR_WIDTH + 5  # To the right of top scrollbar
LOAD_FOLDER_BUTTON_Y = TOP_SHELF_BOTTOM_Y - SCROLLBAR_HEIGHT // 2 - BUTTON_SIZE // 2  # Vertically centered with scrollbar
# A, S and L buttons to the right of bottom shelf scrollbar
ANIMATE_BUTTON_X = SCROLLBAR_X + SCROLLBAR_WIDTH + 5  # To the right of bottom scrollbar
ANIMATE_BUTTON_Y = BOTTOM_SHELF_TOP_Y + SCROLLBAR_HEIGHT // 2 - ANIMATE_BUTTON_SIZE // 2  # Vertically centered with scrollbar
SAVE_ANIM_BUTTON_X = ANIMATE_BUTTON_X + ANIMATE_BUTTON_SIZE + 5  # Next to animate button
SAVE_ANIM_BUTTON_Y = BOTTOM_SHELF_TOP_Y + SCROLLBAR_HEIGHT // 2 - BUTTON_SIZE // 2  # Vertically centered with scrollbar
LOAD_ANIM_BUTTON_X = SAVE_ANIM_BUTTON_X + BUTTON_SIZE + 5  # Next to save button
LOAD_ANIM_BUTTON_Y = SAVE_ANIM_BUTTON_Y

# Animation state
is_animating = False
animation_frame_index = 0
animation_timer = 0
animation_fps = 10.0  # Animation frames per second (adjustable)
error_message_timer = 0
ERROR_MESSAGE_DURATION = 3000  # 3 seconds in milliseconds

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
is_dragging_frame = False
is_resizing_frame = None  # 'top', 'right', 'bottom', 'left', or None
drag_start_pos = (0, 0)
drag_start_frame_pos = (0, 0)
drag_start_frame_size = (0, 0)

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
                        # Create a copy of the image and store its current size and position relative to stage
                        shelf_item = {
                            'image': frame['image'].copy(),
                            'width': frame['width'],
                            'height': frame['height'],
                            'rel_x': rel_x,
                            'rel_y': rel_y
                        }
                        bottom_shelf_images.append(shelf_item)
                    button_clicked = True
                
                # If arrow button was clicked, skip shelf/workspace detection
                if button_clicked:
                    continue
                
                # Check buttons first (before shelf/workspace detection that might deselect)
                button_clicked_early = False
                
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
                            animation_frame_index = 0
                            animation_timer = 0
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
                            
                            # Create shelf item for bottom shelf
                            shelf_item = {
                                'image': segmented_surface,
                                'width': float(current_width),
                                'height': float(current_height),
                                'rel_x': float(frame['x'] - stage_rel_x),
                                'rel_y': float(frame['y'] - stage_rel_y)
                            }
                            bottom_shelf_images.append(shelf_item)
                            print("Segmented subject added to bottom shelf!")
                        else:
                            print("Failed to segment image.")
                    else:
                        print("Please select an image in the workspace first.")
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
                    scaled_width = max(1, int(shelf_item['width'] / shelf_scale_factor))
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
                    scaled_width = max(1, int(shelf_item['width'] / shelf_scale_factor))
                    scaled_height = max(1, int(shelf_item['height'] / shelf_scale_factor))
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
                        scaled_width = max(1, int(shelf_item['width'] / shelf_scale_factor))
                        scaled_height = max(1, int(shelf_item['height'] / shelf_scale_factor))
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
                        scaled_width = max(1, int(shelf_item['width'] / shelf_scale_factor))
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
                        scaled_width = max(1, int(shelf_item['width'] / shelf_scale_factor))
                        scaled_height = max(1, int(shelf_item['height'] / shelf_scale_factor))
                        bottom_shelf_y = visible_row_y
                        
                        if current_x + scaled_width > BOTTOM_SHELF_MAX_X:
                            bottom_overflow_start_index = i
                            break
                        
                        if (current_x <= mouse_x <= current_x + scaled_width and
                            bottom_shelf_y <= mouse_y <= bottom_shelf_y + scaled_height):
                            selected_shelf = 'bottom'
                            selected_shelf_index = i
                            shelf_clicked = True
                            break
                        current_x += scaled_width + 5
                    
                    # Check overflow row if not clicked and scrolled
                    if not shelf_clicked and bottom_overflow_start_index is not None and bottom_shelf_scroll > 0:
                        bottom_overflow_row_y = BOTTOM_SHELF_TOP_Y + BOTTOM_SHELF_ROW_HEIGHT
                        current_x = 150
                        for i in range(bottom_overflow_start_index, len(bottom_shelf_images)):
                            shelf_item = bottom_shelf_images[i]
                            scaled_width = max(1, int(shelf_item['width'] / shelf_scale_factor))
                            scaled_height = max(1, int(shelf_item['height'] / shelf_scale_factor))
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
                
                # Check if clicking in workspace - if so, preserve shelf selection for workspace click handling
                clicking_in_workspace = (workspace_x <= mouse_x <= workspace_x + WORKSPACE_WIDTH and
                                        workspace_y <= mouse_y <= workspace_y + WORKSPACE_HEIGHT)
                
                # If not clicked on shelf and not clicking in workspace, deselect shelf
                if not shelf_clicked and not clicking_in_workspace:
                    selected_shelf = None
                    selected_shelf_index = None
                
                # Check if F+ button is clicked
                if (F_PLUS_BUTTON_X <= mouse_x <= F_PLUS_BUTTON_X + BUTTON_SIZE and
                    F_PLUS_BUTTON_Y <= mouse_y <= F_PLUS_BUTTON_Y + BUTTON_SIZE):
                    # Decrease shelf scale factor (makes images larger)
                    shelf_scale_factor = max(1.0, shelf_scale_factor - 1.0)
                
                # Check if F- button is clicked
                elif (F_MINUS_BUTTON_X <= mouse_x <= F_MINUS_BUTTON_X + BUTTON_SIZE and
                      F_MINUS_BUTTON_Y <= mouse_y <= F_MINUS_BUTTON_Y + BUTTON_SIZE):
                    # Increase shelf scale factor (makes images smaller)
                    shelf_scale_factor = max(1.0, shelf_scale_factor + 1.0)
                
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
            if event.key == pygame.K_DELETE:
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
            elif event.key == pygame.K_LEFT and selected_shelf is not None and selected_shelf_index is not None:
                # Shift shelf image left (swap with previous)
                shelf_list = top_shelf_images if selected_shelf == 'top' else bottom_shelf_images
                if selected_shelf_index > 0:
                    shelf_list[selected_shelf_index], shelf_list[selected_shelf_index - 1] = \
                        shelf_list[selected_shelf_index - 1], shelf_list[selected_shelf_index]
                    selected_shelf_index -= 1
            elif event.key == pygame.K_RIGHT and selected_shelf is not None and selected_shelf_index is not None:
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
        scaled_width = max(1, int(shelf_item['width'] / shelf_scale_factor))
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
        scaled_width = max(1, int(shelf_item['width'] / shelf_scale_factor))
        scaled_height = max(1, int(shelf_item['height'] / shelf_scale_factor))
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
            scaled_width = max(1, int(shelf_item['width'] / shelf_scale_factor))
            scaled_height = max(1, int(shelf_item['height'] / shelf_scale_factor))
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
        scaled_width = max(1, int(shelf_item['width'] / shelf_scale_factor))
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
        scaled_width = max(1, int(shelf_item['width'] / shelf_scale_factor))
        scaled_height = max(1, int(shelf_item['height'] / shelf_scale_factor))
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
            scaled_width = max(1, int(shelf_item['width'] / shelf_scale_factor))
            scaled_height = max(1, int(shelf_item['height'] / shelf_scale_factor))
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
        
        # Draw animation frames on top of stage image if animating
        if is_animating and len(valid_animation_frames) > 0:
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
    
    # Draw load folder button (next to load animation button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (LOAD_FOLDER_BUTTON_X, LOAD_FOLDER_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (LOAD_FOLDER_BUTTON_X, LOAD_FOLDER_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    load_folder_text = font.render("F", True, BUTTON_TEXT_COLOR)
    load_folder_text_rect = load_folder_text.get_rect(center=(LOAD_FOLDER_BUTTON_X + BUTTON_SIZE // 2, 
                                                              LOAD_FOLDER_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(load_folder_text, load_folder_text_rect)
    
    # Draw F- button (to the right of F+ button)
    pygame.draw.rect(screen, BUTTON_COLOR, 
                    (F_MINUS_BUTTON_X, F_MINUS_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE))
    pygame.draw.rect(screen, (0, 0, 0), 
                    (F_MINUS_BUTTON_X, F_MINUS_BUTTON_Y, BUTTON_SIZE, BUTTON_SIZE), 1)  # Border
    f_minus_text = font.render("F-", True, BUTTON_TEXT_COLOR)
    f_minus_text_rect = f_minus_text.get_rect(center=(F_MINUS_BUTTON_X + BUTTON_SIZE // 2, 
                                                      F_MINUS_BUTTON_Y + BUTTON_SIZE // 2))
    screen.blit(f_minus_text, f_minus_text_rect)
    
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
    
    # Update the display
    pygame.display.flip()
    clock.tick(60)

# Quit Pygame
pygame.quit()
sys.exit()

