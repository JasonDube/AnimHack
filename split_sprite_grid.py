import cv2
import os
import sys
import numpy as np
from pathlib import Path

def split_sprite_grid(image_path, rows, cols, output_folder=None, padding=0):
    """
    Split a sprite grid image into individual sprites.
    
    Args:
        image_path: Path to the image file with sprite grid
        rows: Number of rows in the grid
        cols: Number of columns in the grid
        output_folder: Folder to save individual sprites (default: image_name_sprites)
        padding: Pixels to remove from edges of each sprite (default: 0)
    """
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found!")
        return
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image '{image_path}'")
        return
    
    height, width = img.shape[:2]
    
    # Set default output folder
    if output_folder is None:
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        output_folder = f"{image_name}_sprites"
    
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    
    # Calculate sprite dimensions
    sprite_width = width // cols
    sprite_height = height // rows
    
    print(f"Image: {image_path}")
    print(f"  Size: {width}x{height}")
    print(f"  Grid: {rows}x{cols}")
    print(f"  Sprite size: {sprite_width}x{sprite_height}")
    print(f"  Output folder: {output_folder}")
    print()
    
    sprite_count = 0
    
    # Extract each sprite
    for row in range(rows):
        for col in range(cols):
            # Calculate sprite boundaries
            x1 = col * sprite_width + padding
            y1 = row * sprite_height + padding
            x2 = (col + 1) * sprite_width - padding
            y2 = (row + 1) * sprite_height - padding
            
            # Extract sprite
            sprite = img[y1:y2, x1:x2]
            
            # Save sprite
            sprite_filename = f"sprite_r{row:02d}_c{col:02d}.png"
            sprite_path = os.path.join(output_folder, sprite_filename)
            cv2.imwrite(sprite_path, sprite)
            
            sprite_count += 1
    
    print(f"Extracted {sprite_count} sprites to '{output_folder}'")
    print(f"Sprites saved as: sprite_r00_c00.png, sprite_r00_c01.png, etc.")

def get_interactive_polygon(image_path):
    """
    Interactively define a polygon by clicking points on the image.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        List of (x, y) tuples representing polygon vertices, or None if cancelled
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image '{image_path}'")
        return None
    
    height, width = img.shape[:2]
    
    # Resize if too large for display
    max_display_size = 1200
    scale = 1.0
    if width > max_display_size or height > max_display_size:
        scale = max_display_size / max(width, height)
        display_width = int(width * scale)
        display_height = int(height * scale)
        display_img = cv2.resize(img.copy(), (display_width, display_height))
    else:
        display_width, display_height = width, height
        display_img = img.copy()
    
    polygon_points = []
    temp_polygon = []
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal polygon_points, temp_polygon, display_img
        
        if event == cv2.EVENT_LBUTTONDOWN:
            # Add point to polygon
            polygon_points.append((x, y))
            temp_polygon.append((x, y))
            
            # Redraw image with polygon
            display_img = img.copy()
            if width > max_display_size or height > max_display_size:
                display_img = cv2.resize(display_img, (display_width, display_height))
            
            if len(temp_polygon) > 1:
                pts = np.array(temp_polygon, np.int32)
                cv2.polylines(display_img, [pts], False, (0, 255, 0), 2)
            
            for pt in temp_polygon:
                cv2.circle(display_img, pt, 5, (0, 0, 255), -1)
            
            cv2.imshow("Polygon Selection", display_img)
            
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Close polygon and finish
            if len(polygon_points) >= 3:
                temp_polygon.append(polygon_points[0])  # Close the polygon
                pts = np.array(temp_polygon, np.int32)
                display_img = img.copy()
                if width > max_display_size or height > max_display_size:
                    display_img = cv2.resize(display_img, (display_width, display_height))
                cv2.fillPoly(display_img, [pts], (0, 255, 0, 100))
                cv2.polylines(display_img, [pts], True, (0, 255, 0), 2)
                cv2.imshow("Polygon Selection", display_img)
    
    window_name = "Polygon Selection"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    print("\n" + "="*60)
    print("POLYGON SELECTION MODE")
    print("="*60)
    print("Instructions:")
    print("  - LEFT CLICK: Add a point to the polygon")
    print("  - RIGHT CLICK: Finish and close the polygon (need at least 3 points)")
    print("  - Press 'r' to reset and start over")
    print("  - Press 'q' or ESC to cancel")
    print("  - Press ENTER to confirm the polygon")
    print("="*60)
    print()
    
    cv2.imshow(window_name, display_img)
    
    while True:
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == 27:  # ESC or 'q'
            cv2.destroyAllWindows()
            return None
        
        elif key == ord('r'):  # Reset
            polygon_points = []
            temp_polygon = []
            display_img = img.copy()
            if width > max_display_size or height > max_display_size:
                display_img = cv2.resize(display_img, (display_width, display_height))
            cv2.imshow(window_name, display_img)
            print("Polygon reset. Click points again.")
        
        elif key == 13:  # ENTER
            if len(polygon_points) >= 3:
                # Convert display coordinates back to original image coordinates
                if scale != 1.0:
                    original_points = [(int(x / scale), int(y / scale)) for x, y in polygon_points]
                else:
                    original_points = polygon_points
                
                cv2.destroyAllWindows()
                print(f"Polygon defined with {len(original_points)} points")
                return original_points
            else:
                print("Need at least 3 points to form a polygon!")
    
    cv2.destroyAllWindows()
    return None

def extract_polygon_region(image, polygon_points):
    """
    Extract the region inside a polygon from an image.
    
    Args:
        image: Input image (numpy array)
        polygon_points: List of (x, y) tuples representing polygon vertices
        
    Returns:
        Extracted region as a new image with transparent background outside polygon
    """
    if image is None or len(polygon_points) < 3:
        return None
    
    height, width = image.shape[:2]
    
    # Create a mask for the polygon
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.array(polygon_points, np.int32)
    cv2.fillPoly(mask, [pts], 255)
    
    # Get bounding rectangle of polygon
    x, y, w, h = cv2.boundingRect(pts)
    
    # Extract the region
    roi = image[y:y+h, x:x+w].copy()
    roi_mask = mask[y:y+h, x:x+w]
    
    # Create output image with alpha channel
    if len(image.shape) == 2:
        # Grayscale
        output = np.zeros((h, w, 4), dtype=np.uint8)
        output[:, :, 0] = roi
        output[:, :, 1] = roi
        output[:, :, 2] = roi
        output[:, :, 3] = roi_mask
    else:
        # Color (BGR)
        output = np.zeros((h, w, 4), dtype=np.uint8)
        output[:, :, 0:3] = roi
        output[:, :, 3] = roi_mask
    
    return output

def get_interactive_coordinates(image_path, rows, cols):
    """
    Interactively get coordinates for each grid cell by showing the image and asking for input.
    
    Returns:
        Dictionary mapping (row, col) to (x1, y1, x2, y2) coordinates
    """
    # Load and display the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image '{image_path}'")
        return None
    
    height, width = img.shape[:2]
    
    # Create a copy for drawing grid lines
    display_img = img.copy()
    
    # Show the image
    print(f"\nImage size: {width}x{height}")
    print("The image will be displayed. Close it to continue with coordinate input.")
    print("You can use an image viewer to check coordinates, or estimate from the size.")
    print()
    
    # Resize if too large for display
    max_display_size = 1200
    if width > max_display_size or height > max_display_size:
        scale = max_display_size / max(width, height)
        display_width = int(width * scale)
        display_height = int(height * scale)
        display_img = cv2.resize(display_img, (display_width, display_height))
        print(f"Displaying at {display_width}x{display_height} (scaled for viewing)")
    else:
        display_width, display_height = width, height
    
    cv2.imshow("Reference Image - Close this window to continue", display_img)
    print("Close the image window to continue...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Get coordinates for each grid cell
    coordinates = {}
    
    print(f"\nNow enter coordinates for each grid cell ({rows}x{cols} = {rows * cols} cells)")
    print("Format: start_x start_y end_x end_y")
    print("Example: 10 20 100 120")
    print("(Coordinates are in pixels, top-left is 0,0)")
    print()
    
    for row in range(rows):
        for col in range(cols):
            while True:
                try:
                    print(f"Cell at row {row}, column {col}:")
                    user_input = input("  Enter start_x start_y end_x end_y (or 'skip' to use auto): ").strip()
                    
                    if user_input.lower() == 'skip':
                        # Use automatic calculation as fallback
                        sprite_width = width // cols
                        sprite_height = height // rows
                        x1 = col * sprite_width
                        y1 = row * sprite_height
                        x2 = (col + 1) * sprite_width
                        y2 = (row + 1) * sprite_height
                        print(f"  Using auto: ({x1}, {y1}) to ({x2}, {y2})")
                    else:
                        parts = user_input.split()
                        if len(parts) != 4:
                            raise ValueError("Need exactly 4 numbers")
                        x1, y1, x2, y2 = map(int, parts)
                        
                        # Validate coordinates
                        if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                            print(f"  Warning: Coordinates outside image bounds (0-{width}, 0-{height})")
                        if x1 >= x2 or y1 >= y2:
                            raise ValueError("Start coordinates must be less than end coordinates")
                    
                    coordinates[(row, col)] = (x1, y1, x2, y2)
                    break
                except ValueError as e:
                    print(f"  Error: {e}. Please try again.")
                except KeyboardInterrupt:
                    print("\nCancelled by user.")
                    return None
    
    return coordinates

def split_all_frames_in_folder(folder_path, rows, cols, output_base_folder=None, padding=0, interactive=False, polygon_points=None):
    """
    Split sprite grids from all images in a folder.
    Organizes output by sprite position (one folder per grid position).
    
    Args:
        folder_path: Folder containing frame images
        rows: Number of rows in each grid
        cols: Number of columns in each grid
        output_base_folder: Base folder for output (default: folder_name_split)
        padding: Pixels to remove from edges of each sprite
        interactive: Whether to use interactive coordinate selection
        polygon_points: List of (x, y) tuples for polygon extraction (None to disable)
    """
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' not found!")
        return
    
    # Get all image files
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(folder_path).glob(f'*{ext}'))
        image_files.extend(Path(folder_path).glob(f'*{ext.upper()}'))
    
    image_files.sort()
    
    if not image_files:
        print(f"No image files found in '{folder_path}'")
        return
    
    print(f"Found {len(image_files)} image files")
    print(f"Grid: {rows}x{cols} ({rows * cols} sprites per frame)")
    if polygon_points is not None:
        print(f"Polygon extraction: Enabled ({len(polygon_points)} points)")
    print()
    
    # Set default output base folder
    if output_base_folder is None:
        folder_name = os.path.basename(os.path.normpath(folder_path))
        output_base_folder = f"{folder_name}_split"
    
    # Create folders for each sprite position
    sprite_folders = {}
    for row in range(rows):
        for col in range(cols):
            folder_name = f"sprite_r{row:02d}_c{col:02d}"
            sprite_folder = os.path.join(output_base_folder, folder_name)
            os.makedirs(sprite_folder, exist_ok=True)
            sprite_folders[(row, col)] = sprite_folder
    
    # Get coordinates (interactive or automatic)
    coordinates = None
    if interactive:
        print("Interactive mode: You will define exact coordinates for each grid cell.")
        coordinates = get_interactive_coordinates(str(image_files[0]), rows, cols)
        if coordinates is None:
            print("Cancelled.")
            return
        print("\nCoordinates saved. Processing all frames...")
    else:
        # Get dimensions from first image for automatic calculation
        first_img = cv2.imread(str(image_files[0]))
        if first_img is None:
            print(f"Error: Could not load first image")
            return
        
        height, width = first_img.shape[:2]
        sprite_width = width // cols
        sprite_height = height // rows
        
        print(f"Sprite size: {sprite_width}x{sprite_height} (auto-calculated)")
        print(f"Creating {rows * cols} folders with {len(image_files)} images each")
        print()
    
    # Process each image
    for i, image_path in enumerate(image_files, 1):
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"Warning: Could not load {os.path.basename(image_path)}, skipping...")
            continue
        
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        
        # Extract each sprite from this frame
        for row in range(rows):
            for col in range(cols):
                if interactive:
                    # Use exact coordinates from user
                    x1, y1, x2, y2 = coordinates[(row, col)]
                else:
                    # Calculate sprite boundaries automatically
                    height, width = img.shape[:2]
                    sprite_width = width // cols
                    sprite_height = height // rows
                    x1 = col * sprite_width + padding
                    y1 = row * sprite_height + padding
                    x2 = (col + 1) * sprite_width - padding
                    y2 = (row + 1) * sprite_height - padding
                
                # Extract sprite
                sprite = img[y1:y2, x1:x2]
                
                # Apply polygon extraction if specified
                # Note: polygon_points are already relative to sprite cell coordinates (with padding applied)
                if polygon_points is not None:
                    # Extract polygon region from sprite
                    sprite = extract_polygon_region(sprite, polygon_points)
                    if sprite is None:
                        print(f"Warning: Could not extract polygon from sprite at ({row}, {col}) in {image_name}")
                        continue
                
                # Save to appropriate sprite folder
                sprite_filename = f"{image_name}.png"
                sprite_path = os.path.join(sprite_folders[(row, col)], sprite_filename)
                cv2.imwrite(sprite_path, sprite)
        
        if i % 10 == 0 or i == len(image_files):
            print(f"Processed {i}/{len(image_files)} frames...", end='\r')
    
    print(f"\nDone! Created {rows * cols} folders in '{output_base_folder}'")
    print(f"Each folder contains {len(image_files)} sprite images")

def resize_frames(folder_path, output_folder=None, scale=None, width=None, height=None, interpolation=cv2.INTER_LINEAR):
    """
    Resize all frames in a folder.
    
    Args:
        folder_path: Folder containing frame images
        output_folder: Folder to save resized frames (default: folder_name_resized, or None to overwrite)
        scale: Scale factor (e.g., 0.5 for half size, 2.0 for double). If None, use width/height.
        width: Target width in pixels (maintains aspect ratio if height is None)
        height: Target height in pixels (maintains aspect ratio if width is None)
        interpolation: Interpolation method (cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_NEAREST, etc.)
    
    Note: If both width and height are specified, aspect ratio may not be maintained.
          If scale is specified, it takes precedence over width/height.
    """
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' not found!")
        return
    
    # Get all image files
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(folder_path).glob(f'*{ext}'))
        image_files.extend(Path(folder_path).glob(f'*{ext.upper()}'))
    
    image_files.sort()
    
    if not image_files:
        print(f"No image files found in '{folder_path}'")
        return
    
    # Determine output folder
    if output_folder is None:
        folder_name = os.path.basename(os.path.normpath(folder_path))
        output_folder = f"{folder_name}_resized"
    
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    
    # Load first image to get original dimensions
    first_img = cv2.imread(str(image_files[0]))
    if first_img is None:
        print(f"Error: Could not load first image")
        return
    
    original_height, original_width = first_img.shape[:2]
    
    # Calculate target dimensions
    if scale is not None:
        target_width = int(original_width * scale)
        target_height = int(original_height * scale)
        resize_mode = "scale"
        resize_value = scale
    elif width is not None and height is not None:
        target_width = width
        target_height = height
        resize_mode = "dimensions"
        resize_value = f"{width}x{height}"
    elif width is not None:
        # Maintain aspect ratio
        aspect_ratio = original_height / original_width
        target_width = width
        target_height = int(width * aspect_ratio)
        resize_mode = "width"
        resize_value = width
    elif height is not None:
        # Maintain aspect ratio
        aspect_ratio = original_width / original_height
        target_width = int(height * aspect_ratio)
        target_height = height
        resize_mode = "height"
        resize_value = height
    else:
        print("Error: Must specify either scale, width, or height")
        return
    
    print(f"Resizing frames:")
    print(f"  Input folder: {folder_path}")
    print(f"  Output folder: {output_folder}")
    print(f"  Original size: {original_width}x{original_height}")
    print(f"  Target size: {target_width}x{target_height}")
    print(f"  Mode: {resize_mode} ({resize_value})")
    print(f"  Frames: {len(image_files)}")
    print()
    
    # Process each image
    processed = 0
    for i, image_path in enumerate(image_files, 1):
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"Warning: Could not load {os.path.basename(image_path)}, skipping...")
            continue
        
        # Calculate dimensions for this image (in case they vary)
        img_height, img_width = img.shape[:2]
        
        if scale is not None:
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
        elif width is not None and height is not None:
            new_width = width
            new_height = height
        elif width is not None:
            aspect_ratio = img_height / img_width
            new_width = width
            new_height = int(width * aspect_ratio)
        elif height is not None:
            aspect_ratio = img_width / img_height
            new_width = int(height * aspect_ratio)
            new_height = height
        
        # Resize image
        resized_img = cv2.resize(img, (new_width, new_height), interpolation=interpolation)
        
        # Save resized image
        image_name = os.path.basename(image_path)
        output_path = os.path.join(output_folder, image_name)
        cv2.imwrite(output_path, resized_img)
        processed += 1
        
        if i % 10 == 0 or i == len(image_files):
            print(f"Processed {i}/{len(image_files)} frames...", end='\r')
    
    print(f"\nDone! Resized {processed}/{len(image_files)} frames")
    print(f"Resized frames saved to '{output_folder}'")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Resize frames:  python split_sprite_grid.py <frames_folder> --resize [--scale X | --width W | --height H | --width W --height H] [output_folder]")
        print("  Single image:   python split_sprite_grid.py <image.png> <rows> <cols> [output_folder] [padding]")
        print("  All frames:    python split_sprite_grid.py <frames_folder> <rows> <cols> --all [output_base] [padding]")
        print("  Interactive:   python split_sprite_grid.py <frames_folder> <rows> <cols> --all --interactive [output_base]")
        print("  Polygon:       python split_sprite_grid.py <frames_folder> <rows> <cols> --all --polygon [output_base]")
        print()
        print("Examples:")
        print("  # Resize frames:")
        print("  python split_sprite_grid.py my_frames --resize --scale 0.5")
        print("  python split_sprite_grid.py my_frames --resize --width 800")
        print("  python split_sprite_grid.py my_frames --resize --width 1920 --height 1080")
        print()
        print("  # Split sprites:")
        print("  python split_sprite_grid.py frame_000000.png 3 3")
        print("  python split_sprite_grid.py frame_000000.png 3 3 my_sprites")
        print("  python split_sprite_grid.py my_frames 3 3 --all")
        print("  python split_sprite_grid.py my_frames 3 3 --all split_output 2  # Remove 2px padding")
        print("  python split_sprite_grid.py my_frames 3 3 --all --interactive  # Manually define coordinates")
        print("  python split_sprite_grid.py my_frames 3 3 --all --polygon  # Extract polygon region from each sprite")
        sys.exit(1)
    
    input_path = sys.argv[1]
    
    # Check if this is a resize operation
    if len(sys.argv) > 2 and sys.argv[2] == "--resize":
        args = sys.argv[2:]
        scale = None
        width = None
        height = None
        output_folder = None
        
        # Parse resize arguments
        i = 1
        while i < len(args):
            if args[i] == "--scale" and i + 1 < len(args):
                scale = float(args[i + 1])
                i += 2
            elif args[i] == "--width" and i + 1 < len(args):
                width = int(args[i + 1])
                i += 2
            elif args[i] == "--height" and i + 1 < len(args):
                height = int(args[i + 1])
                i += 2
            elif not args[i].startswith("--"):
                # This should be the output folder
                output_folder = args[i]
                i += 1
            else:
                i += 1
        
        if scale is None and width is None and height is None:
            print("Error: Must specify --scale, --width, or --height")
            sys.exit(1)
        
        resize_frames(input_path, output_folder, scale=scale, width=width, height=height)
        sys.exit(0)
    
    # Original sprite splitting functionality
    if len(sys.argv) < 4:
        print("Usage:")
        print("  Single image: python split_sprite_grid.py <image.png> <rows> <cols> [output_folder] [padding]")
        print("  All frames:   python split_sprite_grid.py <frames_folder> <rows> <cols> --all [output_base] [padding]")
        print("  Interactive:  python split_sprite_grid.py <frames_folder> <rows> <cols> --all --interactive [output_base]")
        print("  Polygon:      python split_sprite_grid.py <frames_folder> <rows> <cols> --all --polygon [output_base]")
        print()
        print("Examples:")
        print("  python split_sprite_grid.py frame_000000.png 3 3")
        print("  python split_sprite_grid.py frame_000000.png 3 3 my_sprites")
        print("  python split_sprite_grid.py my_frames 3 3 --all")
        print("  python split_sprite_grid.py my_frames 3 3 --all split_output 2  # Remove 2px padding")
        print("  python split_sprite_grid.py my_frames 3 3 --all --interactive  # Manually define coordinates")
        print("  python split_sprite_grid.py my_frames 3 3 --all --polygon  # Extract polygon region from each sprite")
        sys.exit(1)
    
    rows = int(sys.argv[2])
    cols = int(sys.argv[3])
    
    # Check if processing all frames in a folder
    if len(sys.argv) > 4 and sys.argv[4] == "--all":
        # Check for flags
        args = sys.argv[4:]
        interactive = "--interactive" in args
        polygon_mode = "--polygon" in args
        polygon_coords_str = None
        
        # Check for --polygon-coords
        if "--polygon-coords" in args:
            idx = args.index("--polygon-coords")
            if idx + 1 < len(args):
                polygon_coords_str = args[idx + 1]
                args.pop(idx)  # Remove --polygon-coords
                args.pop(idx)  # Remove the coordinates string
                polygon_mode = True
        
        if interactive:
            args.remove("--interactive")
        if polygon_mode and "--polygon" in args:
            args.remove("--polygon")
        
        output_base = args[1] if len(args) > 1 else None
        padding = int(args[2]) if len(args) > 2 and not interactive and not polygon_mode else 0
        
        # Get polygon if polygon mode is enabled
        polygon_points = None
        if polygon_mode:
            if polygon_coords_str:
                # Parse polygon coordinates from string
                # Format: "(x1,y1)(x2,y2)(x3,y3)..."
                import re
                # Match pattern like (30,22) or (149,22)
                matches = re.findall(r'\((\d+),(\d+)\)', polygon_coords_str)
                if matches:
                    polygon_points = [(int(x), int(y)) for x, y in matches]
                    print(f"Using polygon coordinates: {len(polygon_points)} points")
                else:
                    print("Error: Could not parse polygon coordinates. Expected format: (x1,y1)(x2,y2)...")
                    sys.exit(1)
            else:
                # Get first image for polygon selection
                image_extensions = ['.png', '.jpg', '.jpeg', '.bmp']
                image_files = []
                for ext in image_extensions:
                    image_files.extend(Path(input_path).glob(f'*{ext}'))
                    image_files.extend(Path(input_path).glob(f'*{ext.upper()}'))
                
                if image_files:
                    image_files.sort()
                    first_img = cv2.imread(str(image_files[0]))
                    if first_img is None:
                        print("Error: Could not load first image for polygon selection")
                        sys.exit(1)
                    
                    height, width = first_img.shape[:2]
                    sprite_width = width // cols
                    sprite_height = height // rows
                    
                    # Extract first sprite cell (top-left) for polygon selection
                    # Apply same padding that will be used for all sprites
                    x1 = 0 * sprite_width + padding
                    y1 = 0 * sprite_height + padding
                    x2 = (0 + 1) * sprite_width - padding
                    y2 = (0 + 1) * sprite_height - padding
                    first_sprite = first_img[y1:y2, x1:x2].copy()
                    
                    # Save temporary sprite for polygon selection
                    temp_sprite_path = os.path.join(input_path, "_temp_sprite_for_polygon.png")
                    cv2.imwrite(temp_sprite_path, first_sprite)
                    
                    print("Select polygon on the first sprite cell (this polygon will be applied to all sprites)...")
                    print(f"Sprite cell size: {sprite_width}x{sprite_height}")
                    polygon_points = get_interactive_polygon(temp_sprite_path)
                    
                    # Clean up temp file
                    if os.path.exists(temp_sprite_path):
                        os.remove(temp_sprite_path)
                    
                    if polygon_points is None:
                        print("Polygon selection cancelled. Exiting.")
                        sys.exit(1)
                else:
                    print("Error: No image files found for polygon selection")
                    sys.exit(1)
        
        split_all_frames_in_folder(input_path, rows, cols, output_base, padding, interactive, polygon_points)
    else:
        # Process single image
        output_folder = sys.argv[4] if len(sys.argv) > 4 else None
        padding = int(sys.argv[5]) if len(sys.argv) > 5 else 0
        split_sprite_grid(input_path, rows, cols, output_folder, padding)

