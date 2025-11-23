"""Video frame extraction functionality"""

import cv2
import os
from pathlib import Path
import pygame


def extract_frames_from_video(video_path, output_folder, frame_interval=1, progress_callback=None):
    """
    Extract frames from a video file.
    
    Args:
        video_path: Path to the input video file
        output_folder: Folder to save frames
        frame_interval: Extract every Nth frame (1 = all frames, 2 = every other frame, etc.)
        progress_callback: Optional callback function(current, total) for progress updates
    
    Returns:
        List of pygame.Surface objects for the extracted frames, or None if error
    """
    # Check if video file exists
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found!")
        return None
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_path}'")
        return None
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"Video Info:")
    print(f"  File: {video_path}")
    print(f"  FPS: {fps:.2f}")
    print(f"  Total frames: {total_frames}")
    print(f"  Duration: {duration:.2f} seconds")
    print(f"  Extracting every {frame_interval} frame(s)")
    print(f"  Output folder: {output_folder}")
    print()
    
    frame_count = 0
    saved_count = 0
    pygame_frames = []
    
    print("Extracting frames...")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Save frame if it matches the interval
        if frame_count % frame_interval == 0:
            # Format frame number with leading zeros
            frame_filename = f"frame_{saved_count:06d}.png"
            frame_path = os.path.join(output_folder, frame_filename)
            
            # Save frame to disk
            cv2.imwrite(frame_path, frame)
            
            # Convert BGR to RGB for pygame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert to pygame surface
            frame_surface = pygame.surfarray.make_surface(frame_rgb.swapaxes(0, 1))
            
            pygame_frames.append(frame_surface)
            saved_count += 1
            
            # Call progress callback if provided
            if progress_callback:
                progress_callback(saved_count, total_frames // frame_interval)
            
            if saved_count % 10 == 0:
                print(f"  Saved {saved_count} frames...", end='\r')
        
        frame_count += 1
    
    cap.release()
    
    print(f"\nDone! Extracted {saved_count} frames to '{output_folder}'")
    return pygame_frames


def get_video_info(video_path):
    """
    Get information about a video file.
    
    Args:
        video_path: Path to the video file
        
    Returns:
        Dictionary with video information, or None if error
    """
    if not os.path.exists(video_path):
        return None
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return None
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0
    
    cap.release()
    
    return {
        'fps': fps,
        'total_frames': total_frames,
        'width': width,
        'height': height,
        'duration': duration
    }

