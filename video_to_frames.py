import cv2
import os
import sys

def get_video_info(video_path):
    """
    Get information about a video file without extracting frames.
    
    Args:
        video_path: Path to the video file
        
    Returns:
        Dictionary with video information, or None if error
    """
    # Check if video file exists
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found!")
        return None
    
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_path}'")
        return None
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    duration = total_frames / fps if fps > 0 else 0
    
    # Convert fourcc code to string
    try:
        fourcc_str = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
        # Clean up any null bytes
        fourcc_str = fourcc_str.replace('\x00', '')
        if not fourcc_str:
            fourcc_str = "Unknown"
    except:
        fourcc_str = "Unknown"
    
    cap.release()
    
    info = {
        'file': video_path,
        'fps': fps,
        'total_frames': total_frames,
        'width': width,
        'height': height,
        'duration': duration,
        'fourcc': fourcc_str,
        'file_size_mb': os.path.getsize(video_path) / (1024 * 1024) if os.path.exists(video_path) else 0
    }
    
    return info

def print_video_info(video_path):
    """
    Print video information in a formatted way.
    
    Args:
        video_path: Path to the video file
    """
    info = get_video_info(video_path)
    
    if info is None:
        return
    
    print("=" * 60)
    print("VIDEO INFORMATION")
    print("=" * 60)
    print(f"File:           {os.path.basename(info['file'])}")
    print(f"Full path:      {info['file']}")
    print(f"File size:      {info['file_size_mb']:.2f} MB")
    print()
    print(f"Resolution:     {info['width']} x {info['height']} pixels")
    print(f"Frame rate:     {info['fps']:.2f} FPS")
    print(f"Total frames:   {info['total_frames']:,}")
    print(f"Duration:       {info['duration']:.2f} seconds")
    
    # Convert duration to more readable format
    hours = int(info['duration'] // 3600)
    minutes = int((info['duration'] % 3600) // 60)
    seconds = int(info['duration'] % 60)
    if hours > 0:
        print(f"                {hours}h {minutes}m {seconds}s")
    elif minutes > 0:
        print(f"                {minutes}m {seconds}s")
    
    print(f"Codec:          {info['fourcc']}")
    print("=" * 60)
    
    # Calculate estimated output sizes
    print()
    print("ESTIMATED OUTPUT (if extracting frames):")
    print("-" * 60)
    
    # Estimate frame file sizes (rough approximation for PNG)
    # Average PNG frame size varies, but we'll estimate based on resolution
    estimated_frame_size_kb = (info['width'] * info['height'] * 3) / (1024 * 8)  # Rough estimate
    estimated_total_size_mb = (estimated_frame_size_kb * info['total_frames']) / 1024
    
    print(f"Estimated frames to extract: {info['total_frames']:,}")
    print(f"Estimated total size:       ~{estimated_total_size_mb:.1f} MB")
    print(f"Estimated per frame:        ~{estimated_frame_size_kb:.1f} KB")
    print()
    print("Note: Actual frame file sizes may vary significantly.")
    print("=" * 60)

def extract_frames(video_path, output_folder=None, frame_interval=1):
    """
    Extract frames from an MP4 video file.
    
    Args:
        video_path: Path to the input MP4 video file
        output_folder: Folder to save frames (default: 'frames' folder in same directory)
        frame_interval: Extract every Nth frame (1 = all frames, 2 = every other frame, etc.)
    """
    # Check if video file exists
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found!")
        return
    
    # Set default output folder
    if output_folder is None:
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_folder = f"{video_name}_frames"
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_path}'")
        return
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    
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
            
            cv2.imwrite(frame_path, frame)
            saved_count += 1
            
            if saved_count % 10 == 0:
                print(f"  Saved {saved_count} frames...", end='\r')
        
        frame_count += 1
    
    cap.release()
    
    print(f"\nDone! Extracted {saved_count} frames to '{output_folder}'")
    print(f"Frames saved as: frame_000000.png, frame_000001.png, etc.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Get info:      python video_to_frames.py <video_file.mp4> --info")
        print("  Extract:       python video_to_frames.py <video_file.mp4> [output_folder] [frame_interval]")
        print()
        print("Examples:")
        print("  # Get video information:")
        print("  python video_to_frames.py video.mp4 --info")
        print()
        print("  # Extract frames:")
        print("  python video_to_frames.py video.mp4")
        print("  python video_to_frames.py video.mp4 my_frames")
        print("  python video_to_frames.py video.mp4 my_frames 5  # Extract every 5th frame")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    # Check if user wants just the info
    if len(sys.argv) > 2 and sys.argv[2] == "--info":
        print_video_info(video_path)
    else:
        # Extract frames
        output_folder = sys.argv[2] if len(sys.argv) > 2 else None
        frame_interval = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        extract_frames(video_path, output_folder, frame_interval)

