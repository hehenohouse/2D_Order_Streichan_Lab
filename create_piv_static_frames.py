#!/usr/bin/env python3
"""
Create individual static frames from PIVlab .mat file
Generates 149 static images, one for each time frame
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import os
from pathlib import Path

def load_piv_timeseries_data(mat_file_path):
    """
    Load PIVlab .mat file and extract time series velocity data
    """
    print(f"Loading PIV data from: {mat_file_path}")
    
    # Load the .mat file
    mat_data = loadmat(mat_file_path)
    
    # Extract the original velocity data (contains all time frames)
    u_data = mat_data['u_original']  # Shape: (149, 1) where each element is a 2D array
    v_data = mat_data['v_original']  # Shape: (149, 1) where each element is a 2D array
    x_data = mat_data['x']          # Shape: (149, 1) where each element is a 2D array
    y_data = mat_data['y']          # Shape: (149, 1) where each element is a 2D array
    
    print(f"Data structure:")
    print(f"  u_original shape: {u_data.shape}")
    print(f"  v_original shape: {v_data.shape}")
    print(f"  x shape: {x_data.shape}")
    print(f"  y shape: {y_data.shape}")
    
    # Get the number of time frames
    n_frames = u_data.shape[0]
    print(f"  Number of time frames: {n_frames}")
    
    # Get the grid dimensions from the first frame
    u_first_frame = u_data[0, 0]
    print(f"  Grid dimensions (from first frame): {u_first_frame.shape}")
    
    return u_data, v_data, x_data, y_data, n_frames

def create_static_frames(u_data, v_data, x_data, y_data, n_frames, output_dir):
    """
    Create individual static images for each time frame
    """
    
    # Create coordinate grids (same for all frames)
    x_coords = x_data[0, 0]  # 2D array of x coordinates
    y_coords = y_data[0, 0]  # 2D array of y coordinates
    
    print(f"Coordinate grid: {x_coords.shape}")
    print(f"X range: {np.min(x_coords):.1f} to {np.max(x_coords):.1f}")
    print(f"Y range: {np.min(y_coords):.1f} to {np.max(y_coords):.1f}")
    
    # Calculate velocity magnitude statistics across all frames for consistent color scale
    all_velocities = []
    for frame in range(n_frames):
        u_frame = u_data[frame, 0]
        v_frame = v_data[frame, 0]
        vel_mag = np.sqrt(u_frame**2 + v_frame**2)
        # Filter out NaN and infinite values
        valid_velocities = vel_mag[np.isfinite(vel_mag)]
        all_velocities.extend(valid_velocities.flatten())
    
    all_velocities = np.array(all_velocities)
    # Remove any remaining NaN or infinite values
    all_velocities = all_velocities[np.isfinite(all_velocities)]
    
    if len(all_velocities) > 0:
        vmin = np.percentile(all_velocities, 2)   # Use 2nd percentile to avoid outliers
        vmax = np.percentile(all_velocities, 98)  # Use 98th percentile to avoid outliers
    else:
        vmin, vmax = 0, 1  # Fallback values
    
    print(f"Velocity magnitude range: {vmin:.3f} to {vmax:.3f}")
    print(f"Creating {n_frames} static frames...")
    
    # Create frames directory
    frames_dir = output_dir / "piv_frames"
    frames_dir.mkdir(exist_ok=True)
    
    # Create each frame
    for frame in range(n_frames):
        if frame % 10 == 0:  # Progress indicator
            print(f"  Processing frame {frame+1}/{n_frames}")
        
        # Get velocity data for current frame
        u_frame = u_data[frame, 0]
        v_frame = v_data[frame, 0]
        
        # Handle NaN values by replacing them with zeros
        u_frame = np.nan_to_num(u_frame, nan=0.0)
        v_frame = np.nan_to_num(v_frame, nan=0.0)
        
        vel_mag = np.sqrt(u_frame**2 + v_frame**2)
        
        # Create the plot
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Create quiver plot with vector arrows
        # Subsample vectors to reduce clutter
        step = 2  # Reduced step for more vectors
        quiver = ax.quiver(x_coords[::step, ::step], 
                          y_coords[::step, ::step],
                          u_frame[::step, ::step], 
                          v_frame[::step, ::step],
                          vel_mag[::step, ::step],
                          scale=3,  # Very small scale = very large arrows
                          scale_units='xy',
                          cmap='viridis',
                          alpha=0.9,
                          width=0.01,  # Very thick arrows
                          headwidth=6,  # Large arrow head
                          headlength=6) # Long arrow head
        
        ax.set_title(f'PIV Vector Field (23°C) - Frame {frame+1}/{n_frames}', fontsize=16)
        ax.set_xlabel('X Position (pixels)')
        ax.set_ylabel('Y Position (pixels)')
        ax.set_aspect('equal')
        
        # Set the color scale limits
        quiver.set_clim(vmin, vmax)
        
        # Add colorbar
        cbar = plt.colorbar(quiver, ax=ax)
        cbar.set_label('Velocity Magnitude')
        
        # Add statistics text
        stats_text = f'Frame: {frame+1}/{n_frames}\nMax: {np.max(vel_mag):.2f}\nMean: {np.mean(vel_mag):.2f}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Save the frame
        frame_filename = f"piv_frame_{frame+1:03d}.png"
        frame_path = frames_dir / frame_filename
        plt.savefig(frame_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"All {n_frames} frames saved to: {frames_dir}")
    return frames_dir

def main():
    """Main function to process PIV data and create static frames"""
    
    # Input file path
    mat_file_path = "/Users/gaoxinran/Desktop/Blender fuse/raw_data/PIV/PIVlab_23C.mat"
    
    # Check if file exists
    if not os.path.exists(mat_file_path):
        print(f"Error: File not found: {mat_file_path}")
        return
    
    # Create output directory
    output_dir = Path("/Users/gaoxinran/Desktop/Blender fuse/videos")
    output_dir.mkdir(exist_ok=True)
    
    try:
        # Load PIV data
        u_data, v_data, x_data, y_data, n_frames = load_piv_timeseries_data(mat_file_path)
        
        # Create static frames
        print("\nCreating individual static frames...")
        frames_dir = create_static_frames(u_data, v_data, x_data, y_data, n_frames, output_dir)
        
        print("\nProcess completed successfully!")
        print(f"Created {n_frames} static frames in: {frames_dir}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
