#!/usr/bin/env python3
"""
Habit Plane Visualization and Data Access

This module provides functions to:
1. Access habit plane information programmatically
2. Create interactive matplotlib plots showing points, lines, and fitted planes
"""
import logging

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from .habit_plane import calculate_habit_plane


logger = logging.getLogger(__name__)

def get_habit_plane_info(cascade, cid, loop_index=0):
    """
    Get habit plane information for a specific cluster and loop.
    
    Parameters:
    -----------
    cascade : dict
        Cascade data structure
    cid : int
        Cluster ID
    loop_index : int, default=0
        Loop index within the cluster (0 for first loop)
    
    Returns:
    --------
    dict : Habit plane information containing:
        - normal : array, plane normal vector
        - center : array, plane center point
        - crystal_plane : str, crystallographic plane family (e.g., '{111}')
        - plane_indices : tuple, Miller indices (e.g., (1,1,1))
        - confidence : str, confidence level ('high', 'medium', 'low')
        - angle_deviation : float, deviation from ideal plane in degrees
        - rms_distance : float, RMS distance of points to fitted plane
        - n_points : int, number of points used for fitting
        - points : array, actual points used for fitting (for visualization)
        - lines_info : list, information about individual lines
    """
    
    if 'hull' not in cascade or cid not in cascade['hull']:
        raise ValueError(f"Cluster {cid} not found in cascade hull data")
    
    cluster_hull = cascade['hull'][cid]
    if 'lines' not in cluster_hull or loop_index >= len(cluster_hull['lines']):
        raise ValueError(f"Loop {loop_index} not found in cluster {cid}")
    
    # Get the lines for this loop
    loop_lines = cluster_hull['lines'][loop_index]
    
    # Calculate habit plane with debug to get detailed info
    habit_plane_data = calculate_habit_plane(
        loop_lines, cascade, cid,
        debug=False,  # We'll extract points ourselves
        return_points=True  # Request points to be returned
    )
    
    if habit_plane_data is None:
        raise ValueError(f"Could not calculate habit plane for cluster {cid}, loop {loop_index}")
    
    # Extract points and line information for visualization
    all_points = []
    lines_info = []
    
    for line_idx, line in enumerate(loop_lines):
        if 'mainPoints' not in line:
            continue
        
        main_points = line['mainPoints']
        if len(main_points) >= 2:
            # Get coordinates
            coords = [cascade['coords'][cascade['clusters'][cid][idx]][:3] for idx in main_points]
            
            # Calculate line length
            line_length = 0.0
            for i in range(len(coords) - 1):
                line_length += np.linalg.norm(np.array(coords[i+1]) - np.array(coords[i]))
            
            # Get line direction if available
            line_direction = None
            if 'forceAlign' in line and 'eq' in line['forceAlign']:
                line_direction = line['forceAlign']['eq'].t
            
            lines_info.append({
                'index': line_idx,
                'points': coords,
                'length': line_length,
                'direction': line_direction,
                'n_points': len(coords)
            })
            
            all_points.extend(coords)
    
    # Add the extracted points to the habit plane data
    habit_plane_data['points'] = np.array(all_points)
    habit_plane_data['lines_info'] = lines_info
    
    return habit_plane_data


def plot_habit_plane_interactive(cascade, cid, loop_index=0, show_lines=True, show_points=True, 
                                show_plane=True, plane_size=10, alpha_plane=0.3):
    """
    Create an interactive 3D matplotlib plot showing points, lines, and fitted habit plane.
    
    Parameters:
    -----------
    cascade : dict
        Cascade data structure
    cid : int
        Cluster ID
    loop_index : int, default=0
        Loop index within the cluster
    show_lines : bool, default=True
        Whether to show individual dislocation lines
    show_points : bool, default=True
        Whether to show points used for plane fitting
    show_plane : bool, default=True
        Whether to show the fitted plane surface
    plane_size : float, default=10
        Size of the plane surface to display
    alpha_plane : float, default=0.3
        Transparency of the plane surface
    
    Returns:
    --------
    fig, ax : matplotlib figure and axis objects
    """
    
    # Get habit plane information
    habit_info = get_habit_plane_info(cascade, cid, loop_index)
    
    # Create 3D plot
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    points = habit_info['points']
    normal = habit_info['normal']
    center = habit_info['center']
    lines_info = habit_info['lines_info']
    
    # Plot individual lines with different colors
    if show_lines and lines_info:
        colors = plt.cm.tab10(np.linspace(0, 1, len(lines_info)))
        
        for i, line_info in enumerate(lines_info):
            line_points = np.array(line_info['points'])
            if len(line_points) > 1:
                ax.plot(line_points[:, 0], line_points[:, 1], line_points[:, 2], 
                       'o-', color=colors[i], linewidth=2, markersize=6,
                       label=f'Line {line_info["index"]} ({line_info["n_points"]} pts, {line_info["length"]:.1f}Å)')
    
    # Plot all points used for plane fitting
    if show_points:
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
                  c='red', s=50, alpha=0.8, label=f'Fitting Points ({len(points)})')
    
    # Plot plane center
    ax.scatter([center[0]], [center[1]], [center[2]], 
              c='blue', s=200, marker='*', label='Plane Center')
    
    # Create and plot the fitted plane
    if show_plane:
        # Create a grid around the center
        # Find the extent of the points to size the plane appropriately
        min_coords = points.min(axis=0)
        max_coords = points.max(axis=0)
        extent = max_coords - min_coords
        plane_extent = max(extent) * 0.8  # Make plane slightly smaller than point cloud
        
        # Create two orthogonal vectors perpendicular to the normal
        # Use Gram-Schmidt to create orthonormal basis
        if abs(normal[0]) < 0.9:
            v1 = np.array([1, 0, 0])
        else:
            v1 = np.array([0, 1, 0])
        
        # Make v1 orthogonal to normal
        v1 = v1 - np.dot(v1, normal) * normal
        v1 = v1 / np.linalg.norm(v1)
        
        # Create second orthogonal vector
        v2 = np.cross(normal, v1)
        v2 = v2 / np.linalg.norm(v2)
        
        # Create grid
        u = np.linspace(-plane_extent/2, plane_extent/2, 20)
        v = np.linspace(-plane_extent/2, plane_extent/2, 20)
        U, V = np.meshgrid(u, v)
        
        # Calculate plane points
        plane_points = center[:, np.newaxis, np.newaxis] + U[np.newaxis, :, :] * v1[:, np.newaxis, np.newaxis] + V[np.newaxis, :, :] * v2[:, np.newaxis, np.newaxis]
        
        # Plot the plane surface
        ax.plot_surface(plane_points[0], plane_points[1], plane_points[2], 
                       alpha=alpha_plane, color='yellow', label='Fitted Plane')
        
        # Plot plane normal vector
        normal_scale = plane_extent * 0.3
        ax.quiver(center[0], center[1], center[2], 
                 normal[0], normal[1], normal[2], 
                 length=normal_scale, color='green', arrow_length_ratio=0.1,
                 linewidth=3, label='Plane Normal')
    
    # Set labels and title
    ax.set_xlabel('X (Å)')
    ax.set_ylabel('Y (Å)')
    ax.set_zlabel('Z (Å)')
    
    # Create informative title
    title = f"Cluster {cid}, Loop {loop_index}: Habit Plane {habit_info['crystal_plane']}\n"
    title += f"Confidence: {habit_info['confidence']}, "
    title += f"Deviation: {habit_info['angle_deviation']:.1f}°, "
    title += f"RMS: {habit_info['rms_distance']:.3f} Å"
    ax.set_title(title, fontsize=12, pad=20)
    
    # Add legend
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Make axes equal
    # Get the range for each dimension
    x_range = [points[:, 0].min(), points[:, 0].max()]
    y_range = [points[:, 1].min(), points[:, 1].max()]
    z_range = [points[:, 2].min(), points[:, 2].max()]
    
    # Find the maximum range
    max_range = max(x_range[1] - x_range[0], y_range[1] - y_range[0], z_range[1] - z_range[0])
    
    # Set equal aspect ratio
    mid_x = (x_range[0] + x_range[1]) / 2
    mid_y = (y_range[0] + y_range[1]) / 2
    mid_z = (z_range[0] + z_range[1]) / 2
    
    ax.set_xlim(mid_x - max_range/2, mid_x + max_range/2)
    ax.set_ylim(mid_y - max_range/2, mid_y + max_range/2)
    ax.set_zlim(mid_z - max_range/2, mid_z + max_range/2)
    
    plt.tight_layout()
    
    # Print habit plane info to console
    logger.info(f"\n=== Habit Plane Information ===")
    logger.info(f"Cluster: {cid}, Loop: {loop_index}")
    logger.info(f"Crystal Plane: {habit_info['crystal_plane']} {habit_info['plane_indices']}")
    logger.info(f"Confidence: {habit_info['confidence']}")
    logger.info(f"Angle Deviation: {habit_info['angle_deviation']:.2f}°")
    logger.info(f"RMS Distance: {habit_info['rms_distance']:.3f} Å")
    logger.info(f"Number of Points: {habit_info['n_points']}")
    logger.info(f"Plane Normal: [{normal[0]:.6f}, {normal[1]:.6f}, {normal[2]:.6f}]")
    logger.info(f"Plane Center: [{center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}] Å")
    logger.info(f"Number of Lines: {len(lines_info)}")
    for i, line_info in enumerate(lines_info):
        logger.info(f"  Line {line_info['index']}: {line_info['n_points']} points, {line_info['length']:.1f} Å")
    
    return fig, ax


def plot_all_habit_planes(cascade, cid, **kwargs):
    """
    Plot all habit planes for all loops in a cluster.
    
    Parameters:
    -----------
    cascade : dict
        Cascade data structure
    cid : int
        Cluster ID
    **kwargs : 
        Additional arguments passed to plot_habit_plane_interactive
    
    Returns:
    --------
    list : List of (fig, ax) tuples for each loop
    """
    
    if 'hull' not in cascade or cid not in cascade['hull']:
        raise ValueError(f"Cluster {cid} not found in cascade hull data")
    
    cluster_hull = cascade['hull'][cid]
    if 'lines' not in cluster_hull:
        raise ValueError(f"No lines found for cluster {cid}")
    
    num_loops = len(cluster_hull['lines'])
    plots = []
    
    for loop_index in range(num_loops):
        try:
            fig, ax = plot_habit_plane_interactive(cascade, cid, loop_index, **kwargs)
            plots.append((fig, ax))
        except Exception as e:
            logger.info(f"Could not plot loop {loop_index}: {e}")
    
    return plots