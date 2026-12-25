import logging
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

logger = logging.getLogger(__name__)

def visualize_loop_character_distribution(cascade, cid, loop_index=0, save_path=None):
    """
    Visualize the edge/screw character distribution along a loop using tangent analysis.
    
    Args:
        cascade: Cascade data
        cid: Cluster ID
        loop_index: Which loop to visualize
        save_path: Optional path to save the figure
    """
    if 'loops' not in cascade:
        logger.info("No loop data available")
        return

    if str(cid) not in cascade['loops']:
        logger.info(f"No loops found for cluster {cid}")
        return

    loops = cascade['loops'][str(cid)]
    if loop_index >= len(loops):
        logger.info(f"Loop index {loop_index} out of range")
        return
    
    loop = loops[loop_index]
    
    # Check if segment details are available
    if 'segment_details' not in loop or not loop['segment_details']:
        logger.info("No segment-wise character data available. Run analysis with use_segment_wise=True")
        return
    
    segments = loop['segment_details']
    
    # Create figure with subplots
    fig = plt.figure(figsize=(15, 10))
    
    # 1. 3D visualization of loop with color-coded segments
    ax1 = fig.add_subplot(221, projection='3d')
    
    # Plot each segment with color based on character
    for seg in segments:
        start = np.array(seg['start_point'])
        end = np.array(seg['end_point'])
        
        # Color based on character
        if seg['character'] == 'edge':
            color = 'red'
        elif seg['character'] == 'screw':
            color = 'blue'
        else:
            color = 'green'
        
        ax1.plot([start[0], end[0]], [start[1], end[1]], [start[2], end[2]], 
                color=color, linewidth=3, alpha=0.8)
        
        # Add tangent arrow at midpoint
        midpoint = (start + end) / 2
        tangent = np.array(seg['tangent']) * 2  # Scale for visibility
        ax1.quiver(midpoint[0], midpoint[1], midpoint[2],
                  tangent[0], tangent[1], tangent[2],
                  color='black', alpha=0.5, arrow_length_ratio=0.2)
    
    ax1.set_xlabel('X (Å)')
    ax1.set_ylabel('Y (Å)')
    ax1.set_zlabel('Z (Å)')
    ax1.set_title('Loop with Character-Coded Segments')
    
    # Add legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='red', lw=3, label='Edge'),
        Line2D([0], [0], color='blue', lw=3, label='Screw'),
        Line2D([0], [0], color='green', lw=3, label='Mixed')
    ]
    ax1.legend(handles=legend_elements)
    
    # 2. Character distribution along loop contour
    ax2 = fig.add_subplot(222)
    
    # Calculate cumulative distance
    cumulative_dist = [0]
    edge_fractions = []
    screw_fractions = []
    
    for seg in segments:
        cumulative_dist.append(cumulative_dist[-1] + seg['length'])
        edge_fractions.append(seg['edge_fraction'])
        screw_fractions.append(seg['screw_fraction'])
    
    # Plot as step function
    distances = cumulative_dist[:-1]
    ax2.step(distances, edge_fractions, 'r-', label='Edge fraction', where='post')
    ax2.step(distances, screw_fractions, 'b-', label='Screw fraction', where='post')
    ax2.fill_between(distances, edge_fractions, alpha=0.3, color='red', step='post')
    ax2.fill_between(distances, screw_fractions, alpha=0.3, color='blue', step='post')
    
    ax2.set_xlabel('Distance along loop (Å)')
    ax2.set_ylabel('Character fraction')
    ax2.set_title('Character Distribution Along Loop')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)
    
    # 3. Tangent angle distribution
    ax3 = fig.add_subplot(223)
    
    # Get habit plane normal
    if 'habit_plane' in loop:
        plane_normal = np.array(loop['habit_plane']['normal'])
        
        angles_to_normal = []
        for seg in segments:
            tangent = np.array(seg['tangent'])
            dot_product = np.clip(np.dot(tangent, plane_normal), -1.0, 1.0)
            angle = np.degrees(np.arccos(abs(dot_product)))
            angles_to_normal.append(angle)
        
        ax3.hist(angles_to_normal, bins=20, alpha=0.7, color='purple', edgecolor='black')
        ax3.axvline(90, color='red', linestyle='--', label='Pure edge (90°)')
        ax3.axvline(0, color='blue', linestyle='--', label='Pure screw (0°)')
        ax3.set_xlabel('Angle to plane normal (degrees)')
        ax3.set_ylabel('Number of segments')
        ax3.set_title('Distribution of Tangent Angles')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # 4. Summary statistics
    ax4 = fig.add_subplot(224)
    ax4.axis('off')
    
    # Calculate statistics
    total_length = sum(seg['length'] for seg in segments)
    edge_length = sum(seg['length'] * seg['edge_fraction'] for seg in segments)
    screw_length = sum(seg['length'] * seg['screw_fraction'] for seg in segments)
    
    edge_segments = sum(1 for seg in segments if seg['character'] == 'edge')
    screw_segments = sum(1 for seg in segments if seg['character'] == 'screw')
    mixed_segments = sum(1 for seg in segments if seg['character'] == 'mixed')
    
    # Display statistics
    stats_text = f"""Loop Character Analysis Summary
    
Total length: {total_length:.1f} Å
Number of segments: {len(segments)}

Overall character:
  • Edge fraction: {edge_length/total_length:.1%}
  • Screw fraction: {screw_length/total_length:.1%}
  • Character: {loop.get('character_analysis', {}).get('overall_character', 'N/A')}

Segment distribution:
  • Edge segments: {edge_segments} ({100*edge_segments/len(segments):.1f}%)
  • Screw segments: {screw_segments} ({100*screw_segments/len(segments):.1f}%)
  • Mixed segments: {mixed_segments} ({100*mixed_segments/len(segments):.1f}%)

Habit plane:
  • Family: {loop.get('habit_plane', {}).get('family', 'N/A')}
  • Confidence: {loop.get('habit_plane', {}).get('confidence', 'N/A')}
  • Deviation: {loop.get('habit_plane', {}).get('angle_deviation', 0):.1f}°
"""
    
    ax4.text(0.1, 0.9, stats_text, transform=ax4.transAxes, 
             verticalalignment='top', fontfamily='monospace', fontsize=10)
    
    plt.suptitle(f'Loop Character Analysis - Cluster {cid}, Loop {loop_index+1}', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_tangent_vectors_3d(cascade, cid, loop_index=0, scale=2.0):
    """
    Plot the loop with tangent vectors at each point.
    
    Args:
        cascade: Cascade data
        cid: Cluster ID
        loop_index: Which loop to visualize
        scale: Scale factor for tangent vectors
    """
    if 'loops' not in cascade:
        logger.info("No loop data available")
        return

    if str(cid) not in cascade['loops']:
        logger.info(f"No loops found for cluster {cid}")
        return

    loops = cascade['loops'][str(cid)]
    if loop_index >= len(loops):
        logger.info(f"Loop index {loop_index} out of range")
        return
    
    loop = loops[loop_index]
    points = np.array(loop['points'])
    
    if len(points) < 3:
        logger.info("Not enough points to visualize")
        return
    
    # Calculate tangents
    tangents = calculate_line_segment_tangent(points[:-1])  # Exclude last duplicate point
    
    # Create 3D plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot loop
    ax.plot(points[:, 0], points[:, 1], points[:, 2], 'k-', linewidth=2, label='Loop')
    ax.scatter(points[:-1, 0], points[:-1, 1], points[:-1, 2], c='red', s=50, label='Points')
    
    # Plot tangent vectors
    for i, (point, tangent) in enumerate(zip(points[:-1], tangents)):
        ax.quiver(point[0], point[1], point[2],
                 tangent[0]*scale, tangent[1]*scale, tangent[2]*scale,
                 color='blue', alpha=0.7, arrow_length_ratio=0.2)
    
    # Plot habit plane normal if available
    if 'habit_plane' in loop and 'normal' in loop['habit_plane']:
        center = np.mean(points[:-1], axis=0)
        normal = np.array(loop['habit_plane']['normal'])
        ax.quiver(center[0], center[1], center[2],
                 normal[0]*scale*2, normal[1]*scale*2, normal[2]*scale*2,
                 color='green', linewidth=3, alpha=0.8, arrow_length_ratio=0.2,
                 label='Habit plane normal')
    
    ax.set_xlabel('X (Å)')
    ax.set_ylabel('Y (Å)')
    ax.set_zlabel('Z (Å)')
    ax.set_title(f'Loop with Tangent Vectors - Cluster {cid}')
    ax.legend()
    
    # Equal aspect ratio
    max_range = np.array([points[:, 0].max()-points[:, 0].min(),
                         points[:, 1].max()-points[:, 1].min(),
                         points[:, 2].max()-points[:, 2].min()]).max() / 2.0
    mid_x = (points[:, 0].max()+points[:, 0].min()) * 0.5
    mid_y = (points[:, 1].max()+points[:, 1].min()) * 0.5
    mid_z = (points[:, 2].max()+points[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.show()