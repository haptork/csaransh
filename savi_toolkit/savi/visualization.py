import logging
import os
import plotly.graph_objects as go
import numpy as np
from scipy.interpolate import splprep, splev
import matplotlib.pyplot as plt
from .utils import unwrap_coordinates, format_miller_indices, get_direction_family_description


logger = logging.getLogger(__name__)

def draw_hcp_unit_cell(fig, a, c, origin=(0, 0, 0), color='gray', opacity=0.3, name='HCP Unit Cell'):
    """
    Draw an HCP unit cell (hexagonal prism) on a plotly figure.

    Args:
        fig: Plotly figure object
        a: Lattice parameter a (basal plane)
        c: Lattice parameter c (height)
        origin: Origin point (x, y, z)
        color: Line color
        opacity: Line opacity
        name: Legend name
    """
    ox, oy, oz = origin

    # Hexagon vertices in basal plane (z=0 and z=c)
    angles = np.linspace(0, 2 * np.pi, 7)[:-1]  # 6 vertices

    # Bottom hexagon
    x_bot = ox + a * np.cos(angles)
    y_bot = oy + a * np.sin(angles)
    z_bot = np.full(6, oz)

    # Top hexagon
    x_top = ox + a * np.cos(angles)
    y_top = oy + a * np.sin(angles)
    z_top = np.full(6, oz + c)

    # Draw bottom hexagon
    fig.add_trace(go.Scatter3d(
        x=np.append(x_bot, x_bot[0]),
        y=np.append(y_bot, y_bot[0]),
        z=np.append(z_bot, z_bot[0]),
        mode='lines',
        line=dict(color=color, width=2),
        opacity=opacity,
        name=name,
        showlegend=True
    ))

    # Draw top hexagon
    fig.add_trace(go.Scatter3d(
        x=np.append(x_top, x_top[0]),
        y=np.append(y_top, y_top[0]),
        z=np.append(z_top, z_top[0]),
        mode='lines',
        line=dict(color=color, width=2),
        opacity=opacity,
        showlegend=False
    ))

    # Draw vertical edges
    for i in range(6):
        fig.add_trace(go.Scatter3d(
            x=[x_bot[i], x_top[i]],
            y=[y_bot[i], y_top[i]],
            z=[z_bot[i], z_top[i]],
            mode='lines',
            line=dict(color=color, width=2),
            opacity=opacity,
            showlegend=False
        ))


def draw_hcp_unit_cell_mpl(ax, a, c, origin=(0, 0, 0), color='gray', alpha=0.3, linewidth=1):
    """
    Draw an HCP unit cell (hexagonal prism) on a matplotlib 3D axes.

    Args:
        ax: Matplotlib 3D axes
        a: Lattice parameter a (basal plane)
        c: Lattice parameter c (height)
        origin: Origin point (x, y, z)
        color: Line color
        alpha: Line opacity
        linewidth: Line width
    """
    ox, oy, oz = origin

    # Hexagon vertices
    angles = np.linspace(0, 2 * np.pi, 7)[:-1]

    # Bottom and top hexagon vertices
    x_bot = ox + a * np.cos(angles)
    y_bot = oy + a * np.sin(angles)
    z_bot = np.full(6, oz)

    x_top = ox + a * np.cos(angles)
    y_top = oy + a * np.sin(angles)
    z_top = np.full(6, oz + c)

    # Draw bottom hexagon
    for i in range(6):
        j = (i + 1) % 6
        ax.plot([x_bot[i], x_bot[j]], [y_bot[i], y_bot[j]], [z_bot[i], z_bot[j]],
                color=color, alpha=alpha, linewidth=linewidth)

    # Draw top hexagon
    for i in range(6):
        j = (i + 1) % 6
        ax.plot([x_top[i], x_top[j]], [y_top[i], y_top[j]], [z_top[i], z_top[j]],
                color=color, alpha=alpha, linewidth=linewidth)

    # Draw vertical edges
    for i in range(6):
        ax.plot([x_bot[i], x_top[i]], [y_bot[i], y_top[i]], [z_bot[i], z_top[i]],
                color=color, alpha=alpha, linewidth=linewidth)


def plotDefectLoop(data, coords, compLines, bulkPoints, borderPoints, loops, show_vertices=False, box_size=None, color_segments_by_character=False):
    """
    Plot defect loop with cubic spline interpolation for smoother visualization.
    Parameters:
        data: Dictionary containing defect data
        coords: Array of coordinates
        compLines: Component lines to plot
        bulkPoints: Points in the bulk
        borderPoints: Points on the border
        loops: Loops to plot
        show_vertices: Whether to show the original vertices as markers (default: False)
        box_size: Size of simulation box for PBC handling (default: None = no PBC)
        color_segments_by_character: Whether to color loop segments by their dislocation character (edge/screw/mixed) instead of uniform loop colors (default: False)
    """
    # Check if box_size is provided for PBC handling
    use_pbc = box_size is not None and (isinstance(box_size, (int, float)) or np.any(np.array(box_size) > 0))
    
    # --- Modern Color Palette based on original families for Loops ---
    loopColor = [
        '#343a40',  # Modern Black/Dark Grey
        '#007bff',  # Modern Blue
        '#c94c4c',  # Modern Red/Crimson
        '#28a745',  # Modern Green
        '#6f42c1',  # Modern Purple
        '#fd7e14',  # Modern Orange
    ]

    # --- Color for Border Points ---
    border_point_color = '#88033c'  # Vibrant modern pink/magenta

    # Other modern colors
    comp_line_color = 'slategray'
    bulk_point_color = 'lightsteelblue'
    vacancy_point_color = '#7f7f7f'  # Grey
    freeI_point_color = '#e76f51'    # Modern coral/orange for interstitials

    # --- Character-based Colors for Segment Coloring ---
    character_colors = {
        'edge': '#007bff',    # Blue (consistent with matplotlib version)
        'screw': '#dc3545',   # Red (consistent with matplotlib version)  
        'mixed': '#28a745',   # Green (consistent with matplotlib version)
        'unknown': '#6c757d'  # Gray (fallback)
    }
    
    # --- Gradient colorscale for smooth character transitions ---
    character_colorscale = [
        [0.0, '#28a745'],   # Pure edge = green
        [0.5, '#007bff'],   # Mixed = blue  
        [1.0, '#dc3545']    # Pure screw = red
    ]
    
    def create_character_hover_texts(loop_name, color_values, x_coords, y_coords, z_coords):
        """Create hover texts for character gradient coloring."""
        hover_texts = []
        for i, (sf, x, y, z) in enumerate(zip(color_values, x_coords, y_coords, z_coords)):
            # Since we use sin² + cos² = 1, percentages naturally sum to 100%
            edge_percent = (1.0 - sf) * 100  # Edge fraction from sin²(θ)
            screw_percent = sf * 100         # Screw fraction from cos²(θ)
            # edge_percent + screw_percent = 100% naturally
            
            if sf < 0.33:
                char_type = "Edge"
            elif sf < 0.67:
                char_type = "Mixed"
            else:
                char_type = "Screw"
            
            hover_text = (
                f"<b>{loop_name}</b><br>"
                f"X: {x:.2f}, Y: {y:.2f}, Z: {z:.2f}<br>"
                f"<b>Character: {char_type}</b><br>"
                f"Edge: {edge_percent:.1f}%, Screw: {screw_percent:.1f}%"
            )
            hover_texts.append(hover_text)
        return hover_texts

    def orient_to_color(orient):
        r_factor = orient[0]
        g_factor = orient[1]
        r_val = int(r_factor * 200 + 20)
        g_val = int(g_factor * 200 + 20)
        b_val = int((1 - (r_factor + g_factor) / 2) * 200 + 55)
        r_val = max(0, min(255, r_val))
        g_val = max(0, min(255, g_val))
        b_val = max(0, min(255, b_val))
        return f'rgb({r_val}, {g_val}, {b_val})'

    fig = go.Figure()

    # --- Plot compLines ---
    if compLines:
        for compLine_idx, compLine_data in enumerate(compLines):
            if not (isinstance(compLine_data, tuple) and len(compLine_data) == 3): 
                continue
            
            paths_indices_list, path_ids = compLine_data[0], compLine_data[1]
            orient_list = compLine_data[2] if len(compLine_data) > 2 else [None] * len(paths_indices_list)
            if not (isinstance(paths_indices_list, list) and isinstance(path_ids, list) and len(paths_indices_list) == len(path_ids)): 
                continue
                
            for i, ln_indices in enumerate(paths_indices_list):
                if not hasattr(ln_indices, '__iter__') or len(ln_indices) == 0: 
                    continue
                    
                try:
                    points_coords = coords[np.array(ln_indices, dtype=int)]
                    
                    # Apply PBC unwrapping if enabled
                    if use_pbc and len(points_coords) > 1:
                        points_coords = unwrap_coordinates(points_coords, box_size)
                        
                except (IndexError, TypeError): 
                    continue

                cur_orient = orient_list[i]
                if cur_orient and isinstance(cur_orient, tuple) and len(cur_orient) >= 2:
                    # For type1 orientation values like (1,1,0), use the orientName mapping
                    # and the loopColor palette
                    orient_sum = sum(cur_orient)
                    if orient_sum > 0 and orient_sum < len(loopColor):
                        line_color = loopColor[orient_sum]
                    else:
                        # Convert to normalized (r,g) values expected by orient_to_color
                        r_factor = cur_orient[0] / max(1, sum(cur_orient))
                        g_factor = cur_orient[1] / max(1, sum(cur_orient))
                        line_color = orient_to_color((r_factor, g_factor))
                else:
                    line_color = comp_line_color
                
                fig.add_trace(go.Scatter3d(
                    x=points_coords[:, 0], y=points_coords[:, 1], z=points_coords[:, 2],
                    mode='lines+markers',
                    marker=dict(size=2.0, color=line_color, opacity=0.6),
                    line=dict(color=line_color, width=2.5),
                    name=f'Line-{path_ids[i]}',
                    showlegend=False
                ))
                    
    # --- Plot Loops with cubic splines ---
    if loops:
        for loop_idx, loop_data in enumerate(loops):
            # Handle both old and new format
            vertices_indices_or_coords = loop_data['points']
            orient_val = loop_data['orient']
            loop_length = loop_data.get('length', 0)
            is_significant = loop_data.get('is_significant', True)
            significance_text = " - Significant" if is_significant else " - Non-significant"
            loop_name = f'Loop {loop_idx+1} (Length: {loop_length:.2f}Å){significance_text}'
            loop_opacity = 1.0 if is_significant else 0.4
                
            # Get vertices coordinates
            vertices_coords_np = np.array([])
            if isinstance(vertices_indices_or_coords, (list, np.ndarray)) and len(vertices_indices_or_coords) > 0:
                if all(isinstance(vc, (int, np.integer)) for vc in vertices_indices_or_coords):  # If indices
                    try: 
                        vertices_coords_np = coords[np.array(vertices_indices_or_coords, dtype=int)]
                    except (IndexError, TypeError): 
                        continue
                else:  # If already coordinates
                    vertices_coords_np = np.array(vertices_indices_or_coords)
            else: 
                continue
            
            if vertices_coords_np.ndim != 2 or vertices_coords_np.shape[1] != 3 or vertices_coords_np.shape[0] == 0: 
                continue

            # Apply PBC unwrapping if enabled
            if use_pbc and len(vertices_coords_np) > 1:
                vertices_coords_np = unwrap_coordinates(vertices_coords_np, box_size)

            # Check if we should use segment-wise character coloring
            use_character_coloring = color_segments_by_character and 'character_analysis' in loop_data and 'segments' in loop_data['character_analysis']
            
            if use_character_coloring:
                # Update loop name to include character information (fractions naturally sum to 100%)
                char_data = loop_data['character_analysis']
                overall_char = char_data['overall_character']
                edge_percent = char_data['overall_edge_fraction']
                screw_percent = char_data['overall_screw_fraction']
                loop_name = f'Loop {loop_idx+1} [{overall_char.title()}] (E:{edge_percent:.1%} S:{screw_percent:.1%}){significance_text}'
            
            # Determine loop color based on orientation (fallback for non-character mode)
            current_loop_color = loopColor[0]  # Default
            if isinstance(orient_val, (int, np.integer)):
                current_loop_color = loopColor[orient_val % len(loopColor)]
            elif isinstance(orient_val, (list, tuple)) and len(orient_val) == 2:
                current_loop_color = orient_to_color(orient_val)

            # For spline interpolation, check if loop is closed (first point = last point)
            is_closed = np.allclose(vertices_coords_np[0], vertices_coords_np[-1])
            
            # For a periodic spline we need unique points
            if is_closed and vertices_coords_np.shape[0] > 1:
                unique_vertices = vertices_coords_np[:-1]
            else:
                unique_vertices = vertices_coords_np
            
            # Need at least 3 points for proper cubic spline interpolation if periodic
            # Need at least 4 points for cubic spline if not periodic
            min_points_required = 3 if is_closed else 4
            
            # Handle different cases based on number of points
            if unique_vertices.shape[0] >= min_points_required:
                try:
                    # Set s=0 to force interpolation through points
                    # Set k=min(3, n-1) to handle cases with fewer points
                    n_points = unique_vertices.shape[0]
                    k_value = min(3, n_points-1)
                    
                    # Use periodic boundary conditions if closed loop
                    tck, u = splprep(
                        [unique_vertices[:,0], unique_vertices[:,1], unique_vertices[:,2]], 
                        s=0,  # s=0 enforces interpolation through points
                        k=k_value,
                        per=is_closed  # Periodic if closed loop
                    )
                    
                    # Generate smooth curve with more points for visualization
                    # Adaptive number of points based on original vertices
                    n_points_spline = max(100, n_points * 10)
                    u_new = np.linspace(0, 1, n_points_spline)
                    x_new, y_new, z_new = splev(u_new, tck)
                    
                    # Handle character-based gradient coloring or standard coloring
                    if use_character_coloring and 'segments' in char_data:
                        # Create gradient coloring based on character data
                        segments = char_data['segments']
                        
                        # Map screw_fraction values to color positions for gradient
                        color_values = []
                        segment_screw_fractions = []
                        
                        # Extract screw fractions from segments
                        for seg in segments:
                            if 'screw_fraction' in seg:
                                segment_screw_fractions.append(seg['screw_fraction'])
                            else:
                                # Fallback based on character type
                                if seg['character'] == 'screw':
                                    segment_screw_fractions.append(1.0)
                                elif seg['character'] == 'edge':
                                    segment_screw_fractions.append(0.0)
                                else:  # mixed
                                    segment_screw_fractions.append(0.5)
                        
                        # Interpolate character values along the spline
                        if len(segment_screw_fractions) == len(unique_vertices):
                            # Create smooth interpolation of screw fractions along spline
                            # For closed loops, ensure smooth transition at junction
                            if is_closed:
                                # Add the first point's color value at the end for smooth wrapping
                                segment_screw_fractions_wrapped = segment_screw_fractions + [segment_screw_fractions[0]]
                                u_segments = np.linspace(0, 1, len(segment_screw_fractions_wrapped))
                                color_values = np.interp(u_new, u_segments, segment_screw_fractions_wrapped)
                            else:
                                u_segments = np.linspace(0, 1, len(segment_screw_fractions))
                                color_values = np.interp(u_new, u_segments, segment_screw_fractions)
                        else:
                            # Fallback to uniform character
                            overall_screw_frac = char_data.get('overall_screw_fraction', 0.5)
                            color_values = [overall_screw_frac] * len(u_new)
                        
                        # Prepare detailed hover data
                        hover_texts = create_character_hover_texts(loop_name, color_values, x_new, y_new, z_new)
                        
                        # Clamp color values to 0.2-0.8 range for better visual distinction
                        color_values = np.clip(color_values, 0.2, 0.8)
                        
                        # Draw the smooth spline curve with gradient coloring
                        fig.add_trace(go.Scatter3d(
                            x=x_new, y=y_new, z=z_new,
                            mode='lines',
                            line=dict(
                                color=color_values,
                                colorscale=character_colorscale,
                                cmin=0.2,  # Fix minimum to 0.2 (pure edge)
                                cmax=0.8,  # Fix maximum to 0.8 (pure screw)
                                width=8,
                                colorbar=dict(
                                    title="Character",
                                    tickvals=[0.2, 0.5, 0.8],
                                    ticktext=["Edge", "Mixed", "Screw"],
                                    x=1.02,  # Position colorbar closer to plot
                                    len=0.6,  # Make colorbar shorter (60% of plot height)
                                    thickness=15,  # Make colorbar thinner
                                    yanchor="middle",  # Center vertically
                                    y=0.5  # Position at middle of plot
                                )
                            ),
                            name=loop_name,
                            opacity=loop_opacity,
                            showlegend=True,
                            hovertemplate='%{hovertext}<extra></extra>',
                            hovertext=hover_texts
                        ))
                    else:
                        # Standard single-color spline curve
                        fig.add_trace(go.Scatter3d(
                            x=x_new, y=y_new, z=z_new,
                            mode='lines',
                            line=dict(color=current_loop_color, width=8),
                            name=loop_name,
                            opacity=loop_opacity
                        ))
                    
                    # Optionally plot the original vertices as markers
                    if show_vertices:
                        fig.add_trace(go.Scatter3d(
                            x=unique_vertices[:,0], y=unique_vertices[:,1], z=unique_vertices[:,2],
                            mode='markers',
                            marker=dict(size=4, color=current_loop_color, opacity=0.8 * loop_opacity),
                            name=f'Loop {loop_idx+1} Vertices',
                            showlegend=False
                        ))
                        
                except Exception as e:
                    # Fall back to simple line plotting if spline fails
                    if use_character_coloring and 'segments' in char_data:
                        # Create gradient colors even for simple line fallback
                        segments = char_data['segments']
                        segment_screw_fractions = []
                        
                        for seg in segments:
                            if 'screw_fraction' in seg:
                                segment_screw_fractions.append(seg['screw_fraction'])
                            else:
                                # Fallback based on character type
                                if seg['character'] == 'screw':
                                    segment_screw_fractions.append(1.0)
                                elif seg['character'] == 'edge':
                                    segment_screw_fractions.append(0.0)
                                else:  # mixed
                                    segment_screw_fractions.append(0.5)
                        
                        # Create color values for vertices
                        if len(segment_screw_fractions) >= len(unique_vertices):
                            color_values = segment_screw_fractions[:len(unique_vertices)]
                        else:
                            overall_screw_frac = char_data.get('overall_screw_fraction', 0.5)
                            color_values = [overall_screw_frac] * len(unique_vertices)
                        
                        # Clamp color values to 0.2-0.8 range for better visual distinction
                        color_values = np.clip(color_values, 0.2, 0.8)
                        
                        # Draw with gradient coloring
                        if is_closed:
                            # For closed loops, append first point and color value to end
                            x_coords = np.append(vertices_coords_np[:,0], vertices_coords_np[0,0])
                            y_coords = np.append(vertices_coords_np[:,1], vertices_coords_np[0,1])
                            z_coords = np.append(vertices_coords_np[:,2], vertices_coords_np[0,2])
                            color_vals = color_values + [color_values[0]]
                            # Create hover data for closed loop
                            hover_texts = create_character_hover_texts(loop_name, color_vals, x_coords, y_coords, z_coords)
                        else:
                            x_coords = vertices_coords_np[:,0]
                            y_coords = vertices_coords_np[:,1]
                            z_coords = vertices_coords_np[:,2]
                            color_vals = color_values
                            # Create hover data for open loop
                            hover_texts = create_character_hover_texts(loop_name, color_vals, x_coords, y_coords, z_coords)
                        
                        fig.add_trace(go.Scatter3d(
                            x=x_coords, y=y_coords, z=z_coords,
                            mode='lines',
                            line=dict(
                                color=color_vals,
                                colorscale=character_colorscale,
                                cmin=0.2,  # Fix minimum to 0.2 (pure edge)
                                cmax=0.8,  # Fix maximum to 0.8 (pure screw)
                                width=8,
                                colorbar=dict(
                                    title="Character",
                                    tickvals=[0.2, 0.5, 0.8],
                                    ticktext=["Edge", "Mixed", "Screw"],
                                    x=1.1
                                )
                            ),
                            name=loop_name,
                            opacity=loop_opacity,
                            hovertemplate='%{hovertext}<extra></extra>',
                            hovertext=hover_texts
                        ))
                    else:
                        # Standard fallback - single color
                        # For closed loops, append first point to end
                        if is_closed:
                            fig.add_trace(go.Scatter3d(
                                x=vertices_coords_np[:,0], y=vertices_coords_np[:,1], z=vertices_coords_np[:,2],
                                mode='lines', 
                                line=dict(color=current_loop_color, width=8), 
                                name=loop_name,
                                opacity=loop_opacity
                            ))
                        else:
                            # For open paths
                            fig.add_trace(go.Scatter3d(
                                x=vertices_coords_np[:,0], y=vertices_coords_np[:,1], z=vertices_coords_np[:,2],
                                mode='lines', 
                                line=dict(color=current_loop_color, width=8), 
                                name=loop_name,
                                opacity=loop_opacity
                            ))
                    
                    # Always show vertices in fallback mode
                    if show_vertices:
                        fig.add_trace(go.Scatter3d(
                            x=vertices_coords_np[:,0], y=vertices_coords_np[:,1], z=vertices_coords_np[:,2],
                            mode='markers',
                            marker=dict(size=4, color=current_loop_color, opacity=0.8 * loop_opacity),
                            name=f'Loop {loop_idx+1} Vertices',
                            showlegend=False
                        ))
            else:
                # Not enough points for spline, fall back to line segments
                if use_character_coloring and 'segments' in char_data:
                    # Create gradient colors even with few points
                    segments = char_data['segments']
                    segment_screw_fractions = []
                    
                    for seg in segments:
                        if 'screw_fraction' in seg:
                            segment_screw_fractions.append(seg['screw_fraction'])
                        else:
                            # Fallback based on character type
                            if seg['character'] == 'screw':
                                segment_screw_fractions.append(1.0)
                            elif seg['character'] == 'edge':
                                segment_screw_fractions.append(0.0)
                            else:  # mixed
                                segment_screw_fractions.append(0.5)
                    
                    # Create color values for vertices
                    if len(segment_screw_fractions) >= len(unique_vertices):
                        color_values = segment_screw_fractions[:len(unique_vertices)]
                    else:
                        overall_screw_frac = char_data.get('overall_screw_fraction', 0.5)
                        color_values = [overall_screw_frac] * len(unique_vertices)
                    
                    # Clamp color values to 0.2-0.8 range for better visual distinction
                    color_values = np.clip(color_values, 0.2, 0.8)
                    
                    # Draw with gradient coloring
                    if is_closed and vertices_coords_np.shape[0] > 1:
                        # For closed loops, ensure last point connects back to first
                        x_coords = np.append(vertices_coords_np[:,0], vertices_coords_np[0,0])
                        y_coords = np.append(vertices_coords_np[:,1], vertices_coords_np[0,1])
                        z_coords = np.append(vertices_coords_np[:,2], vertices_coords_np[0,2])
                        color_vals = color_values + [color_values[0]]
                        # Create hover data for few-points closed loop
                        hover_texts = create_character_hover_texts(loop_name, color_vals, x_coords, y_coords, z_coords)
                        
                        fig.add_trace(go.Scatter3d(
                            x=x_coords, y=y_coords, z=z_coords,
                            mode='lines',
                            line=dict(
                                color=color_vals,
                                colorscale=character_colorscale,
                                cmin=0.2,  # Fix minimum to 0.2 (pure edge)
                                cmax=0.8,  # Fix maximum to 0.8 (pure screw)
                                width=8,
                                colorbar=dict(
                                    title="Character",
                                    tickvals=[0.2, 0.5, 0.8],
                                    ticktext=["Edge", "Mixed", "Screw"],
                                    x=1.1
                                )
                            ),
                            name=loop_name,
                            opacity=loop_opacity,
                            hovertemplate='%{hovertext}<extra></extra>',
                            hovertext=hover_texts
                        ))
                    else:
                        # For open paths with few points
                        hover_texts = create_character_hover_texts(loop_name, color_values, vertices_coords_np[:,0], vertices_coords_np[:,1], vertices_coords_np[:,2])
                        fig.add_trace(go.Scatter3d(
                            x=vertices_coords_np[:,0], y=vertices_coords_np[:,1], z=vertices_coords_np[:,2],
                            mode='lines',
                            line=dict(
                                color=color_values,
                                colorscale=character_colorscale,
                                cmin=0.2,  # Fix minimum to 0.2 (pure edge)
                                cmax=0.8,  # Fix maximum to 0.8 (pure screw)
                                width=8,
                                colorbar=dict(
                                    title="Character",
                                    tickvals=[0.2, 0.5, 0.8],
                                    ticktext=["Edge", "Mixed", "Screw"],
                                    x=1.1
                                )
                            ),
                            name=loop_name,
                            opacity=loop_opacity,
                            hovertemplate='%{hovertext}<extra></extra>',
                            hovertext=hover_texts
                        ))
                else:
                    # Standard fallback with single color
                    if is_closed and vertices_coords_np.shape[0] > 1:
                        # For closed loops, ensure last point connects back to first
                        fig.add_trace(go.Scatter3d(
                            x=np.append(vertices_coords_np[:,0], vertices_coords_np[0,0]),
                            y=np.append(vertices_coords_np[:,1], vertices_coords_np[0,1]),
                            z=np.append(vertices_coords_np[:,2], vertices_coords_np[0,2]),
                            mode='lines',
                            line=dict(color=current_loop_color, width=8),
                            name=loop_name,
                            opacity=loop_opacity
                        ))
                    else:
                        # For open paths with few points
                        fig.add_trace(go.Scatter3d(
                            x=vertices_coords_np[:,0], y=vertices_coords_np[:,1], z=vertices_coords_np[:,2],
                            mode='lines',
                            line=dict(color=current_loop_color, width=8),
                            name=loop_name,
                            opacity=loop_opacity
                        ))
                
                # Always show vertices when using line fallback
                if show_vertices:
                    fig.add_trace(go.Scatter3d(
                        x=vertices_coords_np[:,0], y=vertices_coords_np[:,1], z=vertices_coords_np[:,2],
                        mode='markers',
                        marker=dict(size=4, color=current_loop_color, opacity=0.8 * loop_opacity),
                        name=f'Loop {loop_idx+1} Vertices',
                        showlegend=False
                    ))

    # --- Plot Border Points (Prominent Magenta) ---
    if borderPoints:  # Assuming borderPoints are indices
        try:
            # Ensure borderPoints is a flat list or 1D array of indices
            if isinstance(borderPoints, list) and borderPoints and isinstance(borderPoints[0], (list, np.ndarray)):
                 # Flatten if it's a list of lists (e.g., from multiple components)
                borderPoints_flat = [item for sublist in borderPoints for item in sublist]
            else:
                borderPoints_flat = borderPoints

            if borderPoints_flat:  # Check if not empty
                pointsB_coords = coords[np.array(borderPoints_flat, dtype=int)]
                # No need to unwrap for individual points
                fig.add_trace(go.Scatter3d(
                    x=pointsB_coords[:, 0], y=pointsB_coords[:, 1], z=pointsB_coords[:, 2],
                    mode='markers',
                    marker=dict(size=4.0, color=border_point_color, opacity=0.85),
                    name='Surface/Border Points'
                ))
        except (IndexError, TypeError) as e:
            pass

    # --- Plot Bulk Points ---
    if bulkPoints is not None:  # Assuming bulkPoints are indices
        try:
            if isinstance(bulkPoints, (list, np.ndarray)) and len(bulkPoints) > 0:
                # Handle if bulkPoints is a list of lists (groups) or a flat list
                if all(isinstance(item, (int, np.integer)) for item in bulkPoints) or \
                   (isinstance(bulkPoints, np.ndarray) and bulkPoints.ndim == 1):  # Flat list
                    if np.array(bulkPoints, dtype=int).size > 0:
                        points_bulk_coords = coords[np.array(bulkPoints, dtype=int)]
                        # No need to unwrap for individual points
                        fig.add_trace(go.Scatter3d(
                            x=points_bulk_coords[:, 0], y=points_bulk_coords[:, 1], z=points_bulk_coords[:, 2],
                            mode='markers', marker=dict(size=1.5, color=bulk_point_color, opacity=0.45), name='Bulk Points'
                        ))
                elif all(isinstance(sublist, (list, np.ndarray)) for sublist in bulkPoints):  # List of groups
                    for i, pts_indices in enumerate(bulkPoints):
                        if np.array(pts_indices, dtype=int).size > 0:
                            points_bulk_coords = coords[np.array(pts_indices, dtype=int)]
                            # No need to unwrap for individual points
                            fig.add_trace(go.Scatter3d(
                                x=points_bulk_coords[:, 0], y=points_bulk_coords[:, 1], z=points_bulk_coords[:, 2],
                                mode='markers', marker=dict(size=1.5, color=bulk_point_color, opacity=0.45), name=f'Bulk Points Group {i+1}'
                            ))
        except (IndexError, TypeError) as e:
            pass

    # --- Plot Vacancy Points ---
    if 'pointsV' in data and data['pointsV'] is not None:
        try:
            pointsV_indices = np.array(data['pointsV'], dtype=int)
            if pointsV_indices.size > 0:
                pointsV_coords = coords[pointsV_indices]
                # No need to unwrap for individual points
                fig.add_trace(go.Scatter3d(
                    x=pointsV_coords[:, 0], y=pointsV_coords[:, 1], z=pointsV_coords[:, 2],
                    mode='markers', marker=dict(size=3.5, color=vacancy_point_color, opacity=0.7), name='Vacancy Points'
                ))
        except (IndexError, TypeError, ValueError) as e:
            pass

    # --- Plot Free Interstitial Points ---
    if 'pointsI' in data and data['pointsI'] is not None:
        try:
            pointsI_indices = np.array(data['pointsI'], dtype=int)
            if pointsI_indices.size > 0:
                pointsI_coords = coords[pointsI_indices]
                # No need to unwrap for individual points
                fig.add_trace(go.Scatter3d(
                    x=pointsI_coords[:, 0], y=pointsI_coords[:, 1], z=pointsI_coords[:, 2],
                    mode='markers', marker=dict(size=4, color=freeI_point_color, opacity=0.8), name='Interstitial Points'
                ))
        except (IndexError, TypeError, ValueError) as e:
            pass

    # --- Plot Non-Surviving Vacancy Points (Translucent) ---
    if 'pointsV_ns' in data and data['pointsV_ns'] is not None:
        try:
            pointsV_ns_indices = np.array(data['pointsV_ns'], dtype=int)
            if pointsV_ns_indices.size > 0:
                pointsV_ns_coords = coords[pointsV_ns_indices]
                fig.add_trace(go.Scatter3d(
                    x=pointsV_ns_coords[:, 0], y=pointsV_ns_coords[:, 1], z=pointsV_ns_coords[:, 2],
                    mode='markers', 
                    marker=dict(size=2.5, color=vacancy_point_color, opacity=0.15), 
                    name='Non-Surv. Vacancies'
                ))
        except (IndexError, TypeError, ValueError) as e:
            pass

    # --- Plot Non-Surviving Interstitial Points (Translucent) ---
    if 'pointsI_ns' in data and data['pointsI_ns'] is not None:
        try:
            pointsI_ns_indices = np.array(data['pointsI_ns'], dtype=int)
            if pointsI_ns_indices.size > 0:
                pointsI_ns_coords = coords[pointsI_ns_indices]
                fig.add_trace(go.Scatter3d(
                    x=pointsI_ns_coords[:, 0], y=pointsI_ns_coords[:, 1], z=pointsI_ns_coords[:, 2],
                    mode='markers', 
                    marker=dict(size=3, color=freeI_point_color, opacity=0.2), 
                    name='Non-Surv. Interstitials'
                ))
        except (IndexError, TypeError, ValueError) as e:
            pass

    # --- Plot Translucent Lines (linesT) ---
    if 'linesT' in data and isinstance(data['linesT'], list):
        for i, line_info in enumerate(data['linesT']):
            if not (isinstance(line_info, dict) and 'main' in line_info and 'orient' in line_info): 
                continue
                
            main_indices = np.array(line_info.get('main'), dtype=int)
            if main_indices.size == 0: 
                continue
                
            try:
                main_coords = coords[main_indices]
                # Apply PBC unwrapping if enabled
                if use_pbc and len(main_coords) > 1:
                    main_coords = unwrap_coordinates(main_coords, box_size)
            except (IndexError, TypeError): 
                continue
            
            color_val = orient_to_color(line_info['orient']) if isinstance(line_info.get('orient'), (list,tuple)) and len(line_info.get('orient'))==2 else 'grey'
            fig.add_trace(go.Scatter3d(
                x=main_coords[:, 0], y=main_coords[:, 1], z=main_coords[:, 2],
                mode='lines+markers',
                line=dict(color=color_val, dash='dash', width=2.5),
                marker=dict(size=2.0, color=color_val),
                opacity=0.6, name=f"Oriented Line {i+1}"
            ))

    # --- Layout Configuration ---
    fig.update_layout(
        width=1100, height=850,
        title_text='SaVi Dislocation Analysis', title_x=0.5,
        scene=dict(
            xaxis_title='X Coordinate (Å)',
            yaxis_title='Y Coordinate (Å)',
            zaxis_title='Z Coordinate (Å)',
            aspectmode='data',
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.3), up=dict(x=0, y=0, z=1), center=dict(x=0, y=0, z=0)),
            bgcolor='rgba(248, 249, 250, 0.95)',
            xaxis=dict(gridcolor='rgb(220, 220, 225)', zerolinecolor='rgb(200,200,205)', backgroundcolor="rgba(0,0,0,0)", showspikes=False),
            yaxis=dict(gridcolor='rgb(220, 220, 225)', zerolinecolor='rgb(200,200,205)', backgroundcolor="rgba(0,0,0,0)", showspikes=False),
            zaxis=dict(gridcolor='rgb(220, 220, 225)', zerolinecolor='rgb(200,200,205)', backgroundcolor="rgba(0,0,0,0)", showspikes=False),
        ),
        showlegend=True,
        legend=dict(
            x=0.02,  # Position legend more towards left (2% from left edge)
            y=0.98,  # Position legend near top
            bgcolor='rgba(255, 255, 255, 0.8)',  # Semi-transparent white background
            bordercolor='rgba(0, 0, 0, 0.2)',  # Light border
            borderwidth=1
        ),
        hovermode='closest',
        margin=dict(l=10, r=10, b=10, t=50)
    )

    return fig

def plotDefectLoopLines(data, coords, compLines, bulkPoints, borderPoints, loops, box_size=None):
    """
    Plot defect loop with simple line segments (no spline interpolation).
    
    Args:
        data: Dictionary containing defect data
        coords: Array of coordinates
        compLines: Component lines to plot
        bulkPoints: Points in the bulk
        borderPoints: Points on the border
        loops: Loops to plot
        box_size: Size of simulation box for PBC handling (default: None = no PBC)
    """
    # Check if box_size is provided for PBC handling
    use_pbc = box_size is not None and (isinstance(box_size, (int, float)) or np.any(np.array(box_size) > 0))
    
    # --- Modern Color Palette based on original families for Loops ---
    loopColor = [
        '#343a40',  # Modern Black/Dark Grey
        '#007bff',  # Modern Blue
        '#c94c4c',  # Modern Red/Crimson
        '#28a745',  # Modern Green
        '#6f42c1',  # Modern Purple (example for a 5th type)
        '#fd7e14',  # Modern Orange (example for a 6th type)
    ]

    # --- Color for Border Points: Very Prominent Magenta Family ---
    border_point_color = '#e8e38c' # Vibrant, modern pink/magenta

    # Other modern colors
    comp_line_color = 'slategray'
    bulk_point_color = 'lightsteelblue'
    vacancy_point_color = '#7f7f7f' # Grey
    freeI_point_color = '#e76f51'   # Modern coral/orange for interstitials

    def orient_to_color(orient):
        r_factor = orient[0]
        g_factor = orient[1]
        r_val = int(r_factor * 200 + 20)
        g_val = int(g_factor * 200 + 20)
        b_val = int((1 - (r_factor + g_factor) / 2) * 200 + 55)
        r_val = max(0, min(255, r_val))
        g_val = max(0, min(255, g_val))
        b_val = max(0, min(255, b_val))
        return f'rgb({r_val}, {g_val}, {b_val})'

    fig = go.Figure()

    # --- Plot compLines ---
    if compLines:
        for compLine_idx, compLine_data in enumerate(compLines):
            if not (isinstance(compLine_data, tuple) and len(compLine_data) == 2): continue
            paths_indices_list, path_ids = compLine_data
            if not (isinstance(paths_indices_list, list) and isinstance(path_ids, list) and len(paths_indices_list) == len(path_ids)): continue
            for i, ln_indices in enumerate(paths_indices_list):
                if not hasattr(ln_indices, '__iter__') or len(ln_indices) == 0: continue
                try:
                    points_coords = coords[np.array(ln_indices, dtype=int)]
                    # Apply PBC unwrapping if enabled
                    if use_pbc and len(points_coords) > 1:
                        points_coords = unwrap_coordinates(points_coords, box_size)
                except (IndexError, TypeError): continue
                fig.add_trace(go.Scatter3d(
                    x=points_coords[:, 0], y=points_coords[:, 1], z=points_coords[:, 2],
                    mode='lines+markers',
                    marker=dict(size=2.5, color=comp_line_color, opacity=0.7),
                    line=dict(color=comp_line_color, width=2.5),
                    name=f'Line-{path_ids[i]}',
                    showlegend=False
                ))

    # --- Plot Loops ---
    if loops:
        for loop_idx, loop_data in enumerate(loops):
            # Handle both old and new format
            vertices_indices_or_coords = loop_data['points']
            orient_val = loop_data['orient']
            loop_length = loop_data.get('length', 0)
            loop_name = f'Loop {loop_idx+1} (Length: {loop_length:.2f}Å)'
            if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] == 0: 
                continue

            current_loop_color = loopColor[0] # Default
            if isinstance(orient_val, (int, np.integer)):
                current_loop_color = loopColor[orient_val % len(loopColor)]
            elif isinstance(orient_val, (list, tuple)) and len(orient_val) == 2:
                current_loop_color = orient_to_color(orient_val)

            fig.add_trace(go.Scatter3d(
                x=np.append(vertices[:,0], vertices[0,0]),
                y=np.append(vertices[:,1], vertices[0,1]),
                z=np.append(vertices[:,2], vertices[0,2]),
                mode='lines',
                line=dict(color=current_loop_color, width=8),
                name=loop_name
            ))
            fig.add_trace(go.Scatter3d(
                x=vertices[:,0], y=vertices[:,1], z=vertices[:,2],
                mode='markers',
                marker=dict(size=4, color=current_loop_color, opacity=0.8),
                name=f'Loop {loop_idx+1} Vertices',
                showlegend=False
            ))

    # --- Plot Border Points (Prominent Magenta) ---
    if borderPoints:
        try:
            pointsB_coords = coords[borderPoints]
            # No need to unwrap for individual points
            fig.add_trace(go.Scatter3d(
                x=pointsB_coords[:, 0], y=pointsB_coords[:, 1], z=pointsB_coords[:, 2],
                mode='markers',
                marker=dict(size=2.5, color=border_point_color, opacity=0.3),
                name='Surface/Border Points'
            ))
        except (IndexError, TypeError): pass

    # --- Plot Bulk Points ---
    if bulkPoints is not None:
        try:
            if isinstance(bulkPoints, (list, np.ndarray)) and len(bulkPoints) > 0:
                if all(isinstance(item, (int, np.integer)) for item in bulkPoints) or \
                   (isinstance(bulkPoints, np.ndarray) and bulkPoints.ndim == 1):
                    points_bulk_coords = coords[np.array(bulkPoints, dtype=int)]
                    # No need to unwrap for individual points
                    fig.add_trace(go.Scatter3d(
                        x=points_bulk_coords[:, 0], y=points_bulk_coords[:, 1], z=points_bulk_coords[:, 2],
                        mode='markers', marker=dict(size=1.5, color=bulk_point_color, opacity=0.45), name='Bulk Points'
                    ))
                elif all(isinstance(sublist, (list, np.ndarray)) for sublist in bulkPoints):
                    for i, pts_indices in enumerate(bulkPoints):
                        if len(pts_indices) > 0:
                            points_bulk_coords = coords[np.array(pts_indices, dtype=int)]
                            # No need to unwrap for individual points
                            fig.add_trace(go.Scatter3d(
                                x=points_bulk_coords[:, 0], y=points_bulk_coords[:, 1], z=points_bulk_coords[:, 2],
                                mode='markers', marker=dict(size=1.5, color=bulk_point_color, opacity=0.45), name=f'Bulk Points Group {i+1}'
                            ))
        except (IndexError, TypeError): pass

    # --- Plot Vacancy Points ---
    if 'pointsV' in data and hasattr(data['pointsV'], 'size') and data['pointsV'].size > 0:
        try:
            pointsV_coords = coords[data['pointsV']]
            # No need to unwrap for individual points
            fig.add_trace(go.Scatter3d(
                x=pointsV_coords[:, 0], y=pointsV_coords[:, 1], z=pointsV_coords[:, 2],
                mode='markers', marker=dict(size=3.5, color=vacancy_point_color, opacity=0.7), name='Vacancy Points'
            ))
        except (IndexError, TypeError): pass

    # --- Plot Free Interstitial Points ---
    if 'pointsI' in data and hasattr(data['pointsI'], 'size') and data['pointsI'].size > 0:
        try:
            pointsI_coords = coords[data['pointsI']]
            # No need to unwrap for individual points
            fig.add_trace(go.Scatter3d(
                x=pointsI_coords[:, 0], y=pointsI_coords[:, 1], z=pointsI_coords[:, 2],
                mode='markers', marker=dict(size=4, color=freeI_point_color, opacity=0.8), name='Interstitial Points'
            ))
        except (IndexError, TypeError): pass

    # --- Plot Translucent Lines (linesT) ---
    if 'linesT' in data and isinstance(data['linesT'], list):
        for i, line_info in enumerate(data['linesT']):
            if not (isinstance(line_info, dict) and 'main' in line_info and 'orient' in line_info): continue
            if not hasattr(line_info['main'], '__iter__') or len(line_info['main']) == 0: continue
            try:
                main_coords = coords[np.array(line_info['main'], dtype=int)]
                # Apply PBC unwrapping if enabled
                if use_pbc and len(main_coords) > 1:
                    main_coords = unwrap_coordinates(main_coords, box_size)
            except (IndexError, TypeError): continue
            color_val = orient_to_color(line_info['orient']) if isinstance(line_info.get('orient'), (list,tuple)) and len(line_info.get('orient'))==2 else 'grey'
            fig.add_trace(go.Scatter3d(
                x=main_coords[:, 0], y=main_coords[:, 1], z=main_coords[:, 2],
                mode='lines+markers',
                line=dict(color=color_val, dash='dash', width=2.5),
                marker=dict(size=2.0, color=color_val),
                opacity=0.6, name=f"Oriented Line {i+1}"
            ))

    # --- Layout Configuration (No Controls) ---
    fig.update_layout(
        width=1100, height=850,
        title_text='SaVi Dislocation Analysis', title_x=0.5,
        scene=dict(
            xaxis_title='X Coordinate (Å)',
            yaxis_title='Y Coordinate (Å)',
            zaxis_title='Z Coordinate (Å)',
            aspectmode='data',
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.3), up=dict(x=0, y=0, z=1), center=dict(x=0, y=0, z=0)),
            bgcolor='rgba(248, 249, 250, 0.95)',
            xaxis=dict(gridcolor='rgb(220, 220, 225)', zerolinecolor='rgb(200,200,205)', backgroundcolor="rgba(0,0,0,0)", showspikes=False),
            yaxis=dict(gridcolor='rgb(220, 220, 225)', zerolinecolor='rgb(200,200,205)', backgroundcolor="rgba(0,0,0,0)", showspikes=False),
            zaxis=dict(gridcolor='rgb(220, 220, 225)', zerolinecolor='rgb(200,200,205)', backgroundcolor="rgba(0,0,0,0)", showspikes=False),
        ),
        showlegend=False,
        hovermode='closest',
        margin=dict(l=10, r=10, b=10, t=50)
    )

    # fig.show()
    return fig

def plot_segment_character_analysis(loop_segment_analysis, cid, comp_obj, orient, orient_full, habit_plane_data, loop_points_3d_coplanar, debug=False):
    """
    Create a 3D visualization of loop segments colored by character with Burgers vector.
    
    Args:
        loop_segment_analysis: Result from analyze_loop_segment_character
        cid: Cluster ID for plot title
        comp_obj: Component object containing detailed orientation information
        orient: Orientation (1=<100>, 2=<110>, 3=<111>) - fallback
        orient_full: Loop orientation full such as (0, 1, 0) or (0, 0, 1) etc.
        habit_plane_data: Habit plane data with normal and center
        loop_points_3d_coplanar: Original 3D loop points used for character analysis
        debug: Enable debug output
    """
    if not loop_segment_analysis or not loop_segment_analysis["segments"]:
        if debug:
            logger.info(f"No segment data to plot for cluster {cid}")
        return
    
    # Configure matplotlib display mode without forcing Tk in headless sessions.
    try:
        plt.ioff()
        if os.environ.get("DISPLAY"):
            plt.ion()
    except Exception as e:
        if debug:
            logger.warning(f"Could not configure interactive backend: {e}")
    
    segments = loop_segment_analysis["segments"]
    
    # Extract detailed Burgers vector from component data (same logic as analyze_loop_segment_character)
    burgers_vector = None
    burgers_description = "unknown"
    # Try to get detailed orientation from comp_obj (result of findDislocationDirection)
    if orient_full is None:
        burgers_vectors = {
            3: np.array([1, 1, 1]),     # <111> direction  
            1: np.array([1, 0, 0]),     # <100> direction
            2: np.array([1, 1, 0]),     # <110> direction
        }
        burgers_vector = burgers_vectors.get(orient, np.array([1, 1, 1]))
        orient_name = {3: "<111>", 1: "<100>", 2: "<110>"}.get(orient, "<111>")
        burgers_description = orient_name
        if debug:
            logger.debug(f"    [DEBUG] Using fallback family-based orientation: {orient_name}")
    else:
        burgers_vector = np.array(orient_full, dtype=float)
        orient_name = {3: "<111>", 1: "<100>", 2: "<110>"}.get(orient, "<111>")
        burgers_description = orient_name
        if debug:
            logger.debug(f"    [DEBUG] Burgers orientation : {orient_name} {burgers_vector}")
    # Normalize Burgers vector
    burgers_vector = burgers_vector / np.linalg.norm(burgers_vector)
    
    # Create 3D plot
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")
    
    # Character colors
    color_map = {
        "edge": "blue",
        "screw": "red", 
        "mixed": "green"
    }
    
    # Convert loop points to numpy array for easier processing
    points = np.array(loop_points_3d_coplanar)
    n_points = len(points)
    
    # Plot each segment with color based on character
    all_x, all_y, all_z = [], [], []
    
    if debug:
        logger.debug(f"\n[DEBUG] Plotting {len(segments)} segments for cluster {cid}")
        logger.debug(f"[DEBUG] Loop has {n_points} points")
    
    plotted_characters = set()  # Track which characters we have already labeled
    
    for i, seg in enumerate(segments):
        seg_idx = seg["segment_index"]
        character = seg["character"]
        length = seg["length"]
        color = color_map.get(character, "gray")
        
        # Get actual segment endpoints from the loop points
        start_point = points[seg_idx]
        # Next point (wrapping around to close the loop)
        end_point = points[(seg_idx + 1) % n_points]
        
        # Only add label for first occurrence of each character type
        label = character if character not in plotted_characters else ""
        if label:
            plotted_characters.add(character)
        
        # Plot segment line
        ax.plot([start_point[0], end_point[0]], 
                [start_point[1], end_point[1]], 
                [start_point[2], end_point[2]], 
                color=color, linewidth=3, alpha=0.8, label=label)
        
        all_x.extend([start_point[0], end_point[0]])
        all_y.extend([start_point[1], end_point[1]])
        all_z.extend([start_point[2], end_point[2]])
        
        if debug:
            logger.info(f"  Segment {seg_idx}: {character} ({length:.3f}Å) - {color}")
            logger.info(f"    Start: ({start_point[0]:.3f}, {start_point[1]:.3f}, {start_point[2]:.3f})")
            logger.info(f"    End:   ({end_point[0]:.3f}, {end_point[1]:.3f}, {end_point[2]:.3f})")
    
    # Plot points
    ax.scatter(all_x, all_y, all_z, c="black", s=30, alpha=0.6, label="Points")
    
    # Calculate plot center and scale for Burgers vector
    if all_x and all_y and all_z:
        center_x = np.mean(all_x)
        center_y = np.mean(all_y) 
        center_z = np.mean(all_z)
        
        # Scale Burgers vector for visibility
        scale = max(max(all_x) - min(all_x), max(all_y) - min(all_y), max(all_z) - min(all_z)) * 0.3
        if scale == 0:
            scale = 1.0
        
        # Plot Burgers vector as arrow
        ax.quiver(center_x, center_y, center_z,
                  burgers_vector[0] * scale, burgers_vector[1] * scale, burgers_vector[2] * scale,
                  color="orange", arrow_length_ratio=0.1, linewidth=4, alpha=0.9,
                  label=f"Burgers {burgers_description}")
        
        if debug:
            logger.info(f"  Burgers vector: {burgers_vector} scaled by {scale:.3f}")
    
    # Formatting
    ax.set_xlabel("X (Å)")
    ax.set_ylabel("Y (Å)")
    ax.set_zlabel("Z (Å)")
    
    # Title with character analysis summary
    overall_char = loop_segment_analysis["overall_character"]
    edge_frac = loop_segment_analysis["overall_edge_fraction"]
    screw_frac = loop_segment_analysis["overall_screw_fraction"]
    
    ax.set_title(f"Cluster {cid} - Segment Character Analysis\n"
                f"Overall: {overall_char} (Edge: {edge_frac:.1%}, Screw: {screw_frac:.1%})\n"
                f"Burgers Vector: {burgers_description}", fontsize=12)
    
    # Legend
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    
    # Make axes equal if possible
    if all_x and all_y and all_z:
        max_range = np.array([max(all_x) - min(all_x), max(all_y) - min(all_y), max(all_z) - min(all_z)]).max() / 2.0
        mid_x = (max(all_x) + min(all_x)) * 0.5
        mid_y = (max(all_y) + min(all_y)) * 0.5
        mid_z = (max(all_z) + min(all_z)) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.tight_layout()
    plt.show()
