import logging
import plotly.graph_objects as go
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.spatial import ConvexHull
from collections import defaultdict
import alphashape
from .utils import format_miller_indices, get_direction_family_description

logger = logging.getLogger(__name__)

# Character colorscale for gradient coloring (same as in visualization.py)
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

def plot_cascade(cascade, show_vertices=False, show_bulk=True, show_borders=True,
                         show_lines=True, show_loops=True, cluster_ids=None, max_clusters=None,
                         show_ring_hulls=True, hull_alpha=0.1, hide_loop_core=False, hide_loop_all=False,
                         loops_only_for_loop_clusters=False, color_segments_by_character=False):
    """
    Enhanced visualization of cascade with plotDefectLoop-inspired styling.
    
    Parameters:
        cascade: Labeled cascade dictionary 
        show_vertices: Whether to show loop vertices as markers
        show_bulk: Whether to show bulk points (dimmed)
        show_borders: Whether to show border points (normal visibility)
        show_lines: Whether to show component lines
        show_loops: Whether to show dislocation loops
        cluster_ids: Optional list of specific cluster IDs to plot
        max_clusters: Maximum number of clusters to plot
        show_ring_hulls: Whether to show semi-transparent hulls for ring morphologies
        hull_alpha: Alpha value for ring morphology hulls
        hide_loop_core: Hide defects that are part of loop cores (bulk points in loops)
        hide_loop_all: Hide all defects that are part of loops
        loops_only_for_loop_clusters: For clusters with loops, show only loops (hide defects/lines)
        color_segments_by_character: Enable character-based gradient coloring for loops (requires character analysis data)
        
    Note: Loop defect hiding options must be specified when creating the plot. 
    The dropdown menu provides additional visibility controls.
    """
    
    branches = (cascade.get('hcp_partial_analysis') or {}).get('branches', [])
    # A field-only span can exist even when no point defects survive.
    field_only_view = bool(branches) and cluster_ids is None and max_clusters is None
    if not field_only_view and not any(len(coord) >= 13 for coord in cascade['coords']):
        logger.info("Cascade coordinates not labeled. Run label_cascade_coordinates first.")
        return None
        
    # Get all cluster IDs
    all_cluster_ids = list(cascade['clusters'].keys())
    
    # Filter cluster IDs if specified
    if cluster_ids is not None:
        all_cluster_ids = [cid for cid in cluster_ids if cid in all_cluster_ids]
    
    # Apply maximum limit if specified
    if max_clusters is not None and len(all_cluster_ids) > max_clusters:
        all_cluster_ids = all_cluster_ids[:max_clusters]
    
    if not all_cluster_ids and not field_only_view:
        logger.info("No clusters to plot.")
        return None
    
    # Get box size for coordinate limits
    box_size = cascade.get('box', [100, 100, 100])
    
    # Helper function for PBC splitting
    def split_line_at_pbc(coords_list, box_size):
        """Split line coordinates where PBC boundary is crossed."""
        if len(coords_list) < 2:
            return [coords_list]
        
        half_box = [b/2.0 for b in box_size]
        segments = []
        current_segment = [coords_list[0]]
        
        for i in range(1, len(coords_list)):
            prev_coord = coords_list[i-1]
            curr_coord = coords_list[i]
            
            # Check if any dimension crosses PBC boundary
            crosses_boundary = False
            for dim in range(3):
                if abs(curr_coord[dim] - prev_coord[dim]) > half_box[dim]:
                    crosses_boundary = True
                    break
            
            if crosses_boundary:
                if len(current_segment) >= 2:
                    segments.append(np.array(current_segment))
                current_segment = [curr_coord]
            else:
                current_segment.append(curr_coord)
        
        if len(current_segment) >= 2:
            segments.append(np.array(current_segment))
        
        return segments
    
    # Helper function to calculate line length
    def calculate_line_length(coords):
        """Calculate total length of a line from coordinates."""
        if len(coords) < 2:
            return 0
        length = 0
        for i in range(1, len(coords)):
            length += np.linalg.norm(coords[i] - coords[i-1])
        return length
    
    # Primary color scheme from plotDefectLoop
    primary_colors = [
        '#343a40',  # Modern Black/Dark Grey (orientation 0 or unknown)
        '#007bff',  # Modern Blue <100>
        '#c94c4c',  # Modern Red/Crimson <110>
        '#28a745',  # Modern Green <111>
        '#6f42c1',  # Modern Purple (for mixed/other)
        '#fd7e14',  # Modern Orange (for special cases)
    ]
    
    # Special colors for vacancies
    vacancy_colors = {
        'clustered': '#8e7aa3',    # Purple for clustered vacancies
        'isolated': '#9b59b6',     # for isolated vacancies
        'clustered_muted': '#8e7aa3',  # Muted purple for clustered bulk
        'isolated_muted': '#9b59b6'    # Muted pink for isolated bulk
    }
    
    # Map orientations to colors
    orientation_color_map = {
        '100': primary_colors[1],  # Blue
        '110': primary_colors[2],  # Red/Crimson
        '111': primary_colors[3],  # Green
        None: primary_colors[0],    # Dark Grey
        'mixed': primary_colors[4], # Purple
        # HCP families
        # HCP families
        '<a>': '#6f42c1',     # Violet (was Teal)
        '<c>': '#6610f2',     # Indigo (was Cyan)
        '<c+a>': '#28a745',   # Green (was Violet)
    }
    
    # Muted versions for bulk points
    def mute_color(color, factor=0.6):
        """Create a muted version of a color."""
        # Convert hex to RGB, apply factor, convert back
        if color.startswith('#'):
            r = int(color[1:3], 16)
            g = int(color[3:5], 16)
            b = int(color[5:7], 16)
            # Blend with grey
            grey = 180
            r = int(r * factor + grey * (1 - factor))
            g = int(g * factor + grey * (1 - factor))
            b = int(b * factor + grey * (1 - factor))
            return f'#{r:02x}{g:02x}{b:02x}'
        return color

    def get_variant_color(type4_str, family):
        """Generate a consistent distinct color for a variant within a family."""
        base_color = orientation_color_map.get(family, primary_colors[0])
        if not type4_str:
            return base_color
            
        # Deterministic hashing to pick a predefined variation
        # We manually define a palette of distinguishable variations for each family
        
        # Variations for <c+a> (Base: Green #28a745 -> now mixing Greens and Blues as requested)
        ca_variations = [
            '#28a745', # Green
            '#007bff', # Blue
            '#20c997', # Teal
            '#0056b3', # DarkBlue
            '#218838', # DarkGreen
            '#17a2b8', # Cyan
        ]
        
        # Variations for <a> (Base: Violet #6f42c1)
        a_variations = [
            '#6f42c1', # Violet
            '#8A2BE2', # BlueViolet
            '#9932CC', # DarkOrchid
            '#BA55D3', # MediumOrchid
            '#DDA0DD', # Plum
        ]
        
        # Variations for <c> (Base: Indigo #6610f2)
        c_variations = [
            '#6610f2', # Indigo
            '#520dc2', # Darker Indigo
            '#6f42c1', # Violet
        ]

        palette = []
        if family == '<c+a>': palette = ca_variations
        elif family == '<a>': palette = a_variations
        elif family == '<c>': palette = c_variations
        
        if not palette:
            return base_color
            
        # Simple hash of the string
        idx = sum(ord(c) for c in type4_str) % len(palette)
        return palette[idx]
    
    # Create figure
    fig = go.Figure()
    
    # Get structure from cascade
    structure = cascade.get('structure', 'bcc')
    
    # Helper function to get orientation string
    def get_orientation_string(orient_dict):
        if not orient_dict:
            return None
        
        # HCP: Check for type4/family data
        if structure == 'hcp':
            type4 = orient_dict.get('type4')
            if type4:
                return format_miller_indices(type4, 'hcp')
            family = orient_dict.get('burgers_family')
            if family:
                return family
        
        # BCC/FCC fallback
        orient_map = {1: '100', 2: '110', 3: '111'}
        orient_sum = orient_dict.get('sum', 0)
        return orient_map.get(orient_sum, None)
    
    # Track which defects are part of loops
    loop_defect_indices = set()
    loop_core_indices = set()
    clusters_with_loops = set()
    
    # Collect loop defect indices and clusters with loops
    if 'loops' in cascade:
        for cid, loops in cascade['loops'].items():
            if loops:  # If this cluster has loops
                clusters_with_loops.add(cid)

                if hide_loop_core or hide_loop_all:
                    # Get bulk points for this cluster (loop core)
                    if 'bulk_points' in cascade and cid in cascade['bulk_points']:
                        for comp_bulk in cascade['bulk_points'][cid]:
                            loop_core_indices.update(comp_bulk)

                    # Get all loop-related defects (border + bulk)
                    if hide_loop_all:
                        if 'border_points' in cascade and cid in cascade['border_points']:
                            loop_defect_indices.update(cascade['border_points'][cid])
                        loop_defect_indices.update(loop_core_indices)
    
    # Plot free defect lines (from free_sia)
    if show_lines and 'n_free_sia' in cascade:
        for line_idx, (indices, orient) in enumerate(cascade['n_free_sia']):
            if len(indices) >= 2:
                # Get coordinates for the line
                line_coords_list = [cascade['coords'][idx][:3] for idx in indices]
                
                # Split at PBC boundaries
                line_segments = split_line_at_pbc(line_coords_list, box_size)
                
                # Determine color based on orientation
                orient_str = 'unknown'
                
                # Check for dictionary (new format)
                if isinstance(orient, dict):
                    if structure == 'hcp':
                        hcp_family = orient.get('burgers_family')
                        hcp_type4 = orient.get('type4_str')
                        if hcp_family or hcp_type4:
                            orient_str = hcp_family if hcp_family else hcp_type4
                            color = orientation_color_map.get(orient_str, 'slategray')
                            if color == 'slategray' and hcp_family:
                                    color = orientation_color_map.get(hcp_family, 'slategray')
                        else:
                            color = 'slategray' # fallback
                        
                    else:
                        # Fallback for cubic/other using 'dir'
                        raw_orient = orient.get('dir')
                        if isinstance(raw_orient, tuple) and len(raw_orient) >= 2:
                            r_factor = np.rint(raw_orient[0])
                            g_factor = np.rint(raw_orient[1])
                            orient_sum = int(r_factor + g_factor) + 1
                            if 1 <= orient_sum <= 3:
                                color = primary_colors[orient_sum]
                                orient_str = {1: '100', 2: '110', 3: '111'}[orient_sum]
                            else:
                                color = 'slategray'
                                orient_str = 'mixed'
                        else:
                            color = 'slategray'

                # Legacy tuple check
                elif isinstance(orient, tuple) and len(orient) >= 2:
                    # Round orientation values
                    r_factor = np.rint(orient[0])
                    g_factor = np.rint(orient[1])
                    orient_sum = int(r_factor + g_factor) + 1
                    if 1 <= orient_sum <= 3:
                        color = primary_colors[orient_sum]
                        orient_str = {1: '100', 2: '110', 3: '111'}[orient_sum]
                    else:
                        color = 'slategray'
                        orient_str = 'mixed'
                else:
                    color = 'slategray'
                    orient_str = 'unknown'
                
                # Plot each segment
                for seg_idx, line_coords in enumerate(line_segments):
                    line_length = calculate_line_length(line_coords)
                    
                    hover_text = (f"Free Line {line_idx+1}<br>"
                                f"Type: Free defect line<br>"
                                f"Orientation: {orient_str}<br>"
                                f"Length: {line_length:.2f}Å<br>"
                                f"Points: {len(line_coords)}")
                    
                    fig.add_trace(go.Scatter3d(
                        x=line_coords[:, 0],
                        y=line_coords[:, 1],
                        z=line_coords[:, 2],
                        mode='lines+markers',
                        line=dict(color=color, width=2.5, dash='dash'),
                        marker=dict(size=2.0, color=color, opacity=0.6),
                        name=f'Free line {line_idx+1}',
                        hovertext=hover_text,
                        hoverinfo='text',
                        showlegend=False
                    ))
    
    # Track ring morphology clusters for hull visualization
    ring_clusters = {}
    vacancy_clusters = {}
    
    # Process each cluster
    for cluster_idx, cid in enumerate(all_cluster_ids):
        cluster_indices = cascade['clusters'][cid]
        
        # Check if we should skip defects/lines for this cluster
        skip_cluster_defects = loops_only_for_loop_clusters and cid in clusters_with_loops
        

        # Get cluster morphology
        cluster_morph = 'unknown'
        if 'cluster_classes' in cascade and 'savi' in cascade['cluster_classes']:
            if cid in cascade['cluster_classes']['savi']:
                cluster_morph = cascade['cluster_classes']['savi'][cid].get('morph', 'unknown')
        
        # Check if this cluster has ring morphology
        is_ring_cluster = '@' in cluster_morph and '||' not in cluster_morph  # Pure ring morphology
        
        # Check if this is a vacancy cluster
        cluster_size = cascade['cluster_sizes'].get(cid, 0)
        is_vacancy_cluster = cluster_size < 0 and abs(cluster_size) >= 4

        # Group defects by orientation and properties
        defect_groups = defaultdict(list)
        ring_points = []  # For hull calculation
        
        for local_idx, global_idx in enumerate(cluster_indices):
            coord = cascade['coords'][global_idx]
            if len(coord) < 13:  # Skip unlabeled
                continue
            
            # Skip if this defect should be hidden
            if hide_loop_all and global_idx in loop_defect_indices:
                continue
            if hide_loop_core and global_idx in loop_core_indices:
                continue
            
            # Extract properties
            is_surviving = coord[5] == 1 if len(coord) > 5 else True
            is_sia = coord[3] == 1
            is_boundary = coord[9]  # coord[9] is is_boundary flag (True = boundary, False = bulk)
            component_size = coord[12] if len(coord) > 12 else 0
            # If component_size is 0, use cluster_size (absolute value)
            if component_size == 0:
                component_size = abs(cluster_size)
            # Get orientation - for HCP, also extract type4 and family
            orient_dict = coord[6] if len(coord) > 6 else None
            orient_str = get_orientation_string(orient_dict)
            
            # Extract HCP-specific info if available
            type4_str = None
            burgers_family = None
            family_description = None
            if structure == 'hcp' and orient_dict:
                type4_str = orient_dict.get('type4_str')
                burgers_family = orient_dict.get('burgers_family')
                family_description = orient_dict.get('family_description')
            
            # Determine color
            # Determine color
            if is_sia:
                # SIAs use orientation-based colors
                color = orientation_color_map.get(orient_str, primary_colors[0])
                
                # HCP Special Handling
                if structure == 'hcp':
                    if burgers_family:
                         # Use variant color if type4_str is available
                         if type4_str:
                             color = get_variant_color(type4_str, burgers_family)
                         # Fallback to family color if specific lookup failed or no type4
                         elif color == primary_colors[0]:
                             color = orientation_color_map.get(burgers_family, primary_colors[0])
                
                if not is_boundary:
                    color = mute_color(color)
            else:
                # Vacancies use special colors
                is_clustered = component_size > 1
                if is_clustered:
                    color = vacancy_colors['clustered'] if is_boundary else vacancy_colors['clustered_muted']
                else:
                    color = vacancy_colors['isolated'] if is_boundary else vacancy_colors['isolated_muted']
            
            # Determine marker properties - NEW SCHEME
            # MARKER SIZES: Adjust these values to change scatter point sizes
            if is_sia:
                # SIAs use circles
                symbol = 'circle' if is_surviving else 'circle-open'
                size = 5 if is_boundary else 3  # Boundary: 6, Bulk: 3
            else:
                # Vacancies use diamonds
                symbol = 'diamond' if is_surviving else 'diamond-open'
                size = 5 if is_boundary else 4  # Boundary: 7, Bulk: 4
            
            # Set opacity
            opacity = 0.8 if is_boundary else 0.3
            if not is_surviving:
                opacity *= 0.7  # Make annihilated defects slightly more transparent
            
            # Group key
            defect_type = 'SIA' if is_sia else 'VAC'
            survival_status = 'surviving' if is_surviving else 'annihilated'
            boundary_status = 'boundary' if is_boundary else 'bulk'
            cluster_status = 'clustered' if component_size > 1 else 'isolated'
            
            # Include cluster status in group key for vacancies
            if is_sia:
                group_key = (orient_str, defect_type, survival_status, boundary_status, color, symbol, size, opacity)
            else:
                group_key = (orient_str, defect_type, survival_status, boundary_status, cluster_status, color, symbol, size, opacity)
            
            # Only add to groups if not skipping cluster defects
            if not skip_cluster_defects:
                defect_groups[group_key].append({
                    'pos': coord[:3],
                    'global_idx': global_idx,
                    'local_idx': local_idx,
                    'is_boundary': is_boundary,
                    'is_significant': coord[11],
                    'component_size': component_size,
                    'morphology': coord[7],
                    'orientation': orient_str,
                    'component_type': coord[8],
                    'is_surviving': is_surviving,
                    # HCP-specific
                    'type4_str': type4_str,
                    'burgers_family': burgers_family,
                    'family_description': family_description
                })
            
            # Always collect points for ring hull (even if skipping defects)
            if is_ring_cluster and is_surviving:
                ring_points.append(coord[:3])
            
            # Collect points for vacancy cluster mesh
            if is_vacancy_cluster and coord[3] == 0 and is_surviving:  # vacancy and surviving
                if cid not in vacancy_clusters:
                    vacancy_clusters[cid] = []
                vacancy_clusters[cid].append(coord[:3])
        
        # Store ring points for hull visualization
        if is_ring_cluster and len(ring_points) > 4:
            ring_clusters[cid] = np.array(ring_points)
        
        # Plot each group
        if not skip_cluster_defects:  # Only plot defects if not skipping
            for group_key, defects in defect_groups.items():
                # Unpack group key based on length
                if len(group_key) == 8:  # SIA
                    orient_str, defect_type, survival_status, boundary_status, color, symbol, size, opacity = group_key
                    cluster_status = ''
                else:  # Vacancy with cluster status
                    orient_str, defect_type, survival_status, boundary_status, cluster_status, color, symbol, size, opacity = group_key
                
                # Skip bulk points if not showing them
                if not show_bulk and boundary_status == 'bulk':
                    continue
            
                positions = np.array([d['pos'] for d in defects])
                
                # Create hover text
                hover_texts = []
                for d in defects:
                    # Base text
                    comp_size_disp = d['component_size']
                    
                    # Base text
                    text = (f"Index: {d['global_idx']}<br>"
                           f"Pos: ({d['pos'][0]:.2f}, {d['pos'][1]:.2f}, {d['pos'][2]:.2f})<br>"
                           f"Type: {defect_type}<br>")
                    
                    # HCP-specific info
                    if structure == 'hcp' and d.get('type4_str'):
                        text += f"Direction: {d['type4_str']}<br>"
                        if d.get('burgers_family'):
                            text += f"Burgers Family: {d['burgers_family']}<br>"
                        if d.get('family_description'):
                            text += f"Family: {d['family_description']}<br>"
                    else:
                        text += f"Orientation: {d['orientation']}<br>"
                    
                    text += (f"Boundary: {boundary_status}<br>"
                            f"Surviving: {d['is_surviving']}<br>"
                            f"Component size: {comp_size_disp}<br>"
                            f"Morphology: {d['morphology']}")
                    hover_texts.append(text)
                
                # Add trace
                if defect_type == 'VAC':
                    name = f'C{cid}: {defect_type}-{cluster_status} ({boundary_status})'
                else:
                    name = f'C{cid}: {defect_type}-{orient_str if orient_str else "?"} ({boundary_status})'
                
                fig.add_trace(go.Scatter3d(
                    x=positions[:, 0],
                    y=positions[:, 1],
                    z=positions[:, 2],
                    mode='markers',
                    marker=dict(
                        size=size,
                        color=color,
                        symbol=symbol,
                        opacity=opacity
                    ),
                    name=name,
                    hovertext=hover_texts,
                    hoverinfo='text',
                    showlegend=True
                ))
        
        # Plot venu lines for this cluster (for all cluster types)
        if show_lines and not skip_cluster_defects and 'savi' in cascade and cid in cascade['savi']:
            if 'venu' in cascade['savi'][cid]:
                venu = cascade['savi'][cid]['venu']
                
                # Plot main lines (dashdot style)
                if 'lines' in venu:
                    for line_idx, line in enumerate(venu['lines']):
                        if 'main' in line and isinstance(line['main'], list) and len(line['main']) >= 2:
                            # venu lines already contain global indices (not local)
                            main_indices = []
                            for idx in line['main']:
                                if isinstance(idx, (int, np.integer)):
                                    main_indices.append(int(idx))
                            
                            if len(main_indices) >= 2:
                                # Get coordinates
                                line_coords_list = [cascade['coords'][idx][:3] for idx in main_indices]
                                
                                # Determine color from orientation
                                orient = line.get('orient', None)
                                forceAlign = line.get('forceAlign', {})
                                
                                # Try to get HCP family or 4-index string first
                                hcp_family = forceAlign.get('burgers_family')
                                hcp_type4 = forceAlign.get('type4_str')
                                
                                orient_str = 'unknown' # Default
                                color = 'slategray'   # Default

                                if structure == 'hcp' and (hcp_family or hcp_type4):
                                    orient_str = hcp_family if hcp_family else hcp_type4
                                    color = orientation_color_map.get(orient_str, 'slategray')
                                    # Fallback for type4 string if not in map (e.g. unknown family)
                                    if color == 'slategray' and hcp_family:
                                         color = orientation_color_map.get(hcp_family, 'slategray')

                                elif isinstance(orient, tuple) and len(orient) >= 2:
                                    r_factor = np.rint(orient[0])
                                    g_factor = np.rint(orient[1])
                                    orient_sum = int(r_factor + g_factor) + 1
                                    if 1 <= orient_sum <= 3:
                                        color = primary_colors[orient_sum]
                                        orient_str = {1: '100', 2: '110', 3: '111'}[orient_sum]
                                    else:
                                        color = 'slategray'
                                        orient_str = 'mixed'
                                else:
                                    color = 'slategray'
                                    orient_str = 'unknown'
                                
                                # Split at PBC boundaries
                                line_segments = split_line_at_pbc(line_coords_list, box_size)
                                
                                for seg_idx, line_coords in enumerate(line_segments):
                                    line_length = calculate_line_length(line_coords)
                                    
                                    hover_text = (f"Main Line {line_idx+1}<br>"
                                                f"Type: Main venu line<br>"
                                                f"Orientation: {orient_str}<br>"
                                                f"Morphology: {cluster_morph}<br>"
                                                f"Length: {line_length:.2f}Å<br>"
                                                f"Points: {len(line_coords)}")
                                    
                                    fig.add_trace(go.Scatter3d(
                                        x=line_coords[:, 0],
                                        y=line_coords[:, 1],
                                        z=line_coords[:, 2],
                                        mode='lines+markers',
                                        line=dict(color=color, width=2.5, dash='dashdot'),
                                        marker=dict(size=2.0, color=color, opacity=0.7),
                                        name=f'C{cid} Main line {line_idx+1}',
                                        hovertext=hover_text,
                                        hoverinfo='text',
                                        showlegend=False
                                    ))
                                
                                # Also plot sub-lines if they exist
                                if 'sub' in line and isinstance(line['sub'], list) and len(line['sub']) >= 2:
                                    sub_indices = []
                                    for idx in line['sub']:
                                        if isinstance(idx, (int, np.integer)):
                                            sub_indices.append(int(idx))
                                    
                                    if len(sub_indices) >= 2:
                                        sub_coords_list = [cascade['coords'][idx][:3] for idx in sub_indices]
                                        sub_segments = split_line_at_pbc(sub_coords_list, box_size)
                                        
                                        for seg_idx, sub_coords in enumerate(sub_segments):
                                            sub_length = calculate_line_length(sub_coords)
                                            
                                            hover_text = (f"Sub Line {line_idx+1}<br>"
                                                        f"Type: Sub venu line<br>"
                                                        f"Orientation: {orient_str}<br>"
                                                        f"Morphology: {cluster_morph}<br>"
                                                        f"Length: {sub_length:.2f}Å<br>"
                                                        f"Points: {len(sub_coords)}")
                                            
                                            fig.add_trace(go.Scatter3d(
                                                x=sub_coords[:, 0],
                                                y=sub_coords[:, 1],
                                                z=sub_coords[:, 2],
                                                mode='lines+markers',
                                                line=dict(color=color, width=2.0, dash='dot'),
                                                marker=dict(size=1.5, color=color, opacity=0.5),
                                                name=f'C{cid} Sub line {line_idx+1}',
                                                hovertext=hover_text,
                                                hoverinfo='text',
                                                showlegend=False
                                            ))
                
                # Plot threshold lines (dashed)
                if 'linesT' in venu:
                    for line_idx, line in enumerate(venu['linesT']):
                        if 'main' in line and isinstance(line['main'], list) and len(line['main']) >= 2:
                            # venu lines already contain global indices (not local)
                            main_indices = []
                            for idx in line['main']:
                                if isinstance(idx, (int, np.integer)):
                                    main_indices.append(int(idx))
                            
                            if len(main_indices) >= 2:
                                line_coords_list = [cascade['coords'][idx][:3] for idx in main_indices]
                                
                                # Determine color from orientation
                                orient = line.get('orient', None)
                                forceAlign = line.get('forceAlign', {})
                                
                                # Try to get HCP family or 4-index string first
                                hcp_family = forceAlign.get('burgers_family')
                                hcp_type4 = forceAlign.get('type4_str')
                                
                                orient_str = 'unknown' # Default
                                color = 'slategray'   # Default

                                if structure == 'hcp' and (hcp_family or hcp_type4):
                                    orient_str = hcp_family if hcp_family else hcp_type4
                                    color = orientation_color_map.get(orient_str, 'slategray')
                                    # Fallback for type4 string if not in map (e.g. unknown family)
                                    if color == 'slategray' and hcp_family:
                                         color = orientation_color_map.get(hcp_family, 'slategray')

                                elif isinstance(orient, tuple) and len(orient) >= 2:
                                    r_factor = np.rint(orient[0])
                                    g_factor = np.rint(orient[1])
                                    orient_sum = int(r_factor + g_factor) + 1
                                    if 1 <= orient_sum <= 3:
                                        color = primary_colors[orient_sum]
                                        orient_str = {1: '100', 2: '110', 3: '111'}[orient_sum]
                                    else:
                                        color = 'slategray'
                                        orient_str = 'mixed'
                                else:
                                    color = 'slategray'
                                    orient_str = 'unknown'
                                
                                # Split at PBC boundaries
                                line_segments = split_line_at_pbc(line_coords_list, box_size)
                                
                                for seg_idx, line_coords in enumerate(line_segments):
                                    line_length = calculate_line_length(line_coords)
                                    
                                    hover_text = (f"Threshold Line {line_idx+1}<br>"
                                                f"Type: Threshold venu line<br>"
                                                f"Orientation: {orient_str}<br>"
                                                f"Morphology: {cluster_morph}<br>"
                                                f"Length: {line_length:.2f}Å<br>"
                                                f"Points: {len(line_coords)}")
                                    
                                    fig.add_trace(go.Scatter3d(
                                        x=line_coords[:, 0],
                                        y=line_coords[:, 1],
                                        z=line_coords[:, 2],
                                        mode='lines+markers',
                                        line=dict(color=color, width=2.0, dash='dash'),
                                        marker=dict(size=1.5, color=color, opacity=0.5),
                                        name=f'C{cid} Thresh line {line_idx+1}',
                                        hovertext=hover_text,
                                        hoverinfo='text',
                                        showlegend=False
                                    ))
                
                # Plot isolated points if they exist
                if 'pointsI' in venu and venu['pointsI']:
                    # Free interstitials - already global indices
                    point_indices = [int(idx) for idx in venu['pointsI'] if isinstance(idx, (int, np.integer))]
                    
                    if point_indices:
                        point_coords = np.array([cascade['coords'][idx][:3] for idx in point_indices])
                        fig.add_trace(go.Scatter3d(
                            x=point_coords[:, 0],
                            y=point_coords[:, 1],
                            z=point_coords[:, 2],
                            mode='markers',
                            marker=dict(size=4, color='#e76f51', symbol='circle', opacity=0.8),
                            name=f'C{cid} Free I',
                            showlegend=False
                        ))
                
                if 'pointsV' in venu and venu['pointsV']:
                    # Free vacancies - already global indices  
                    point_indices = [int(idx) for idx in venu['pointsV'] if isinstance(idx, (int, np.integer))]
                    
                    if point_indices:
                        point_coords = np.array([cascade['coords'][idx][:3] for idx in point_indices])
                        fig.add_trace(go.Scatter3d(
                            x=point_coords[:, 0],
                            y=point_coords[:, 1],
                            z=point_coords[:, 2],
                            mode='markers',
                            marker=dict(size=4, color='#7f7f7f', symbol='diamond-open', opacity=0.7),
                            name=f'C{cid} Free V',
                            showlegend=False
                        ))
        
        # Plot loops with plotDefectLoop style
        if show_loops and 'loops' in cascade:
            if cid in cascade['loops']:
                for loop_idx, loop_data in enumerate(cascade['loops'][cid]):
                    vertices = np.array(loop_data['points'])
                    orient_val = loop_data['orient']
                    loop_length = loop_data.get('length', 0)
                    loop_diameter = loop_data.get('diameter', None)  # Get diameter if it exists
                    is_significant = loop_data.get('is_significant', True)
                    
                    if len(vertices) < 3:
                        continue
                    
                    # Get orientation string - HCP-aware
                    # For HCP, try to get Burgers family from loop data or linesData
                    if structure == 'hcp':
                        # Try to get orient_full which may contain HCP-specific info
                        orient_full = loop_data.get('orient_full', {})
                        if isinstance(orient_full, dict):
                            burgers_family = orient_full.get('burgers_family')
                            type4_str = orient_full.get('type4_str')
                            if burgers_family:
                                orient_str = burgers_family
                            elif type4_str:
                                orient_str = str(type4_str)
                            else:
                                # Fall back to linesData to find the common Burgers family
                                if 'lines' in cascade and cid in cascade['lines']:
                                    lines = cascade['lines'][cid].get('lines', [])
                                    if lines:
                                        first_line = lines[0]
                                        fa = first_line.get('forceAlign', {})
                                        if fa.get('burgers_family'):
                                            orient_str = fa['burgers_family']
                                        elif fa.get('type4_str'):
                                            orient_str = str(fa['type4_str'])
                                        else:
                                            orient_str = 'c+a' if orient_val == 3 else 'unknown'
                                    else:
                                        orient_str = 'unknown'
                                else:
                                    orient_str = 'unknown'
                        else:
                            orient_str = 'unknown'
                    else:
                        # BCC/FCC style
                        if isinstance(orient_val, (int, np.integer)):
                            if orient_val == 0:
                                orient_str = 'mixed/other'
                            elif orient_val == 1:
                                orient_str = '100'
                            elif orient_val == 2:
                                orient_str = '110'
                            elif orient_val == 3:
                                orient_str = '111'
                            else:
                                orient_str = 'mixed'
                        else:
                            orient_str = 'unknown'

                    
                    # Choose loop color based on orientation
                    loop_color = None
                    if structure == 'hcp':
                         loop_color = orientation_color_map.get(orient_str)
                         if loop_color is None and hcp_family:
                              loop_color = orientation_color_map.get(hcp_family)

                    if loop_color is None:
                        if isinstance(orient_val, (int, np.integer)) and 0 <= orient_val < len(primary_colors):
                            loop_color = primary_colors[orient_val]
                        else:
                            loop_color = primary_colors[0]  # Default to dark grey for unknown
                    
                    # Set opacity based on significance
                    loop_opacity = 1.0 if is_significant else 0.4
                    # Check for character analysis data and update loop name
                    use_character_coloring = color_segments_by_character and 'character_analysis' in loop_data
                    
                    if use_character_coloring:
                        char_data = loop_data['character_analysis'] 
                        overall_char = char_data['overall_character']
                        edge_percent = char_data['overall_edge_fraction']
                        screw_percent = char_data['overall_screw_fraction']
                        loop_name = f'C{cid} Loop {loop_idx+1} [{overall_char.title()}] (E:{edge_percent:.1%} S:{screw_percent:.1%})'
                    else:
                        loop_name = f'C{cid} Loop {loop_idx+1} ({loop_length:.1f}Å)'
                    
                    # Enhanced hover text - HCP-aware
                    hover_text = (f"Loop {loop_idx+1}<br>"
                                f"Cluster: {cid}<br>"
                                f"Component type: Dislocation loop<br>")
                    
                    # For HCP, show all three: 4-index, family, description
                    if structure == 'hcp':
                        # Get HCP-specific info from linesData
                        hcp_type4 = None
                        hcp_family = None
                        hcp_desc = None
                        if 'lines' in cascade and cid in cascade['lines']:
                            lines = cascade['lines'][cid].get('lines', [])
                            if lines:
                                fa = lines[0].get('forceAlign', {})
                                hcp_type4 = fa.get('type4_str')
                                hcp_family = fa.get('burgers_family')
                                hcp_desc = fa.get('family_description')
                        
                        if hcp_type4:
                            hover_text += f"Direction: {hcp_type4}<br>"
                        if hcp_family:
                            hover_text += f"Burgers Family: {hcp_family}<br>"
                        if hcp_desc:
                            hover_text += f"Family: {hcp_desc}<br>"
                        if not (hcp_type4 or hcp_family or hcp_desc):
                            hover_text += f"Orientation: {orient_str}<br>"
                    else:
                        hover_text += f"Orientation: {orient_str}<br>"
                    
                    hover_text += f"Length: {loop_length:.2f}Å"
                    
                    # Add diameter if it exists
                    if loop_diameter is not None:
                        hover_text += f"<br>Diameter: {loop_diameter:.2f}Å"
                    
                    hover_text += (f"<br>Vertices: {len(vertices)}<br>"
                                  f"Significant: {is_significant}")

                    
                    # Check if loop is closed
                    is_closed = np.allclose(vertices[0], vertices[-1])
                    unique_vertices = vertices[:-1] if is_closed else vertices
                    
                    # Check if loop crosses PBC
                    crosses_pbc = False
                    for i in range(len(vertices)):
                        next_i = (i + 1) % len(vertices)
                        for dim in range(3):
                            if abs(vertices[next_i][dim] - vertices[i][dim]) > box_size[dim]/2.0:
                                crosses_pbc = True
                                break
                        if crosses_pbc:
                            break
                    
                    if crosses_pbc:
                        # For loops crossing PBC, plot as segments
                        segments = split_line_at_pbc(vertices.tolist(), box_size)
                        for seg_idx, segment in enumerate(segments):
                            fig.add_trace(go.Scatter3d(
                                x=segment[:, 0],
                                y=segment[:, 1],
                                z=segment[:, 2],
                                mode='lines+markers',
                                line=dict(color=loop_color, width=8),
                                marker=dict(size=3, color=loop_color, opacity=0.8 * loop_opacity),
                                name=f'{loop_name} seg-{seg_idx+1}',
                                hovertext=hover_text,
                                hoverinfo='text',
                                opacity=loop_opacity,
                                showlegend=(seg_idx == 0)
                            ))
                    else:
                        # Cubic spline interpolation for smooth loops
                        if len(unique_vertices) >= (3 if is_closed else 4):
                            try:
                                tck, u = splprep(
                                    [unique_vertices[:,0], unique_vertices[:,1], unique_vertices[:,2]], 
                                    s=0, 
                                    k=min(3, len(unique_vertices)-1),
                                    per=is_closed
                                )
                                u_new = np.linspace(0, 1, max(100, len(unique_vertices) * 10))
                                x_new, y_new, z_new = splev(u_new, tck)
                                
                                if use_character_coloring and 'segments' in char_data:
                                    # Create gradient coloring based on character data
                                    segments = char_data['segments']
                                    segment_screw_fractions = []
                                    
                                    # Extract screw fractions from segments
                                    for seg in segments:
                                        if 'screw_fraction' in seg:
                                            segment_screw_fractions.append(seg['screw_fraction'])
                                        else:
                                            segment_screw_fractions.append(0.5)  # fallback to mixed
                                    
                                    # Interpolate character values along the spline
                                    if len(segment_screw_fractions) == len(unique_vertices):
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
                                        overall_screw_frac = char_data.get('overall_screw_fraction', 0.5)
                                        color_values = [overall_screw_frac] * len(u_new)
                                    
                                    # Clamp color values to 0.2-0.8 range for better visual distinction
                                    color_values = np.clip(color_values, 0.2, 0.8)
                                    
                                    # Create character hover texts
                                    hover_texts = create_character_hover_texts(loop_name, color_values, x_new, y_new, z_new)
                                    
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
                                                len=0.6,  # Make colorbar shorter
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
                                        line=dict(color=loop_color, width=8),
                                        name=loop_name,
                                        hovertext=hover_text,
                                        hoverinfo='text',
                                        opacity=loop_opacity
                                    ))
                            except:
                                # Fallback - use character coloring if available
                                if use_character_coloring and 'segments' in char_data:
                                    segments = char_data['segments']
                                    segment_screw_fractions = [seg.get('screw_fraction', 0.5) for seg in segments]
                                    
                                    if len(segment_screw_fractions) >= len(unique_vertices):
                                        color_values = segment_screw_fractions[:len(unique_vertices)]
                                    else:
                                        overall_screw_frac = char_data.get('overall_screw_fraction', 0.5)
                                        color_values = [overall_screw_frac] * len(unique_vertices)
                                    
                                    # Clamp and create hover texts
                                    color_values = np.clip(color_values, 0.2, 0.8)
                                    hover_texts = create_character_hover_texts(loop_name, color_values, vertices[:, 0], vertices[:, 1], vertices[:, 2])
                                    
                                    fig.add_trace(go.Scatter3d(
                                        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                                        mode='lines',
                                        line=dict(
                                            color=color_values,
                                            colorscale=character_colorscale,
                                            cmin=0.2, cmax=0.8,
                                            width=8
                                        ),
                                        name=loop_name,
                                        opacity=loop_opacity,
                                        hovertemplate='%{hovertext}<extra></extra>',
                                        hovertext=hover_texts
                                    ))
                                else:
                                    # Standard fallback
                                    fig.add_trace(go.Scatter3d(
                                        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                                        mode='lines',
                                        line=dict(color=loop_color, width=8),
                                        name=loop_name,
                                        hovertext=hover_text,
                                        hoverinfo='text',
                                        opacity=loop_opacity
                                    ))
                        else:
                            # Not enough points for spline - use character coloring if available
                            if use_character_coloring and 'segments' in char_data:
                                segments = char_data['segments']
                                segment_screw_fractions = [seg.get('screw_fraction', 0.5) for seg in segments]
                                
                                if len(segment_screw_fractions) >= len(unique_vertices):
                                    color_values = segment_screw_fractions[:len(unique_vertices)]
                                else:
                                    overall_screw_frac = char_data.get('overall_screw_fraction', 0.5)
                                    color_values = [overall_screw_frac] * len(unique_vertices)
                                
                                # Clamp and create hover texts
                                color_values = np.clip(color_values, 0.2, 0.8)
                                hover_texts = create_character_hover_texts(loop_name, color_values, vertices[:, 0], vertices[:, 1], vertices[:, 2])
                                
                                fig.add_trace(go.Scatter3d(
                                    x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                                    mode='lines',
                                    line=dict(
                                        color=color_values,
                                        colorscale=character_colorscale,
                                        cmin=0.2, cmax=0.8,
                                        width=8
                                    ),
                                    name=loop_name,
                                    opacity=loop_opacity,
                                    hovertemplate='%{hovertext}<extra></extra>',
                                    hovertext=hover_texts
                                ))
                            else:
                                # Standard plotting for insufficient points
                                fig.add_trace(go.Scatter3d(
                                    x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                                    mode='lines',
                                    line=dict(color=loop_color, width=8),
                                    name=loop_name,
                                    hovertext=hover_text,
                                    hoverinfo='text',
                                    opacity=loop_opacity
                                ))
                    
                    # Show vertices if requested
                    if show_vertices:
                        fig.add_trace(go.Scatter3d(
                            x=unique_vertices[:, 0], 
                            y=unique_vertices[:, 1], 
                            z=unique_vertices[:, 2],
                            mode='markers',
                            marker=dict(size=4, color=loop_color, opacity=0.8 * loop_opacity),
                            name=f'{loop_name} vertices',
                            showlegend=False
                        ))
        
        # Plot component lines with dashed style
        # if show_lines and 'expr' in cascade and 'compLines' in cascade['expr']:
        #     if cid in cascade['expr']['compLines']:
        #         for comp_idx, comp_data in enumerate(cascade['expr']['compLines'][cid]):
        #             if len(comp_data) >= 3:
        #                 paths, ids, orients = comp_data[:3]
        #                 for i, (path, orient) in enumerate(zip(paths, orients)):
        #                     if len(path) > 0:
        #                         line_coords_list = [cascade['coords'][idx][:3] for idx in path]
        #                         
        #                         # Color and orient_str based on orientation
        #                         # For HCP, try to get info from linesData
        #                         hcp_type4 = None
        #                         hcp_family = None
        #                         hcp_desc = None
        #                         if structure == 'hcp' and 'expr' in cascade and 'linesData' in cascade['expr'] and cid in cascade['lines']:
        #                             # Find the matching line by id
        #                             for line in cascade['lines'][cid].get('lines', []):
        #                                 if line.get('id') == ids[i]:
        #                                     fa = line.get('forceAlign', {})
        #                                     hcp_type4 = fa.get('type4_str')
        #                                     hcp_family = fa.get('burgers_family')
        #                                     hcp_desc = fa.get('family_description')
        #                                     break
        #                         
        #                         if orient and isinstance(orient, tuple):
        #                             r_factor = np.rint(orient[0])
        #                             g_factor = np.rint(orient[1])
        #                             orient_sum = int(r_factor + g_factor) + 1
        #                             if 1 <= orient_sum <= 3:
        #                                 color = primary_colors[orient_sum]
        #                                 orient_str = {1: '100', 2: '110', 3: '111'}[orient_sum]
        #                             else:
        #                                 color = 'slategray'
        #                                 orient_str = 'mixed'
        #                         else:
        #                             color = 'slategray'
        #                             orient_str = 'unknown'
        #                         
        #                         # Split at PBC boundaries
        #                         line_segments = split_line_at_pbc(line_coords_list, box_size)
        #                         
        #                         for seg_idx, line_coords in enumerate(line_segments):
        #                             line_length = calculate_line_length(line_coords)
        #                             
        #                             # Build hover text - HCP-aware
        #                             hover_text = (f"Component Line {ids[i]}<br>"
        #                                         f"Type: Component line<br>")
        #                             
        #                             if structure == 'hcp' and (hcp_type4 or hcp_family or hcp_desc):
        #                                 if hcp_type4:
        #                                     hover_text += f"Direction: {hcp_type4}<br>"
        #                                 if hcp_family:
        #                                     hover_text += f"Burgers Family: {hcp_family}<br>"
        #                                 if hcp_desc:
        #                                     hover_text += f"Family: {hcp_desc}<br>"
        #                             else:
        #                                 hover_text += f"Orientation: {orient_str}<br>"
        #                             
        #                             hover_text += (f"Morphology: {cluster_morph}<br>"
        #                                         f"Length: {line_length:.2f}Å<br>"
        #                                         f"Points: {len(line_coords)}")
        #
        #                             
        #                             fig.add_trace(go.Scatter3d(
        #                                 x=line_coords[:, 0],
        #                                 y=line_coords[:, 1],
        #                                 z=line_coords[:, 2],
        #                                 mode='lines+markers',
        #                                 line=dict(color=color, width=2.5, dash='dash'),
        #                                 marker=dict(size=2.0, color=color, opacity=0.6),
        #                                 name=f'C{cid} Line {ids[i]}',
        #                                 hovertext=hover_text,
        #                                 hoverinfo='text',
        #                                 showlegend=False
        #                             ))

    # Plot single defects that are not assigned to any cluster (coord[4] == -1)
    single_sia_data = []
    single_vac_data = []
    
    for idx, coord in enumerate(cascade['coords']):
        if len(coord) >= 13 and coord[4] == -1:  # Not in any cluster
            if coord[3] == 1:  # SIA
                # Get orientation from coord[6]
                orient_dict = coord[6] if len(coord) > 6 else None
                orient_str = get_orientation_string(orient_dict) if orient_dict else None
                # Extract HCP-specific data
                hcp_type4 = None
                hcp_family = None
                hcp_desc = None
                if structure == 'hcp' and isinstance(orient_dict, dict):
                    hcp_type4 = orient_dict.get('type4_str')
                    hcp_family = orient_dict.get('burgers_family')
                    hcp_desc = orient_dict.get('family_description')

                color = orientation_color_map.get(orient_str, primary_colors[0])  # Default to dark grey
                
                # HCP Fix + Variant Coloring
                if structure == 'hcp':
                    if hcp_family:
                         if hcp_type4:
                             color = get_variant_color(hcp_type4, hcp_family)
                         elif color == primary_colors[0]:
                             color = orientation_color_map.get(hcp_family, primary_colors[0])
                
                single_sia_data.append({
                    'pos': coord[:3],
                    'surviving': coord[5] == 1,
                    'orientation': orient_str,
                    'color': color,
                    'idx': idx,
                    'hcp_type4': hcp_type4,
                    'hcp_family': hcp_family,
                    'hcp_desc': hcp_desc
                })
            else:  # Vacancy
                single_vac_data.append({
                    'pos': coord[:3],
                    'surviving': coord[5] == 1,
                    'idx': idx
                })
    
    # Plot single SIAs grouped by orientation
    if single_sia_data:
        # Group by orientation and survival status
        sia_groups = {}
        for sia in single_sia_data:
            key = (sia['orientation'], sia['surviving'], sia['color'])
            if key not in sia_groups:
                sia_groups[key] = []
            sia_groups[key].append(sia)
        
        # Plot each group
        for (orient_str, is_surviving, color), sias in sia_groups.items():
            positions = np.array([s['pos'] for s in sias])
            
            # Build hover text - HCP-aware
            hover_texts = []
            for s in sias:
                # Add coordinates rounded to 2 decimals
                text = (f"Single SIA at index {s['idx']}<br>"
                        f"Pos: ({s['pos'][0]:.2f}, {s['pos'][1]:.2f}, {s['pos'][2]:.2f})<br>")
                if structure == 'hcp' and (s.get('hcp_type4') or s.get('hcp_family') or s.get('hcp_desc')):
                    if s.get('hcp_type4'):
                        text += f"Direction: {s['hcp_type4']}<br>"
                    if s.get('hcp_family'):
                        text += f"Burgers Family: {s['hcp_family']}<br>"
                    if s.get('hcp_desc'):
                        text += f"Family: {s['hcp_desc']}"
                else:
                    text += f"Orientation: {orient_str if orient_str else 'unknown'}"
                hover_texts.append(text)
            
            orient_label = orient_str if orient_str else "unknown"
            survival_label = "surviving" if is_surviving else "annihilated"
            
            fig.add_trace(go.Scatter3d(
                x=positions[:, 0],
                y=positions[:, 1],
                z=positions[:, 2],
                mode='markers',
                marker=dict(
                    size=6,  # Consistent with clustered SIAs
                    color=color,
                    symbol='circle' if is_surviving else 'circle-open',
                    opacity=0.8 if is_surviving else 0.6
                ),
                name=f'Single SIA-{orient_label} ({survival_label})',
                hovertext=hover_texts,
                hoverinfo='text',
                showlegend=True
            ))

    
    # Plot single Vacancies
    if single_vac_data:
        # Group by survival status
        vac_surviving = [v for v in single_vac_data if v['surviving']]
        vac_annihilated = [v for v in single_vac_data if not v['surviving']]
        
        # Plot surviving single vacancies
        if vac_surviving:
            positions = np.array([v['pos'] for v in vac_surviving])
            hover_texts = [
                f"Single Vacancy at index {v['idx']}<br>Pos: ({v['pos'][0]:.2f}, {v['pos'][1]:.2f}, {v['pos'][2]:.2f})" 
                for v in vac_surviving
            ]
            
            fig.add_trace(go.Scatter3d(
                x=positions[:, 0],
                y=positions[:, 1],
                z=positions[:, 2],
                mode='markers',
                marker=dict(
                    size=7,  # Consistent with clustered vacancies
                    color=vacancy_colors['isolated'],  # Pink/Magenta for isolated
                    symbol='diamond',
                    opacity=0.8
                ),
                name='Single Vacancy (surviving)',
                hovertext=hover_texts,
                hoverinfo='text',
                showlegend=True
            ))
        
        # Plot annihilated single vacancies
        if vac_annihilated:
            positions = np.array([v['pos'] for v in vac_annihilated])
            hover_texts = [
                f"Single Vacancy (annihilated) at index {v['idx']}<br>Pos: ({v['pos'][0]:.2f}, {v['pos'][1]:.2f}, {v['pos'][2]:.2f})" 
                for v in vac_annihilated
            ]
            
            fig.add_trace(go.Scatter3d(
                x=positions[:, 0],
                y=positions[:, 1],
                z=positions[:, 2],
                mode='markers',
                marker=dict(
                    size=7,
                    color=vacancy_colors['isolated'],
                    symbol='diamond-open',
                    opacity=0.6
                ),
                name='Single Vacancy (annihilated)',
                hovertext=hover_texts,
                hoverinfo='text',
                showlegend=True
            ))

    # Add semi-transparent hulls for ring morphology clusters
    if show_ring_hulls and ring_clusters:
        for cid, points in ring_clusters.items():
            try:
                # Use alpha shape for more natural hull
                alpha_shape_result = alphashape.alphashape(points, hull_alpha)
                
                if hasattr(alpha_shape_result, 'exterior'):
                    # Extract hull vertices
                    hull_coords = np.array(alpha_shape_result.exterior.coords.xy).T
                else:
                    # Fallback to ConvexHull
                    hull = ConvexHull(points)
                    hull_coords = points[hull.vertices]
                
                # Create mesh for semi-transparent surface
                fig.add_trace(go.Mesh3d(
                    x=hull_coords[:, 0],
                    y=hull_coords[:, 1],
                    z=hull_coords[:, 2],
                    alphahull=5,
                    color='rgba(220, 53, 69, 0.2)',  # Semi-transparent red for rings
                    name=f'C{cid} Ring Hull',
                    showlegend=False
                ))
            except:
                pass  # Skip if hull calculation fails
    
    # Add semi-transparent mesh for vacancy clusters
    if vacancy_clusters:
        for cid, points in vacancy_clusters.items():
            if len(points) >= 4:  # Need at least 4 points for a 3D hull
                try:
                    points_array = np.array(points)
                    
                    # Try alpha shape first for more natural hull
                    try:
                        from scipy.spatial import ConvexHull
                        hull = ConvexHull(points_array)
                        
                        # Create mesh using Mesh3d with hull simplices
                        fig.add_trace(go.Mesh3d(
                            x=points_array[hull.vertices, 0],
                            y=points_array[hull.vertices, 1],
                            z=points_array[hull.vertices, 2],
                            i=hull.simplices[:, 0],
                            j=hull.simplices[:, 1],
                            k=hull.simplices[:, 2],
                            color=vacancy_colors['clustered'],
                            opacity=0.2,
                            name=f'C{cid} Vacancy Cluster Hull',
                            showlegend=False,
                            hoverinfo='skip'
                        ))
                    except:
                        # Fallback to alphahull if ConvexHull fails
                        fig.add_trace(go.Mesh3d(
                            x=points_array[:, 0],
                            y=points_array[:, 1],
                            z=points_array[:, 2],
                            alphahull=10,  # Adjust this value for tightness
                            color=vacancy_colors['clustered'],
                            opacity=0.2,
                            name=f'C{cid} Vacancy Cluster Hull',
                            showlegend=False,
                            hoverinfo='skip'
                        ))
                except Exception as e:
                    logger.error(f"Failed to create hull for vacancy cluster {cid}: {e}")
    
    # Update layout with box limits
    fig.update_layout(
        width=1100,
        height=850,
        title=dict(
            text='SaVi Dislocation Analysis',
            x=0.5,
            xanchor='center'
        ),
        scene=dict(
            xaxis=dict(
                title='X Coordinate (Å)',
                range=[0, box_size[0]],
                gridcolor='rgb(220, 220, 225)',
                zerolinecolor='rgb(200,200,205)',
                backgroundcolor="rgba(0,0,0,0)",
                showspikes=False
            ),
            yaxis=dict(
                title='Y Coordinate (Å)',
                range=[0, box_size[1]],
                gridcolor='rgb(220, 220, 225)',
                zerolinecolor='rgb(200,200,205)',
                backgroundcolor="rgba(0,0,0,0)",
                showspikes=False
            ),
            zaxis=dict(
                title='Z Coordinate (Å)',
                range=[0, box_size[2]],
                gridcolor='rgb(220, 220, 225)',
                zerolinecolor='rgb(200,200,205)',
                backgroundcolor="rgba(0,0,0,0)",
                showspikes=False
            ),
            aspectmode='cube',  # Ensures equal aspect ratio for all axes
            camera=dict(
                eye=dict(x=1.6, y=1.6, z=1.3),
                up=dict(x=0, y=0, z=1)
            ),
            bgcolor='rgba(248, 249, 250, 0.95)'
        ),
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='gray',
            borderwidth=1
        ),
        hovermode='closest',
        margin=dict(l=10, r=10, b=10, t=50)
    )
    
    # Open partial branches are independent line candidates, not closed loops.
    for branch in branches:
        points = np.asarray(branch.get('points', []), dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            continue
        line_id = branch.get('line_id', '?')
        burgers = branch.get('burgers_vector', '?')
        family = branch.get('burgers_type', 'partial')
        fig.add_trace(go.Scatter3d(
            x=points[:, 0], y=points[:, 1], z=points[:, 2],
            mode='lines', line=dict(color='#d62728', width=7),
            name=f'Partial branch line {line_id} · {family}',
            hovertemplate=f'Open {family} span {line_id}<br>Burgers vector (Å): {burgers}<br>'
                          'x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra></extra>'))

    # Add visibility controls with multiple dropdowns
    
    # Convert clusters_with_loops to list for use in lambda
    loop_cluster_list = list(clusters_with_loops)
    
    # Build dynamic visibility functions based on trace names and properties
    def build_visibility_array(condition_fn):
        return [condition_fn(i, fig.data[i]) for i in range(len(fig.data))]
    
    # Main visibility dropdown
    visibility_buttons = [
        dict(
            args=[{"visible": [True] * len(fig.data)}],
            label="Show All",
            method="update"
        ),
        dict(
            args=[{"visible": build_visibility_array(lambda i, trace: 'bulk' not in trace.name)}],
            label="Hide Bulk Points",
            method="update"
        ),
        dict(
            args=[{"visible": build_visibility_array(lambda i, trace: 'line' not in trace.name.lower())}],
            label="Hide All Lines",
            method="update"
        ),
        dict(
            args=[{"visible": build_visibility_array(lambda i, trace: 
                'line' not in trace.name.lower() or 'Free line' in trace.name)}],
            label="Free Lines Only",
            method="update"
        ),
        dict(
            args=[{"visible": build_visibility_array(lambda i, trace: 
                'Loop' in trace.name or 'Hull' in trace.name or 'line' in trace.name.lower() or 'VAC' in trace.name)}],
            label="Hide SIA Points",
            method="update"
        ),
        dict(
            args=[{"visible": build_visibility_array(lambda i, trace: 
                'Loop' in trace.name or 'Hull' in trace.name)}],
            label="Loops Only",
            method="update"
        ),
        dict(
            args=[{"visible": build_visibility_array(lambda i, trace: 
                'Loop' in trace.name or 'Hull' in trace.name or 'line' in trace.name.lower() or
                (not any(f'C{cid}' in trace.name for cid in loop_cluster_list)))}],
            label="Loops + Non-loop Defects",
            method="update"
        )
    ]
    
    fig.update_layout(
        updatemenus=[
            dict(
                buttons=visibility_buttons,
                direction="down",
                pad={"r": 10, "t": 10},
                showactive=True,
                x=0.95,
                xanchor="right",
                y=1.15,
                yanchor="top",
                bgcolor="rgba(255, 255, 255, 0.9)",
                bordercolor="gray",
                borderwidth=1,
                font=dict(size=11),
                name="visibility"
            )
        ],
        annotations=[
            dict(
                text="Display Options:",
                showarrow=False,
                x=0.95,
                y=1.18,
                xref="paper",
                yref="paper",
                align="right",
                xanchor="right",
                yanchor="bottom"
            )
        ]
    )
    
    if cascade.get('aggregate_envelopes'):
        from .aggregate_geometry import add_aggregate_traces
        add_aggregate_traces(fig,cascade['aggregate_envelopes'])

    return fig

# Backward-compatible alias
plotCascadeMorphology = plot_cascade