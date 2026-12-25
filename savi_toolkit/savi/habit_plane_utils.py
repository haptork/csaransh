import logging
import numpy as np
import pandas as pd
from collections import Counter
from .config import orientName

logger = logging.getLogger(__name__)

def print_habit_plane_analysis(cascade, cid=None):
    """
    Print detailed habit plane analysis results.
    
    Args:
        cascade: Cascade data with loop and habit plane information
        cid: Specific cluster ID to analyze (None for all)
    """
    if 'loops' not in cascade:
        logger.info("No loop data available")
        return

    loops_data = cascade['loops']
    
    if cid is not None:
        if str(cid) not in loops_data:
            logger.info(f"No loops found for cluster {cid}")
            return
        loops_data = {str(cid): loops_data[str(cid)]}
    
    logger.info("=== Habit Plane Analysis ===\n")
    
    # Collect statistics
    all_habit_planes = []
    all_characters = []
    confidence_counts = Counter()
    
    for cluster_id, loops in loops_data.items():
        logger.info(f"Cluster {cluster_id}:")
        logger.info(f"  Number of loops: {len(loops)}")
        
        for i, loop in enumerate(loops):
            logger.info(f"\n  Loop {i+1}:")
            
            # Basic loop info
            logger.info(f"    Significance: {'Yes' if loop.get('is_significant', True) else 'No'}")
            logger.info(f"    Perimeter: {loop.get('length', 0):.3f} Å")
            logger.info(f"    Hull area: {loop.get('hull_area', 0):.3f} Ų")

            # Burgers vector (direction family) if available from orientation label
            if 'orient' in loop:
                fam = orientName.get(loop['orient'], '')
                if fam:
                    logger.info(f"    Burgers direction: <{fam}>")
            
            # Habit plane info
            if 'habit_plane' in loop:
                hp = loop['habit_plane']
                all_habit_planes.append(hp['family'])
                confidence_counts[hp['confidence']] += 1
                
                logger.info(f"    Habit plane:")
                logger.info(f"      Family: {hp['family']}")
                logger.info(f"      Type: {hp['type']}")
                logger.info(f"      Indices: {hp['indices']}")
                logger.info(f"      Confidence: {hp['confidence']}")
                angle=hp.get('angle_deviation')
                rms=hp.get('rms_fit_error')
                logger.info("      Angle deviation: " + (f"{angle:.1f}°" if angle is not None else "unindexed"))
                logger.info("      RMS fit error: " + (f"{rms:.3f} Å" if rms is not None else "unavailable"))
            else:
                logger.info(f"    Habit plane: Not calculated")
            
            # Character analysis
            if 'character_analysis' in loop:
                ca = loop['character_analysis']
                all_characters.append(ca['overall_character'])
                
                logger.info(f"    Dislocation character:")
                logger.info(f"      Overall: {ca['overall_character']}")
                logger.info(f"      Edge fraction: {ca['overall_edge_fraction']:.1%}")
                logger.info(f"      Screw fraction: {ca['overall_screw_fraction']:.1%}")
                logger.info(f"      Segments analyzed: {ca['n_segments_analyzed']}")
                
                if 'segment_distribution' in ca:
                    sd = ca['segment_distribution']
                    total_segments = sum(sd.values())
                    if total_segments > 0:
                        logger.info(f"      Segment distribution:")
                        logger.info(f"        Edge: {sd['edge']} ({100*sd['edge']/total_segments:.1f}%)")
                        logger.info(f"        Screw: {sd['screw']} ({100*sd['screw']/total_segments:.1f}%)")
                        logger.info(f"        Mixed: {sd['mixed']} ({100*sd['mixed']/total_segments:.1f}%)")
            
        logger.info("\n" + "-"*50)
    
    # Overall statistics
    if all_habit_planes:
        logger.info("\n=== Overall Statistics ===")
        logger.info(f"\nHabit plane distribution:")
        hp_counts = Counter(all_habit_planes)
        for plane, count in hp_counts.most_common():
            logger.info(f"  {plane}: {count} loops ({100*count/len(all_habit_planes):.1f}%)")
        
        logger.info(f"\nConfidence distribution:")
        for conf, count in sorted(confidence_counts.items()):
            logger.info(f"  {conf}: {count} loops ({100*count/len(all_habit_planes):.1f}%)")
        
        if all_characters:
            logger.info(f"\nCharacter distribution:")
            char_counts = Counter(all_characters)
            for char, count in char_counts.most_common():
                logger.info(f"  {char}: {count} loops ({100*count/len(all_characters):.1f}%)")


def get_habit_plane_dataframe(cascade):
    """
    Extract habit plane data into a pandas DataFrame.
    
    Args:
        cascade: Cascade data with loop information
        
    Returns:
        pandas DataFrame with habit plane analysis
    """
    try:
        import pandas as pd
    except ImportError:
        logger.info("pandas is required for this function")
        return None
    
    if 'loops' not in cascade:
        return pd.DataFrame()

    records = []

    for cluster_id, loops in cascade['loops'].items():
        for loop_idx, loop in enumerate(loops):
            record = {
                'cluster_id': cluster_id,
                'loop_index': loop_idx,
                'is_significant': loop.get('is_significant', True),
                'perimeter': loop.get('length', 0),
                'hull_area': loop.get('hull_area', 0),
                'circular_diameter': loop.get('circular_diameter', 0),
                'max_diameter': loop.get('max_diameter', 0),
            }
            
            # Add habit plane info
            if 'habit_plane' in loop:
                hp = loop['habit_plane']
                record.update({
                    'habit_plane_family': hp['family'],
                    'habit_plane_type': hp['type'],
                    'habit_plane_indices': str(hp['indices']),
                    'habit_plane_confidence': hp['confidence'],
                    'angle_deviation': hp['angle_deviation'],
                    'fit_rms_error': hp['rms_fit_error']
                })
            
            # Add character analysis
            if 'character_analysis' in loop:
                ca = loop['character_analysis']
                record.update({
                    'overall_character': ca['overall_character'],
                    'edge_fraction': ca['overall_edge_fraction'],
                    'screw_fraction': ca['overall_screw_fraction'],
                    'n_segments': ca['n_segments_analyzed']
                })
            
            records.append(record)
    
    return pd.DataFrame(records)


def plot_habit_plane_distribution(cascade, save_path=None):
    """
    Create visualization of habit plane distributions.
    
    Args:
        cascade: Cascade data
        save_path: Optional path to save the plot
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        logger.info("matplotlib and seaborn are required for this function")
        return
    
    df = get_habit_plane_dataframe(cascade)
    if df.empty:
        logger.info("No data to plot")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Habit plane family distribution
    if 'habit_plane_family' in df.columns:
        ax = axes[0, 0]
        family_counts = df['habit_plane_family'].value_counts()
        family_counts.plot(kind='bar', ax=ax)
        ax.set_title('Habit Plane Family Distribution')
        ax.set_xlabel('Plane Family')
        ax.set_ylabel('Count')
        ax.tick_params(axis='x', rotation=45)
    
    # 2. Confidence distribution
    if 'habit_plane_confidence' in df.columns:
        ax = axes[0, 1]
        conf_order = ['high', 'medium', 'low', 'very_low']
        conf_counts = df['habit_plane_confidence'].value_counts()
        conf_counts = conf_counts.reindex(conf_order, fill_value=0)
        conf_counts.plot(kind='bar', ax=ax, color=['green', 'yellow', 'orange', 'red'])
        ax.set_title('Habit Plane Confidence Distribution')
        ax.set_xlabel('Confidence Level')
        ax.set_ylabel('Count')
    
    # 3. Character distribution
    if 'overall_character' in df.columns:
        ax = axes[1, 0]
        char_counts = df['overall_character'].value_counts()
        char_counts.plot(kind='pie', ax=ax, autopct='%1.1f%%')
        ax.set_title('Dislocation Character Distribution')
        ax.set_ylabel('')
    
    # 4. Edge/Screw fraction scatter
    if 'edge_fraction' in df.columns and 'screw_fraction' in df.columns:
        ax = axes[1, 1]
        scatter = ax.scatter(df['edge_fraction'], df['screw_fraction'], 
                           c=df['hull_area'], cmap='viridis', alpha=0.6)
        ax.set_xlabel('Edge Fraction')
        ax.set_ylabel('Screw Fraction')
        ax.set_title('Edge vs Screw Character')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.plot([0, 1], [1, 0], 'k--', alpha=0.3)  # Reference line
        plt.colorbar(scatter, ax=ax, label='Hull Area (Ų)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def correlate_habit_plane_with_properties(cascade):
    """
    Analyze correlations between habit planes and loop properties.
    
    Args:
        cascade: Cascade data
    """
    df = get_habit_plane_dataframe(cascade)
    if df.empty or 'habit_plane_family' not in df.columns:
        logger.info("Insufficient data for correlation analysis")
        return
    
    logger.info("=== Habit Plane Correlations ===\n")
    
    # Group by habit plane family
    grouped = df.groupby('habit_plane_family')
    
    logger.info("Average properties by habit plane family:")
    properties = ['hull_area', 'perimeter', 'edge_fraction', 'screw_fraction']
    
    for prop in properties:
        if prop in df.columns:
            logger.info(f"\n{prop}:")
            means = grouped[prop].mean().sort_values(ascending=False)
            for plane, value in means.items():
                logger.info(f"  {plane}: {value:.3f}")
    
    # Character preference by plane
    if 'overall_character' in df.columns:
        logger.info("\nCharacter distribution by habit plane:")
        for plane in df['habit_plane_family'].unique():
            plane_df = df[df['habit_plane_family'] == plane]
            char_dist = plane_df['overall_character'].value_counts(normalize=True)
            logger.info(f"\n{plane}:")
            for char, frac in char_dist.items():
                logger.info(f"  {char}: {frac:.1%}")
    
    # Size correlation
    if 'hull_area' in df.columns:
        logger.info("\nSize distribution by habit plane:")
        for plane in df['habit_plane_family'].unique():
            plane_df = df[df['habit_plane_family'] == plane]
            logger.info(f"\n{plane}:")
            logger.info(f"  Mean area: {plane_df['hull_area'].mean():.1f} Ų")
            logger.info(f"  Std area: {plane_df['hull_area'].std():.1f} Ų")
            logger.info(f"  Count: {len(plane_df)}")


def validate_habit_plane_assignment(cascade, tolerance_degrees=15):
    """
    Validate habit plane assignments and identify outliers.
    
    Args:
        cascade: Cascade data
        tolerance_degrees: Maximum acceptable deviation for high confidence
        
    Returns:
        dict: Validation results
    """
    df = get_habit_plane_dataframe(cascade)
    if df.empty or 'angle_deviation' not in df.columns:
        return None
    
    validation = {
        'total_loops': len(df),
        'high_confidence': len(df[df['habit_plane_confidence'] == 'high']),
        'outliers': [],
        'suspicious_assignments': []
    }
    
    # Find outliers (very high angle deviation)
    outliers = df[df['angle_deviation'] > tolerance_degrees]
    for idx, row in outliers.iterrows():
        validation['outliers'].append({
            'cluster_id': row['cluster_id'],
            'loop_index': row['loop_index'],
            'assigned_plane': row.get('habit_plane_family', 'N/A'),
            'deviation': row['angle_deviation'],
            'confidence': row.get('habit_plane_confidence', 'N/A')
        })
    
    # Find suspicious assignments (low confidence but significant loops)
    if 'is_significant' in df.columns:
        suspicious = df[(df['is_significant'] == True) & 
                       (df['habit_plane_confidence'].isin(['low', 'very_low']))]
        for idx, row in suspicious.iterrows():
            validation['suspicious_assignments'].append({
                'cluster_id': row['cluster_id'],
                'loop_index': row['loop_index'],
                'assigned_plane': row.get('habit_plane_family', 'N/A'),
                'deviation': row['angle_deviation']
            })
    
    validation['confidence_rate'] = validation['high_confidence'] / validation['total_loops']
    validation['outlier_rate'] = len(validation['outliers']) / validation['total_loops']
    
    return validation
