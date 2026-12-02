#!/usr/bin/env python3
"""
Defect Visualization Module

สร้าง plot เหมือนรูปเดิม:
(a) Detection Overview along Seam
(b) Error Distribution
(c) Error Statistics (box plot)
(d) Inter-Defect Distances
(e) Spacing Error
"""

import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend - MUST be before importing pyplot

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from typing import List, Optional, Tuple
from dataclasses import dataclass
import json
import os

# =========================================================================
# High DPI settings for paper-quality figures
# =========================================================================
FIGURE_DPI = 300  # High resolution for paper
FONT_SIZE = 11
TITLE_SIZE = 13
LABEL_SIZE = 11

plt.rcParams.update({
    'font.size': FONT_SIZE,
    'axes.titlesize': TITLE_SIZE,
    'axes.labelsize': LABEL_SIZE,
    'xtick.labelsize': FONT_SIZE - 1,
    'ytick.labelsize': FONT_SIZE - 1,
    'legend.fontsize': FONT_SIZE - 1,
    'figure.dpi': FIGURE_DPI,
    'savefig.dpi': FIGURE_DPI,
    'font.family': 'serif',
    'mathtext.fontset': 'dejavuserif',
})
from matplotlib.patches import Patch
from typing import List, Optional, Tuple
from dataclasses import dataclass
import json
import os


@dataclass
class GroundTruth:
    """Ground truth defect positions"""
    spacing_m: float
    seam_length_m: float
    start_offset_m: float = 0.0
    
    # =========================================================================
    # CONFIGURABLE: Positions to exclude (in meters)
    # แก้ไขตรงนี้ถ้าต้องการ exclude ตำแหน่งอื่น
    # =========================================================================
    exclude_positions_m: tuple = (0.0, 1.50, 3.00)  # 0cm, 150cm, 300cm
    exclude_tolerance_m: float = 0.05  # ±5cm tolerance for exclusion
    
    @property
    def positions(self) -> np.ndarray:
        """Generate GT positions along seam (excluding specified positions)"""
        all_positions = []
        pos = self.start_offset_m
        while pos <= self.seam_length_m:
            all_positions.append(pos)
            pos += self.spacing_m
        
        # Filter out excluded positions
        filtered = []
        for p in all_positions:
            exclude = False
            for ex_pos in self.exclude_positions_m:
                if abs(p - ex_pos) <= self.exclude_tolerance_m:
                    exclude = True
                    break
            if not exclude:
                filtered.append(p)
        
        return np.array(filtered)
    
    @property
    def count(self) -> int:
        return len(self.positions)


def match_detections_to_gt(detected_arc_lengths: np.ndarray,
                           gt_positions: np.ndarray,
                           matching_threshold_m: float = 0.10) -> Tuple[List, List, List]:
    """
    Match detected defects to ground truth
    
    Returns:
        matched_pairs: List of (gt_idx, det_idx, error)
        unmatched_gt: List of gt_idx with no match
        unmatched_det: List of det_idx with no match (false positives)
    """
    if len(detected_arc_lengths) == 0:
        return [], list(range(len(gt_positions))), []
    
    if len(gt_positions) == 0:
        return [], [], list(range(len(detected_arc_lengths)))
    
    # Greedy matching: for each GT, find closest detection
    matched_pairs = []
    used_detections = set()
    
    for gt_idx, gt_pos in enumerate(gt_positions):
        errors = np.abs(detected_arc_lengths - gt_pos)
        
        # Find best unused detection
        sorted_indices = np.argsort(errors)
        
        for det_idx in sorted_indices:
            if det_idx not in used_detections and errors[det_idx] <= matching_threshold_m:
                matched_pairs.append((gt_idx, det_idx, detected_arc_lengths[det_idx] - gt_pos))
                used_detections.add(det_idx)
                break
    
    # Find unmatched
    matched_gt = {p[0] for p in matched_pairs}
    matched_det = {p[1] for p in matched_pairs}
    
    unmatched_gt = [i for i in range(len(gt_positions)) if i not in matched_gt]
    unmatched_det = [i for i in range(len(detected_arc_lengths)) if i not in matched_det]
    
    return matched_pairs, unmatched_gt, unmatched_det


def create_evaluation_plots(detected_arc_lengths: np.ndarray,
                            seam_length_m: float,
                            gt_spacing_m: float = 0.30,
                            max_valid_spacing_m: float = 0.35,
                            output_path: Optional[str] = None,
                            title_prefix: str = "") -> dict:
    """
    Create evaluation plots based on SPACING CONSISTENCY
    
    หลักการ: ไม่สน absolute position, วัดแค่ว่า spacing ระหว่าง detections 
    ใกล้เคียง gt_spacing แค่ไหน
    
    Args:
        detected_arc_lengths: Array of detected defect positions (meters)
        seam_length_m: Total seam length (meters)
        gt_spacing_m: Expected spacing between defects (meters)
        max_valid_spacing_m: Maximum valid spacing (meters)
                             Intervals > this are excluded (e.g., robot turning back)
                             Default: 0.35m (35cm) for 30cm GT spacing
        output_path: Path to save figure (optional)
        title_prefix: Prefix for plot titles
        
    Returns:
        Dictionary with evaluation metrics
    """
    # Sort detections
    detected = np.sort(detected_arc_lengths)
    detected_cm = detected * 100
    gt_spacing_cm = gt_spacing_m * 100
    max_valid_spacing_cm = max_valid_spacing_m * 100
    
    # Calculate inter-defect distances
    inter_distances_all = np.diff(detected) if len(detected) > 1 else np.array([])
    inter_distances_all_cm = inter_distances_all * 100
    
    # =========================================================================
    # Filter out invalid intervals (e.g., robot turning back)
    # =========================================================================
    valid_mask = inter_distances_all_cm <= max_valid_spacing_cm
    inter_distances_cm = inter_distances_all_cm[valid_mask]
    invalid_intervals = np.where(~valid_mask)[0]
    
    if len(invalid_intervals) > 0:
        print(f"  NOTE: Excluded {len(invalid_intervals)} intervals > {max_valid_spacing_cm:.0f}cm: {invalid_intervals.tolist()}")
    
    # Spacing errors (relative to expected spacing) - only for valid intervals
    spacing_errors_cm = inter_distances_cm - gt_spacing_cm if len(inter_distances_cm) > 0 else np.array([])
    
    # Expected count based on seam length
    expected_count = int(seam_length_m / gt_spacing_m)
    
    # Create figure
    fig = plt.figure(figsize=(14, 10))
    
    # =========================================================================
    # (a) Detection Overview along Seam
    # =========================================================================
    ax1 = fig.add_subplot(3, 2, (1, 2))
    
    # Plot detected markers
    ax1.scatter(detected_cm, [0] * len(detected_cm),
                marker='o', s=100, c='red', label='Detected', zorder=3)
    
    # Add labels
    for i, pos in enumerate(detected_cm):
        ax1.annotate(f'D{i}', (pos, 0), textcoords="offset points", 
                     xytext=(0, 15), ha='center', fontsize=8)
    
    # Draw spacing arrows (color by validity)
    for i in range(len(inter_distances_all_cm)):
        mid = (detected_cm[i] + detected_cm[i+1]) / 2
        dist = inter_distances_all_cm[i]
        
        # Check if this interval is valid
        is_valid = dist <= max_valid_spacing_cm
        
        if is_valid:
            # Valid interval: green if within tolerance, red if outside
            color = 'green' if abs(dist - gt_spacing_cm) <= 5 else 'red'
        else:
            # Invalid interval (excluded): gray with X mark
            color = 'gray'
        
        ax1.annotate('', xy=(detected_cm[i+1], -0.3), xytext=(detected_cm[i], -0.3),
                     arrowprops=dict(arrowstyle='<->', color=color, lw=1.5))
        
        if is_valid:
            ax1.text(mid, -0.5, f'{dist:.1f}', ha='center', fontsize=8, color=color)
        else:
            # Mark as excluded
            ax1.text(mid, -0.5, f'{dist:.1f}\n(excluded)', ha='center', fontsize=7, 
                     color=color, style='italic')
    
    ax1.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax1.set_xlim(0, seam_length_m * 100)
    ax1.set_ylim(-1, 1)
    ax1.set_yticks([])
    ax1.set_xlabel('Arc Length (cm)')
    ax1.set_title(f'{title_prefix}(a) Detection Overview (Expected: {gt_spacing_cm:.0f}cm, Max valid: {max_valid_spacing_cm:.0f}cm)')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3, axis='x')
    
    # =========================================================================
    # (b) Spacing Distribution (Histogram)
    # =========================================================================
    ax2 = fig.add_subplot(3, 2, 3)
    
    if len(inter_distances_cm) > 0:
        # Dynamic bins based on data range
        min_dist = max(0, min(inter_distances_cm) - 5)
        max_dist = max(inter_distances_cm) + 5
        bins = np.arange(min_dist, max_dist + 2, 2)
        
        ax2.hist(inter_distances_cm, bins=bins, color='steelblue', edgecolor='white', alpha=0.8)
        ax2.axvline(x=gt_spacing_cm, color='green', linestyle='--', linewidth=2, 
                    label=f'Expected: {gt_spacing_cm:.0f}cm')
        ax2.axvline(x=np.mean(inter_distances_cm), color='red', linestyle='--', 
                    linewidth=2, label=f'Mean: {np.mean(inter_distances_cm):.1f}cm')
    
    ax2.set_xlabel('Inter-Defect Distance (cm)')
    ax2.set_ylabel('Count')
    ax2.set_title(f'{title_prefix}(b) Spacing Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # =========================================================================
    # (c) Spacing Statistics (Box plot)
    # =========================================================================
    ax3 = fig.add_subplot(3, 2, 4)
    
    if len(inter_distances_cm) > 0:
        bp = ax3.boxplot(inter_distances_cm, vert=True, patch_artist=True)
        bp['boxes'][0].set_facecolor('lightblue')
        ax3.axhline(y=gt_spacing_cm, color='green', linestyle='--', linewidth=2,
                    label=f'Expected: {gt_spacing_cm:.0f}cm')
        
        mean_spacing = np.mean(inter_distances_cm)
        std_spacing = np.std(inter_distances_cm)
        mae_spacing = np.mean(np.abs(spacing_errors_cm))
        
        stats_text = f'Mean: {mean_spacing:.1f}cm\nStd: {std_spacing:.1f}cm\nMAE: {mae_spacing:.1f}cm'
        ax3.text(1.35, ax3.get_ylim()[0] + (ax3.get_ylim()[1]-ax3.get_ylim()[0])*0.7, 
                 stats_text, fontsize=10, bbox=dict(boxstyle='round', facecolor='lightyellow'))
    
    ax3.set_ylabel('Distance (cm)')
    ax3.set_xticklabels(['Spacing'])
    ax3.set_title(f'{title_prefix}(c) Spacing Statistics')
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.3)
    
    # =========================================================================
    # (d) Inter-Defect Distances (Bar chart) - All intervals, gray for excluded
    # =========================================================================
    ax4 = fig.add_subplot(3, 2, 5)
    
    if len(inter_distances_all_cm) > 0:
        x_positions = range(len(inter_distances_all_cm))
        x_labels = [f'{i}-{i+1}' for i in range(len(inter_distances_all_cm))]
        
        # Color based on validity and error
        colors = []
        for i, d in enumerate(inter_distances_all_cm):
            if d > max_valid_spacing_cm:
                colors.append('lightgray')  # Excluded
            elif abs(d - gt_spacing_cm) <= 5:
                colors.append('green')  # Valid and within tolerance
            else:
                colors.append('salmon')  # Valid but outside tolerance
        
        bars = ax4.bar(x_positions, inter_distances_all_cm, color=colors, edgecolor='white')
        ax4.axhline(y=gt_spacing_cm, color='red', linestyle='--', linewidth=2, 
                    label=f'Expected: {gt_spacing_cm:.0f}cm')
        ax4.axhline(y=max_valid_spacing_cm, color='gray', linestyle=':', linewidth=1.5,
                    label=f'Max valid: {max_valid_spacing_cm:.0f}cm')
        
        ax4.set_xticks(x_positions)
        ax4.set_xticklabels(x_labels, rotation=45 if len(x_labels) > 10 else 0)
    
    ax4.set_xlabel('Interval')
    ax4.set_ylabel('Distance (cm)')
    ax4.set_title(f'{title_prefix}(d) Inter-Defect Distances (gray = excluded)')
    ax4.legend(loc='upper right', fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    # =========================================================================
    # (e) Spacing Error (Bar chart) - Only valid intervals
    # =========================================================================
    ax5 = fig.add_subplot(3, 2, 6)
    
    if len(spacing_errors_cm) > 0:
        # Create labels for valid intervals only
        valid_indices = np.where(valid_mask)[0]
        x_positions = range(len(spacing_errors_cm))
        x_labels = [f'{valid_indices[i]}-{valid_indices[i]+1}' for i in range(len(spacing_errors_cm))]
        
        # Color based on sign
        colors = ['green' if abs(e) <= 5 else 'red' for e in spacing_errors_cm]
        
        ax5.bar(x_positions, spacing_errors_cm, color=colors, edgecolor='white', alpha=0.8)
        ax5.axhline(y=0, color='black', linestyle='-', linewidth=1)
        
        # ±5cm tolerance lines
        ax5.axhline(y=5, color='orange', linestyle=':', alpha=0.7)
        ax5.axhline(y=-5, color='orange', linestyle=':', alpha=0.7)
        
        mae_spacing = np.mean(np.abs(spacing_errors_cm))
        n_valid = len(spacing_errors_cm)
        n_excluded = len(invalid_intervals)
        ax5.text(0.02, 0.98, f'MAE: {mae_spacing:.2f} cm\n(n={n_valid}, excluded={n_excluded})',
                 transform=ax5.transAxes, fontsize=10, verticalalignment='top',
                 fontweight='bold', bbox=dict(boxstyle='round', facecolor='lightyellow'))
        
        ax5.set_xticks(x_positions)
        ax5.set_xticklabels(x_labels, rotation=45 if len(x_labels) > 10 else 0)
    
    ax5.set_xlabel('Interval (valid only)')
    ax5.set_ylabel('Error (cm)')
    ax5.set_title(f'{title_prefix}(e) Spacing Error (deviation from {gt_spacing_cm:.0f}cm)')
    ax5.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save if path provided
    if output_path:
        # Save PNG with high DPI
        plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches='tight')
        print(f"  Saved plot: {output_path}")
        
        # Also save PDF if PNG
        if output_path.endswith('.png'):
            pdf_path = output_path.replace('.png', '.pdf')
            plt.savefig(pdf_path, dpi=FIGURE_DPI, bbox_inches='tight')
            print(f"  Saved plot: {pdf_path}")
    
    plt.close(fig)
    
    # =========================================================================
    # Calculate metrics (only from valid intervals)
    # =========================================================================
    metrics = {
        'detected_count': len(detected),
        'expected_count': expected_count,
        'seam_length_cm': seam_length_m * 100,
        'expected_spacing_cm': gt_spacing_cm,
        'max_valid_spacing_cm': max_valid_spacing_cm,
        'total_intervals': len(inter_distances_all_cm),
        'valid_intervals': len(inter_distances_cm),
        'excluded_intervals': len(invalid_intervals),
        'excluded_interval_indices': invalid_intervals.tolist() if len(invalid_intervals) > 0 else [],
    }
    
    if len(inter_distances_cm) > 0:
        metrics['spacing_mean_cm'] = float(np.mean(inter_distances_cm))
        metrics['spacing_std_cm'] = float(np.std(inter_distances_cm))
        metrics['spacing_mae_cm'] = float(np.mean(np.abs(spacing_errors_cm)))
        metrics['spacing_rmse_cm'] = float(np.sqrt(np.mean(np.array(spacing_errors_cm)**2)))
        metrics['spacing_min_cm'] = float(np.min(inter_distances_cm))
        metrics['spacing_max_cm'] = float(np.max(inter_distances_cm))
        
        # Consistency score: % of valid intervals within ±5cm of expected
        within_tolerance = np.sum(np.abs(spacing_errors_cm) <= 5)
        metrics['consistency_pct'] = float(within_tolerance / len(spacing_errors_cm) * 100)
    
    return metrics


def plot_from_json(merged_defects_json: str,
                   gt_spacing_m: float = 0.30,
                   output_path: Optional[str] = None):
    """
    Create plots from saved merged_defects JSON file
    
    Args:
        merged_defects_json: Path to merged_defects_*.json
        gt_spacing_m: Ground truth spacing
        output_path: Path to save figure
    """
    with open(merged_defects_json, 'r') as f:
        data = json.load(f)
    
    seam_length = data['seam_length_m']
    defects = data['defects']
    
    arc_lengths = np.array([d['arc_length'] for d in defects])
    
    if output_path is None:
        output_path = merged_defects_json.replace('.json', '_plot.png')
    
    metrics = create_evaluation_plots(
        detected_arc_lengths=arc_lengths,
        seam_length_m=seam_length,
        gt_spacing_m=gt_spacing_m,
        output_path=output_path
    )
    
    print("\nEvaluation Metrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.3f}")
        else:
            print(f"  {k}: {v}")
    
    return metrics


# =============================================================================
# Integration with DefectPostProcessor
# =============================================================================

def visualize_post_processing_results(merged_defects: list,
                                      seam_length_m: float,
                                      gt_spacing_m: float = 0.30,
                                      output_dir: str = ".",
                                      timestamp: str = None):
    """
    Create visualization from MergedDefect objects
    
    Args:
        merged_defects: List of MergedDefect objects
        seam_length_m: Total seam length
        gt_spacing_m: Ground truth spacing
        output_dir: Directory to save outputs
        timestamp: Optional timestamp string
    """
    from datetime import datetime
    
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Extract arc lengths
    arc_lengths = np.array([d.arc_length for d in merged_defects])
    
    # Create plots
    output_path = os.path.join(output_dir, f"evaluation_plot_{timestamp}.png")
    
    metrics = create_evaluation_plots(
        detected_arc_lengths=arc_lengths,
        seam_length_m=seam_length_m,
        gt_spacing_m=gt_spacing_m,
        output_path=output_path,
        title_prefix=""
    )
    
    # Save metrics
    metrics_path = os.path.join(output_dir, f"evaluation_metrics_{timestamp}.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved metrics: {metrics_path}")
    
    return metrics


# =============================================================================
# Demo
# =============================================================================

if __name__ == '__main__':
    print("Demo: Defect Visualization")
    print("="*60)
    
    # Simulate detected defects (similar to original image pattern)
    # GT should be at: 0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300 cm
    # But we detect with some errors and extra false positives
    
    detected_cm = np.array([
        5, 15, 25, 35, 45,  # Multiple detections around 30cm (over-detection)
        55, 65, 75, 85,     # Multiple around 60-90cm
        95, 105,            # Around 90cm
        150, 155,           # Around 150cm
        200, 210,           # Around 210cm
        250, 260, 270,      # Around 240-270cm
        290                 # Around 300cm
    ])
    
    detected_m = detected_cm / 100.0
    seam_length_m = 3.0  # 300cm
    
    metrics = create_evaluation_plots(
        detected_arc_lengths=detected_m,
        seam_length_m=seam_length_m,
        gt_spacing_m=0.30,
        output_path='/home/claude/demo_evaluation_plot.png'
    )
    
    print("\nMetrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.3f}")
        else:
            print(f"  {k}: {v}")
    
    # plt.show()  # Not needed with Agg backend