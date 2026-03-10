"""
ANOVA Test for Spatial Distribution of Psi Values

This script tests whether psi values are uniformly distributed across spatial bins
using one-way ANOVA (Analysis of Variance).

Purpose:
- Test if psi values differ significantly across spatial bins (y-coordinate based)
- H0 (Null Hypothesis): All bins have the same mean psi values (uniform distribution)
- H1 (Alternative): At least one bin has a significantly different mean psi value

If p-value > 0.05: H0 is supported (uniform distribution, no spatial bias)
If p-value <= 0.05: H0 is rejected (non-uniform distribution, spatial bias exists)

Three test scenarios are created to validate the ANOVA approach:
1. Uniform Data: Should produce high p-values (support H0)
2. Evolution Data: Should produce low p-values (reject H0)
3. Mixed Data: Should transition from high to low p-values over time
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import stats

def create_timepoint_test_data(num_timepoints=15):
    """
    Create synthetic test data across multiple timepoints with three different scenarios.
    
    Each scenario contains 30 points distributed across 3 spatial bins:
    - Bin 0: y-coordinates 0-100 (10 points)
    - Bin 1: y-coordinates 100-200 (10 points)
    - Bin 2: y-coordinates 200-300 (10 points)
    
    Returns:
        uniform_data: All bins have similar psi values (should support H0)
        evolution_data: Bins have different psi values (should reject H0)
        mixed_data: Transitions from uniform to biased over time
    """
    
    # Scenario 1: Uniform data across timepoints
    # Expected result: HIGH p-values (H0 supported - no spatial bias)
    # All bins have psi values around 0.5, similar across all spatial locations
    uniform_data = {}
    for t in range(num_timepoints):
        centroids = np.array([
            # Bin 0 (0-100): 10 points distributed in y-coordinate range 0-100
            [20, 100], [40, 150], [60, 200], [80, 250], [10, 300],
            [30, 120], [50, 180], [70, 220], [90, 280], [25, 160],
            
            # Bin 1 (100-200): 10 points distributed in y-coordinate range 100-200
            [120, 100], [140, 150], [160, 200], [180, 250], [110, 300],
            [130, 120], [150, 180], [170, 220], [190, 280], [125, 160],
            
            # Bin 2 (200-300): 10 points distributed in y-coordinate range 200-300
            [220, 100], [240, 150], [260, 200], [280, 250], [210, 300],
            [230, 120], [250, 180], [270, 220], [290, 280], [225, 160],
        ])
        
        # All psi values uniform (0.45-0.55) - no difference between bins
        psi_values = np.random.uniform(0.45, 0.55, len(centroids))
        uniform_data[t] = (centroids, psi_values)
    
    # Scenario 2: Temporal evolution with spatial bias
    # Expected result: LOW p-values (H0 rejected - strong spatial bias)
    # Bin 0 has high psi, Bin 1 has medium psi, Bin 2 has low psi
    # The bias strengthens over time
    evolution_data = {}
    for t in range(num_timepoints):
        centroids = np.array([
            # Bin 0 (0-100): 10 points
            [20, 100], [40, 150], [60, 200], [80, 250], [10, 300],
            [30, 120], [50, 180], [70, 220], [90, 280], [25, 160],
            
            # Bin 1 (100-200): 10 points  
            [120, 100], [140, 150], [160, 200], [180, 250], [110, 300],
            [130, 120], [150, 180], [170, 220], [190, 280], [125, 160],
            
            # Bin 2 (200-300): 10 points
            [220, 100], [240, 150], [260, 200], [280, 250], [210, 300],
            [230, 120], [250, 180], [270, 220], [290, 280], [225, 160],
        ])
        
        # time_factor goes from 0 (first timepoint) to 1 (last timepoint)
        time_factor = t / (num_timepoints - 1)
        
        # Create strong spatial bias with different psi values in each bin:
        # Bin 0: High psi values (0.7-0.95), increasing over time
        bin0_psi = np.random.uniform(0.7 + 0.1*time_factor, 0.9 + 0.05*time_factor, 10)
        # Bin 1: Medium psi values (0.45-0.55), constant over time
        bin1_psi = np.random.uniform(0.45, 0.55, 10)
        # Bin 2: Low psi values (0.05-0.20), decreasing over time
        bin2_psi = np.random.uniform(0.1 - 0.05*time_factor, 0.3 - 0.1*time_factor, 10)
        
        psi_values = np.concatenate([bin0_psi, bin1_psi, bin2_psi])
        evolution_data[t] = (centroids, psi_values)
    
    # Scenario 3: Mixed - starts uniform, becomes biased
    # Expected result: HIGH p-values at first (H0 supported), then LOW p-values (H0 rejected)
    # Demonstrates temporal transition from uniform to biased distribution
    mixed_data = {}
    for t in range(num_timepoints):
        centroids = np.array([
            # Bin 0 (0-100): 10 points
            [20, 100], [40, 150], [60, 200], [80, 250], [10, 300],
            [30, 120], [50, 180], [70, 220], [90, 280], [25, 160],
            
            # Bin 1 (100-200): 10 points  
            [120, 100], [140, 150], [160, 200], [180, 250], [110, 300],
            [130, 120], [150, 180], [170, 220], [190, 280], [125, 160],
            
            # Bin 2 (200-300): 10 points
            [220, 100], [240, 150], [260, 200], [280, 250], [210, 300],
            [230, 120], [250, 180], [270, 220], [290, 280], [225, 160],
        ])
        
        # Transition point: halfway through the timepoints
        transition_point = num_timepoints // 2
        
        if t < transition_point:
            # Early phase: Uniform distribution (like Scenario 1)
            # All bins have similar psi values
            psi_values = np.random.uniform(0.45, 0.55, len(centroids))
        else:
            # Late phase: Developing spatial bias (like Scenario 2)
            # Bias strength increases from 0 to 1 as time progresses past transition
            bias_strength = (t - transition_point) / (num_timepoints - transition_point)
            
            # Bin 0: psi increases from 0.5-0.6 to 0.8-0.9
            bin0_psi = np.random.uniform(0.5 + 0.3*bias_strength, 0.6 + 0.3*bias_strength, 10)
            # Bin 1: stays medium (0.45-0.55)
            bin1_psi = np.random.uniform(0.45, 0.55, 10)
            # Bin 2: psi decreases from 0.4-0.5 to 0.1-0.2
            bin2_psi = np.random.uniform(0.4 - 0.3*bias_strength, 0.5 - 0.3*bias_strength, 10)
            
            psi_values = np.concatenate([bin0_psi, bin1_psi, bin2_psi])
        
        mixed_data[t] = (centroids, psi_values)
    
    return uniform_data, evolution_data, mixed_data

def perform_anova_for_timepoint(centroids, psi_values, height=300, separation=100):
    """
    Perform one-way ANOVA test for a single timepoint to test spatial uniformity.
    
    ANOVA tests if the mean psi values are significantly different across spatial bins.
    
    Args:
        centroids: Array of (y, x) coordinates for each point
        psi_values: Array of psi values for each point
        height: Maximum y-coordinate for binning (default 300)
        separation: Bin width in y-coordinate units (default 100)
    
    Returns:
        p_value: If p > 0.05, accept H0 (uniform across bins)
                 If p <= 0.05, reject H0 (non-uniform, spatial bias exists)
    
    How it works:
    1. Divide space into bins based on y-coordinates
    2. Group psi values by their bin
    3. Use ANOVA to test if bin means are significantly different
    """
    # Extract y-coordinates (first column) for spatial binning
    y_coords = centroids[:, 0]
    psi_magnitudes = np.abs(psi_values)
    
    # Create bin edges: [0, 100, 200, 300] creates 3 bins
    bins = np.arange(0, height + separation, separation)
    
    # Group psi values by their spatial bin
    bin_groups = []
    
    for i in range(len(bins) - 1):
        # Find all points in this bin
        mask = (y_coords >= bins[i]) & (y_coords < bins[i + 1])
        if np.any(mask):
            bin_psi_values = psi_magnitudes[mask]
            bin_groups.append(bin_psi_values)
    
    # Perform one-way ANOVA: compares means across multiple groups
    # F-statistic measures between-group variance vs within-group variance
    # High F-statistic and low p-value indicate groups have different means
    if len(bin_groups) >= 2 and all(len(group) > 0 for group in bin_groups):
        f_stat, p_value = stats.f_oneway(*bin_groups)
        return p_value
    else:
        return np.nan

def test_scenario(data, scenario_name, alpha=0.05):
    """
    Run ANOVA test for all timepoints in a scenario and report results.
    
    Args:
        data: Dictionary of {timepoint: (centroids, psi_values)}
        scenario_name: Name of the scenario being tested
        alpha: Significance level (default 0.05)
    
    Returns:
        timepoints: List of timepoint numbers
        p_values: List of p-values from ANOVA tests
        valid_p_values: List of non-NaN p-values for statistics
    """
    print(f"\n=== {scenario_name} ===")
    
    timepoints = []
    p_values = []
    
    # Run ANOVA test for each timepoint
    for t, (centroids, psi_values) in data.items():
        p_value = perform_anova_for_timepoint(centroids, psi_values)
        timepoints.append(t)
        p_values.append(p_value)
        
        # Print individual results
        if not np.isnan(p_value):
            print(f"T{t:04d}: p = {p_value:.6f}")
        else:
            print(f"T{t:04d}: p = NaN")
    
    # Calculate summary statistics
    valid_p_values = [p for p in p_values if not np.isnan(p)]
    h0_supported = sum(1 for p in valid_p_values if p > alpha)
    
    print(f"\nValid tests: {len(valid_p_values)}/{len(timepoints)}")
    print(f"H₀ supported (p > {alpha}): {h0_supported}/{len(valid_p_values)} ({h0_supported/len(valid_p_values)*100:.1f}%)")
    if valid_p_values:
        print(f"Mean p-value: {np.mean(valid_p_values):.4f}")
    
    return timepoints, p_values, valid_p_values

def create_p_values_plot(all_results, alpha=0.05):
    """
    Create a visualization showing p-values across timepoints for all scenarios.
    
    The plot uses:
    - Green points: H0 supported (p > 0.05) - uniform distribution
    - Red points: H0 rejected (p <= 0.05) - spatial bias detected
    - Black dashed line: Significance threshold (alpha = 0.05)
    - Log scale: Better visualization of p-values spanning multiple orders of magnitude
    
    This plot helps validate that the ANOVA test correctly:
    - Produces high p-values for uniform data
    - Produces low p-values for biased data
    - Shows temporal trends in spatial distribution
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    colors = ['blue', 'red', 'green']
    scenario_names = ['Uniform Data', 'Evolution Data', 'Mixed Data']
    
    for i, (scenario_name, (timepoints, p_values, valid_p_values)) in enumerate(all_results.items()):
        # Extract valid (non-NaN) p-values and their timepoints
        valid_indices = [j for j, p in enumerate(p_values) if not np.isnan(p)]
        valid_timepoints = [timepoints[j] for j in valid_indices]
        valid_p_vals = [p_values[j] for j in valid_indices]
        
        # Color individual points based on whether they support H0
        point_colors = ['green' if p > alpha else 'red' for p in valid_p_vals]
        
        # Plot individual points with color indicating H0 support
        for j, (t, p, color) in enumerate(zip(valid_timepoints, valid_p_vals, point_colors)):
            ax.scatter(t, p, c=color, s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
        
        # Connect points with scenario-specific colored line
        ax.plot(valid_timepoints, valid_p_vals, color=colors[i], alpha=0.5, linewidth=1, 
                label=f'{scenario_name} (H₀ support: {sum(1 for p in valid_p_vals if p > alpha)}/{len(valid_p_vals)})')
    
    # Add horizontal line showing significance threshold
    ax.axhline(y=alpha, color='black', linestyle='--', alpha=0.7, label=f'α = {alpha}')
    
    # Format the plot
    ax.set_xlabel('Timepoint')
    ax.set_ylabel('P-value (ANOVA)')
    ax.set_title('ANOVA P-values Across Timepoints\n(Green = H₀ supported, Red = H₀ rejected)')
    ax.set_yscale('log')  # Log scale for better visualization
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(1e-6, 1)  # Standard range for p-values
    
    # Add text annotations
    ax.text(0.02, 0.98, 'H₀: All bins have same mean psi values', 
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # Save the plot
    output_dir = "test_output"
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, "anova_p_values_simple.png")
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\nSaved p-values plot to {filename}")
    plt.show()

def print_p_values_summary(all_results):
    """
    Print a simple summary of p-values for each scenario.
    """
    print(f"\n{'='*60}")
    print("P-VALUES SUMMARY")
    print(f"{'='*60}")
    
    for scenario_name, (timepoints, p_values, valid_p_values) in all_results.items():
        print(f"\n{scenario_name}:")
        print("-" * 40)
        for t, p in zip(timepoints, p_values):
            if not np.isnan(p):
                status = "H₀ supported" if p > 0.05 else "H₀ rejected"
                print(f"T{t:04d}: {p:.6f} ({status})")
            else:
                print(f"T{t:04d}: NaN")

def main():
    """
    Main function - simplified ANOVA testing with only p-values plot.
    """
    print("=== Simple ANOVA P-Values Test ===")
    print("H₀: All bins have the same mean psi values")
    print("Generating only p-values plot...")
    
    # Create test data
    num_timepoints = 15
    uniform_data, evolution_data, mixed_data = create_timepoint_test_data(num_timepoints)
    
    scenarios = [
        ("Uniform Data", uniform_data),
        ("Evolution Data", evolution_data), 
        ("Mixed Data", mixed_data)
    ]
    
    all_results = {}
    
    # Test each scenario
    for scenario_name, data in scenarios:
        timepoints, p_values, valid_p_values = test_scenario(data, scenario_name)
        all_results[scenario_name] = (timepoints, p_values, valid_p_values)
    
    # Create single p-values plot
    create_p_values_plot(all_results)
    
    # Print summary
    print_p_values_summary(all_results)

if __name__ == "__main__":
    main()
