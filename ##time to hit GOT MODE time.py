import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import numpy as np
import os
from scipy import stats

# Read the CSV file
df = pd.read_csv(r"C:\Users\sajin s s\Downloads\88.csv")

# Convert session_started_at and time_to_GOT to datetime
df['session_started_at'] = pd.to_datetime(df['session_started_at'])
df['time_to_GOT'] = pd.to_datetime(df['time_to_GOT'], errors='coerce')

# Sort by session_started_at (oldest to latest)
df = df.sort_values('session_started_at').reset_index(drop=True)

# Convert session_ended_at to datetime if it exists
if 'session_ended_at' in df.columns:
    df['session_ended_at'] = pd.to_datetime(df['session_ended_at'], errors='coerce')
   
    # Calculate next_sess_min: difference between current session_ended_at and next session_started_at
    # ONLY for sessions between 6AM and 11PM
    df['next_sess_min'] = np.nan
    for i in range(len(df) - 1):
        if pd.notna(df.loc[i, 'session_ended_at']) and pd.notna(df.loc[i + 1, 'session_started_at']):
            # Get the hour of current session end and next session start
            current_end_hour = df.loc[i, 'session_ended_at'].hour
            next_start_hour = df.loc[i + 1, 'session_started_at'].hour
           
            # Only calculate gap if both sessions are between 6AM (6) and 11PM (23)
            if (6 <= current_end_hour <= 23) and (6 <= next_start_hour <= 23):
                time_diff = (df.loc[i + 1, 'session_started_at'] - df.loc[i, 'session_ended_at']).total_seconds() / 60
                df.loc[i, 'next_sess_min'] = time_diff
else:
    print("Warning: 'session_ended_at' column not found. Skipping next_sess_min calculation.")
    df['next_sess_min'] = np.nan

# Calculate time_for_GOT - SKIP NULL VALUES instead of setting to 0
df['time_for_GOT_seconds'] = df.apply(
    lambda row: np.nan if pd.isna(row['time_to_GOT'])
    else (row['time_to_GOT'] - row['session_started_at']).total_seconds(),
    axis=1
)
df['time_for_GOT'] = df['time_for_GOT_seconds'] / 60

# Filter out rows where time_for_GOT is NaN (null time_to_GOT values)
# Keep the next_sess_min column
df_sorted = df[df['time_for_GOT'].notna()].copy()

# Sort by session_started_at
df_sorted = df_sorted.sort_values('session_started_at')

# Extract year and month
df_sorted['year_month'] = df_sorted['session_started_at'].dt.to_period('M')
df_sorted['month_name'] = df_sorted['session_started_at'].dt.strftime('%B %Y')

# Get unique months
unique_months = df_sorted['year_month'].unique()

# Calculate global y-axis max for consistent scaling
global_y_max = df_sorted['time_for_GOT'].max()
global_y_limit = global_y_max * 1.1  # Add 10% padding

# Create output directory for individual month plots
output_dir = r'C:\Users\sajin s s\Downloads\monthly_plots'
os.makedirs(output_dir, exist_ok=True)

# Create output directory for histograms
histogram_dir = r'C:\Users\sajin s s\Downloads\histogram_plots'
os.makedirs(histogram_dir, exist_ok=True)

# Color palette
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', '#BC4B51',
          '#5E548E', '#9A031E', '#FB8B24', '#0F4C5C', '#E36414', '#6A4C93']

print("="*70)
print("GENERATING INDIVIDUAL MONTH GRAPHS")
print("="*70)

# Generate individual plots for each month
for idx, month in enumerate(unique_months):
    month_data = df_sorted[df_sorted['year_month'] == month].copy()
    month_name = month_data['month_name'].iloc[0]
   
    # Debug: Print histogram data info
    valid_gaps = month_data['next_sess_min'].dropna()
    print(f"Month: {month_name}, Valid gaps count: {len(valid_gaps)}, Has next_sess_min: {'next_sess_min' in month_data.columns}")
    if len(valid_gaps) > 0:
        print(f"  Gap range: {valid_gaps.min():.2f} to {valid_gaps.max():.2f} minutes")
   
    # Create figure with two subplots (line and scatter) optimized for 27" monitor
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))
   
    color_idx = idx % len(colors)
   
    # LEFT PLOT: Line plot
    ax1.plot(month_data['session_started_at'],
            month_data['time_for_GOT'],
            marker='o',
            linestyle='-',
            markersize=5,
            linewidth=2.5,
            alpha=0.8,
            color=colors[color_idx],
            label='Time for GOT')
   
    # RIGHT PLOT: Scatter plot with regression line
    ax2.scatter(month_data['session_started_at'],
               month_data['time_for_GOT'],
               s=50,
               alpha=0.6,
               color=colors[color_idx],
               edgecolors='black',
               linewidth=0.5,
               label='Time for GOT')
   
    # Calculate regression line
    # Convert datetime to numerical values for regression
    x_numeric = (month_data['session_started_at'] - month_data['session_started_at'].min()).dt.total_seconds()
    y_values = month_data['time_for_GOT'].values
   
    # Perform linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(x_numeric, y_values)
   
    # Generate regression line points
    x_line = np.array([x_numeric.min(), x_numeric.max()])
    y_line = slope * x_line + intercept
   
    # Convert x_line back to datetime for plotting
    x_datetime = month_data['session_started_at'].min() + pd.to_timedelta(x_line, unit='s')
   
    # Plot regression line
    ax2.plot(x_datetime, y_line,
            color='red',
            linewidth=2.5,
            linestyle='--',
            alpha=0.8,
            label=f'Regression (R²={r_value**2:.3f})')
   
    # Calculate statistics
    mean_time = month_data['time_for_GOT'].mean()
    median_time = month_data['time_for_GOT'].median()
    max_time = month_data['time_for_GOT'].max()
    min_time = month_data['time_for_GOT'].min()
    std_time = month_data['time_for_GOT'].std()
    non_zero = (month_data['time_for_GOT'] > 0).sum()
    zero_count = (month_data['time_for_GOT'] == 0).sum()
   
    # Formatting for both plots
    for ax, plot_type in [(ax1, 'Line Plot'), (ax2, 'Scatter Plot with Regression')]:
        ax.set_xlabel('Date & Time', fontsize=14, fontweight='bold')
        ax.set_ylabel('Time for GOT (minutes)', fontsize=14, fontweight='bold')
        ax.set_title(f'{plot_type} - {month_name}\nTotal Sessions: {len(month_data):,}',
                     fontsize=16, fontweight='bold', pad=20)
       
        # Enhanced grid
        ax.grid(True, alpha=0.4, linestyle='--', linewidth=1)
        ax.tick_params(axis='both', labelsize=11)
       
        # Rotate x-axis labels
        ax.tick_params(axis='x', rotation=45)
        for label in ax.get_xticklabels():
            label.set_ha('right')
       
        # Set consistent y-axis limits
        ax.set_ylim(0, global_y_limit)
       
        # Add legend
        ax.legend(loc='upper right', fontsize=11)
   
    # Add detailed statistics box (only to left plot)
    stats_text = (f'Statistics:\n'
                  f'Mean: {mean_time:.2f} min\n'
                  f'Median: {median_time:.2f} min\n'
                  f'Max: {max_time:.2f} min\n'
                  f'Min: {min_time:.2f} min\n'
                  f'Std Dev: {std_time:.2f} min\n'
                  f'Non-zero: {non_zero:,}\n'
                  f'Zero: {zero_count:,}')
   
    ax1.text(0.02, 0.98, stats_text,
            transform=ax1.transAxes,
            fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7, pad=1),
            family='monospace')
   
    # Add regression statistics box (to right plot)
    reg_stats_text = (f'Regression:\n'
                     f'R²: {r_value**2:.4f}\n'
                     f'Slope: {slope*3600:.2e} min/hr\n'
                     f'p-value: {p_value:.4f}')
   
    ax2.text(0.02, 0.98, reg_stats_text,
            transform=ax2.transAxes,
            fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7, pad=1),
            family='monospace')
   
    # Tight layout
    plt.tight_layout()
   
    # Save individual plot
    filename = f'{month.strftime("%Y_%m")}_{month_name.replace(" ", "_")}.png'
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
   
    print(f"✓ Saved: {filename} ({len(month_data):,} sessions, R²={r_value**2:.3f})")
   
    # Create and save separate histogram
    if len(valid_gaps) > 0:
        fig_hist = plt.figure(figsize=(16, 9))
        ax_hist = fig_hist.add_subplot(111)
       
        # Filter gaps to 0-100 range and create bins of 10
        gaps_filtered = valid_gaps[valid_gaps <= 100]
        bins = range(0, 110, 10)  # 0, 10, 20, ..., 100
       
        ax_hist.hist(gaps_filtered,
                    bins=bins,
                    color=colors[color_idx],
                    alpha=0.7,
                    edgecolor='black',
                    linewidth=1.2)
        ax_hist.set_xlabel('Time Between Sessions (minutes)', fontsize=14, fontweight='bold')
        ax_hist.set_ylabel('Frequency', fontsize=14, fontweight='bold')
        ax_hist.set_title(f'Histogram - Time Between Sessions (6AM-11PM)\n{month_name} - Showing 0-100 min range\nTotal Sessions: {len(month_data):,}',
                         fontsize=16, fontweight='bold', pad=20)
        ax_hist.grid(True, alpha=0.4, linestyle='--', linewidth=1, axis='y')
        ax_hist.tick_params(axis='both', labelsize=11)
       
        # Add statistics for histogram - MODIFIED: Replace min/max with mode
        # Calculate statistics using ALL gaps, but visualize only 0-100
        hist_mean = valid_gaps.mean()
        hist_median = valid_gaps.median()
        hist_std = valid_gaps.std()
       
        # Calculate mode (round to nearest integer first, ignore decimals)
        rounded_gaps = valid_gaps.round(0)
        hist_mode = rounded_gaps.mode()
        mode_value = hist_mode.iloc[0] if len(hist_mode) > 0 else np.nan
       
        hist_stats_text = (f'Gap Statistics:\n'
                          f'(6AM-11PM, all data)\n'
                          f'Mean: {hist_mean:.2f} min\n'
                          f'Median: {hist_median:.2f} min\n'
                          f'Mode: {mode_value:.0f} min\n'
                          f'Std Dev: {hist_std:.2f} min\n'
                          f'Count: {len(valid_gaps):,}')
       
        ax_hist.text(0.98, 0.98, hist_stats_text,
                transform=ax_hist.transAxes,
                fontsize=11,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7, pad=1),
                family='monospace')
       
        plt.tight_layout()
       
        # Save histogram
        hist_filename = f'{month.strftime("%Y_%m")}_{month_name.replace(" ", "_")}_histogram.png'
        hist_filepath = os.path.join(histogram_dir, hist_filename)
        plt.savefig(hist_filepath, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
       
        print(f"  ✓ Saved histogram: {hist_filename} (showing {len(gaps_filtered):,} of {len(valid_gaps):,} gaps in 0-100 min range)")
    else:
        print(f"  ⚠ No histogram data available for {month_name}")

print("\n" + "="*70)
print(f"✓ All individual month plots saved to: {output_dir}")
print(f"✓ All histograms saved to: {histogram_dir}")
print("="*70)

# Create a consolidated view with 2x5 grid for 10 months (scatter with regression)
# MODIFIED: Set y-axis to 0-20 with increments of 5
fig = plt.figure(figsize=(24, 12))
gs = fig.add_gridspec(2, 5, hspace=0.35, wspace=0.25)

for idx, month in enumerate(unique_months):
    row = idx // 5
    col = idx % 5
   
    ax = fig.add_subplot(gs[row, col])
   
    month_data = df_sorted[df_sorted['year_month'] == month].copy()
    month_name = month_data['month_name'].iloc[0]
   
    color_idx = idx % len(colors)
   
    # Scatter plot
    ax.scatter(month_data['session_started_at'],
              month_data['time_for_GOT'],
              s=30,
              alpha=0.5,
              color=colors[color_idx],
              edgecolors='black',
              linewidth=0.3)
   
    # Calculate and plot regression line
    x_numeric = (month_data['session_started_at'] - month_data['session_started_at'].min()).dt.total_seconds()
    y_values = month_data['time_for_GOT'].values
   
    slope, intercept, r_value, p_value, std_err = stats.linregress(x_numeric, y_values)
   
    x_line = np.array([x_numeric.min(), x_numeric.max()])
    y_line = slope * x_line + intercept
    x_datetime = month_data['session_started_at'].min() + pd.to_timedelta(x_line, unit='s')
   
    ax.plot(x_datetime, y_line,
           color='red',
           linewidth=2,
           linestyle='--',
           alpha=0.8)
   
    ax.set_xlabel('Date', fontsize=10, fontweight='bold')
    ax.set_ylabel('Time (min)', fontsize=10, fontweight='bold')
    ax.set_title(f'{month_name}\n{len(month_data):,} sessions | R²={r_value**2:.3f}',
                 fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(axis='both', labelsize=8)
   
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_ha('right')
   
    # MODIFIED: Set y-axis to 0-20 with increments of 5
    ax.set_ylim(0, 20)
    ax.set_yticks([0, 5, 10, 15, 20])

fig.suptitle('10-Month Overview: Time for GOT Analysis with Regression (May 2025 - Feb 2026)',
             fontsize=18, fontweight='bold', y=0.998)

consolidated_path = r'C:\Users\sajin s s\Downloads\88.png'
plt.savefig(consolidated_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\n✓ Consolidated 10-month view saved to: consolidated_10month_view.png")
plt.close()

print("\nAll visualizations complete!")