import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import numpy as np
import os
from scipy import stats

# Read the CSV file
df = pd.read_csv(r"C:\Users\sajin s s\Downloads\150.csv")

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

# Filter for sessions between 6AM and 11PM
df_sorted['session_hour'] = df_sorted['session_started_at'].dt.hour
df_sorted = df_sorted[(df_sorted['session_hour'] >= 6) & (df_sorted['session_hour'] <= 23)].copy()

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

# Create output directory for temperature plots
temp_plot_dir = r'C:\Users\sajin s s\Downloads\temperature_plots_150'
os.makedirs(temp_plot_dir, exist_ok=True)

# Color palette for temperature probes
temp_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']  # Red, Teal, Blue, Orange
probe_names = ['start_gun_temp_p_1', 'start_gun_temp_p_2', 'start_gun_temp_n_1', 'start_gun_temp_n_2']
probe_labels = ['P1', 'P2', 'N1', 'N2']

print("="*70)
print("GENERATING TEMPERATURE VS TIME FOR GOT PLOTS")
print("="*70)

# Generate individual plots for each month
for idx, month in enumerate(unique_months):
    month_data = df_sorted[df_sorted['year_month'] == month].copy()
    month_name = month_data['month_name'].iloc[0]
   
    print(f"\nMonth: {month_name}, Total sessions: {len(month_data):,}")
   
    # Create figure with 4 subplots (one for each temperature probe)
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    axes = axes.flatten()
   
    for i, (temp_col, color, label) in enumerate(zip(probe_names, temp_colors, probe_labels)):
        ax = axes[i]
        
        # Filter data where temperature is not null
        valid_data = month_data[month_data[temp_col].notna()].copy()
        
        if len(valid_data) > 0:
            # Sort by temperature for better visualization
            valid_data = valid_data.sort_values(temp_col)
            
            # Scatter plot: Temperature on X-axis, Time for GOT on Y-axis
            ax.scatter(valid_data[temp_col],
                      valid_data['time_for_GOT'],
                      s=50,
                      alpha=0.6,
                      color=color,
                      edgecolors='black',
                      linewidth=0.5,
                      label=f'Temp {label}')
           
            # Calculate regression line
            x_temp = valid_data[temp_col].values
            y_values = valid_data['time_for_GOT'].values
           
            # Remove any remaining NaN values
            valid_mask = ~np.isnan(x_temp) & ~np.isnan(y_values)
            if valid_mask.sum() > 1:
                slope, intercept, r_value, p_value, std_err = stats.linregress(x_temp[valid_mask], y_values[valid_mask])
               
                # Generate regression line points
                x_line = np.array([x_temp[valid_mask].min(), x_temp[valid_mask].max()])
                y_line = slope * x_line + intercept
               
                # Plot regression line
                ax.plot(x_line, y_line,
                       color='red',
                       linewidth=2.5,
                       linestyle='--',
                       alpha=0.8,
                       label=f'Regression (R²={r_value**2:.3f})')
               
                # Add regression statistics box
                reg_stats_text = (f'Regression:\n'
                                 f'R²: {r_value**2:.4f}\n'
                                 f'Slope: {slope:.4f}\n'
                                 f'p-value: {p_value:.4f}\n'
                                 f'Points: {valid_mask.sum():,}')
               
                ax.text(0.02, 0.98, reg_stats_text,
                       transform=ax.transAxes,
                       fontsize=10,
                       verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7, pad=1),
                       family='monospace')
        
            # Formatting
            ax.set_xlabel(f'Temperature {label} (°C)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Time for GOT (minutes)', fontsize=12, fontweight='bold')
            ax.set_title(f'Time for GOT vs Temperature {label} (6AM-11PM)\n{month_name} - {len(valid_data):,} sessions',
                        fontsize=13, fontweight='bold', pad=15)
            ax.grid(True, alpha=0.4, linestyle='--', linewidth=1)
            ax.tick_params(axis='both', labelsize=10)
            ax.set_ylim(0, 20)
            ax.set_yticks([0, 5, 10, 15, 20])
            ax.legend(loc='upper right', fontsize=10)
        else:
            # No data available
            ax.text(0.5, 0.5, f'No data available\nfor Temperature {label}\n(6AM-11PM sessions)',
                   transform=ax.transAxes,
                   fontsize=12,
                   horizontalalignment='center',
                   verticalalignment='center',
                   bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7, pad=1))
            ax.set_xlabel(f'Temperature {label} (°C)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Time for GOT (minutes)', fontsize=12, fontweight='bold')
            ax.set_title(f'Time for GOT vs Temperature {label} (6AM-11PM)\n{month_name}',
                        fontsize=13, fontweight='bold', pad=15)
   
    # Overall title
    fig.suptitle(f'Time for GOT vs Temperature Analysis (6AM-11PM Sessions) - {month_name}\nTotal Sessions: {len(month_data):,}',
                fontsize=18, fontweight='bold', y=0.995)
   
    # Tight layout
    plt.tight_layout(rect=[0, 0, 1, 0.985])
   
    # Save plot
    filename = f'{month.strftime("%Y_%m")}_{month_name.replace(" ", "_")}_temp_analysis.png'
    filepath = os.path.join(temp_plot_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
   
    print(f"✓ Saved: {filename}")

print("\n" + "="*70)
print(f"✓ All temperature plots saved to: {temp_plot_dir}")
print("="*70)

# Create a consolidated view showing all 4 temperature probes for all months
print("\nGenerating consolidated temperature analysis...")

for temp_idx, (temp_col, color, label) in enumerate(zip(probe_names, temp_colors, probe_labels)):
    fig = plt.figure(figsize=(24, 12))
    gs = fig.add_gridspec(2, 5, hspace=0.35, wspace=0.25)
    
    for idx, month in enumerate(unique_months):
        if idx >= 10:  # Only show first 10 months
            break
            
        row = idx // 5
        col = idx % 5
       
        ax = fig.add_subplot(gs[row, col])
       
        month_data = df_sorted[df_sorted['year_month'] == month].copy()
        month_name = month_data['month_name'].iloc[0]
        
        # Filter data where temperature is not null
        valid_data = month_data[month_data[temp_col].notna()].copy()
        
        if len(valid_data) > 0:
            # Scatter plot
            ax.scatter(valid_data[temp_col],
                      valid_data['time_for_GOT'],
                      s=30,
                      alpha=0.5,
                      color=color,
                      edgecolors='black',
                      linewidth=0.3)
           
            # Calculate and plot regression line
            x_temp = valid_data[temp_col].values
            y_values = valid_data['time_for_GOT'].values
            
            valid_mask = ~np.isnan(x_temp) & ~np.isnan(y_values)
            if valid_mask.sum() > 1:
                slope, intercept, r_value, p_value, std_err = stats.linregress(x_temp[valid_mask], y_values[valid_mask])
               
                x_line = np.array([x_temp[valid_mask].min(), x_temp[valid_mask].max()])
                y_line = slope * x_line + intercept
               
                ax.plot(x_line, y_line,
                       color='red',
                       linewidth=2,
                       linestyle='--',
                       alpha=0.8)
        
        # Add R² to title if regression was calculated
        r2_text = ""
        if len(valid_data) > 0:
            x_temp = valid_data[temp_col].values
            y_values = valid_data['time_for_GOT'].values
            valid_mask = ~np.isnan(x_temp) & ~np.isnan(y_values)
            if valid_mask.sum() > 1:
                slope_temp, intercept_temp, r_value_temp, p_value_temp, std_err_temp = stats.linregress(x_temp[valid_mask], y_values[valid_mask])
                r2_text = f" | R²={r_value_temp**2:.3f}"
        
        # Calculate median time between sessions for this month
        month_gaps = month_data['next_sess_min'].dropna()
        median_gap_text = ""
        if len(month_gaps) > 0:
            median_gap = month_gaps.median()
            median_gap_text = f"\nMedian Gap: {median_gap:.1f} min"
        
        ax.set_xlabel(f'Temp {label} (°C)', fontsize=10, fontweight='bold')
        ax.set_ylabel('Time (min)', fontsize=10, fontweight='bold')
        ax.set_title(f'{month_name}\n{len(valid_data):,} sessions{r2_text}{median_gap_text}',
                    fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.tick_params(axis='both', labelsize=8)
        ax.set_ylim(0, 20)
        ax.set_yticks([0, 5, 10, 15, 20])
    
    fig.suptitle(f'10-Month Overview: Time for GOT vs Temperature {label} (6AM-11PM Sessions)',
                fontsize=18, fontweight='bold', y=0.998)
    
    consolidated_path = os.path.join(temp_plot_dir, f'consolidated_temp_{label}.png')
    plt.savefig(consolidated_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"✓ Saved consolidated view for Temperature {label}")

print("\nAll visualizations complete!")