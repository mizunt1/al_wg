import wandb
import json
from collections import defaultdict
import os
import scipy
import pandas as pd
import itertools
import matplotlib.pyplot as plt
import matplotlib as mpl
import json
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

from tools import get_cached_runs


def get_runs(name, filters, force_refresh=False):
    return get_cached_runs(name, filters, force_refresh=force_refresh, timeout=19)

def get_dataframe(name, acquisitions=None):
    """
    dataframes: list of pd.DataFrames
    config_files: list of paths to json configs
    Returns: tuple of (raw_df, aggregated_df)
    """

    all_rows = []

    # ------------------------------------------------
    # 1. Load dataframes + configs into a single table
    # ------------------------------------------------    
    if 'invest' in name:
        runs = get_runs(name, filters={"config.n_maj_sources":3})
    else:
        runs = get_runs(name, filters={})
    
    run_id = 0
    for run_ in runs:
        if isinstance(run_, dict):
            df = run_["history"]
            json_cfg = json.loads(run_["json_config"])
        else:
            df = run_.history()
            json_cfg = json.loads(run_.json_config)
        
        acq = json_cfg.get("acquisition", None)
        if acq is None:
            continue  # skip if no acquisition type
        acq = acq['value']
        # Split n_largest_soft_rank by m_sources_size
        if acq == "n_largest_soft_rank":
            m_src = json_cfg.get("m_sources_size", {})
            m_val = m_src.get("value", None) if isinstance(m_src, dict) else m_src
            if m_val is not None:
                acq = f"n_largest_soft_rank_{int(m_val)}"

        # Filter by acquisitions if provided
        if acquisitions is not None and acq not in acquisitions:
            continue
        
        # Each df contains multiple rows with "num points" and "wga test"
        if "num points" not in df.columns or "wga test" not in df.columns:
            continue

        for _, row in df.iterrows():
            all_rows.append({
                "acquisition": acq,
                "num_points": row["num points"],
                "wga test": row["wga test"],
                "run_id": run_id
            })
        
        run_id += 1

    # Convert into one DataFrame
    full_df = pd.DataFrame(all_rows)
    
    # ------------------------------------------------
    # 2. Group by acquisition type and num_points
    # ------------------------------------------------
    agg = (full_df
           .groupby(["acquisition", "num_points"])
           .agg(mean_wga=("wga test", "mean"),
                std_wga=("wga test", "std"))
           .reset_index())
    
    return full_df, agg


def interpolate_num_points(acq_df, threshold):
    """
    Interpolate the num_points needed to reach a threshold using linear interpolation.
    
    Parameters:
    -----------
    acq_df : pd.DataFrame
        DataFrame with columns 'num_points' and 'mean_wga', sorted by num_points
    threshold : float
        The threshold value to reach
    
    Returns:
    --------
    float or None : Interpolated num_points, or None if threshold not reachable
    """
    # Find first row where mean_wga >= threshold
    matching = acq_df[acq_df['mean_wga'] >= threshold]
    
    if matching.empty:
        return None  # Threshold not reached
    
    first_idx = matching.index[0]
    
    # If this is the first row, no interpolation needed
    if first_idx == acq_df.index[0]:
        return float(acq_df.loc[first_idx, 'num_points'])
    
    # Get the row just before
    prev_idx = acq_df.index[acq_df.index.get_loc(first_idx) - 1]
    
    # Linear interpolation between prev_row and current row
    prev_points = acq_df.loc[prev_idx, 'num_points']
    prev_wga = acq_df.loc[prev_idx, 'mean_wga']
    curr_points = acq_df.loc[first_idx, 'num_points']
    curr_wga = acq_df.loc[first_idx, 'mean_wga']
    
    # Interpolate
    if curr_wga == prev_wga:
        # Avoid division by zero
        interpolated_points = curr_points
    else:
        t = (threshold - prev_wga) / (curr_wga - prev_wga)
        interpolated_points = prev_points + t * (curr_points - prev_points)
    
    return interpolated_points


def df_to_latex_table(df, df_raw, thresholds=[60, 70, 80], acquisitions_map=None, acquisitions_order=None):
    """
    Convert a dataframe with columns [acquisition, num_points, mean_wga, std_wga] 
    into a LaTeX table showing num_points needed to reach each threshold with standard deviations.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Aggregated dataframe with columns: 'acquisition', 'num_points', 'mean_wga', 'std_wga'
    df_raw : pd.DataFrame
        Raw dataframe with all individual runs (columns: 'acquisition', 'num_points', 'wga test', 'run_id')
    thresholds : list
        List of mean_wga thresholds to report (default: [60, 70, 80])
    acquisitions_map : dict, optional
        Dictionary mapping acquisition names to display names in the table
    acquisitions_order : list, optional
        List specifying the order of acquisitions in the table. If not provided, acquisitions are sorted alphabetically.
    
    Returns:
    --------
    str : LaTeX table code
    """
    
    if acquisitions_map is None:
        acquisitions_map = {}
    
    # Validate dataframe
    print(f"DataFrame shape: {df.shape}")
    print(f"DataFrame columns: {df.columns.tolist()}")
    print(f"DataFrame head:\n{df.head()}")
    
    if df.empty:
        print("ERROR: DataFrame is empty!")
        return ""
    
    if 'mean_wga' not in df.columns:
        print(f"ERROR: 'mean_wga' column not found. Available columns: {df.columns.tolist()}")
        return ""
    
    # Get unique acquisitions
    available_acquisitions = set(df['acquisition'].unique())
    print(f"Acquisitions found in dataframe: {available_acquisitions}")
    print(f"Acquisitions order requested: {acquisitions_order}")
    print(f"Acquisitions map: {acquisitions_map}")
    
    # Determine order: use acquisitions_order if provided, otherwise sort alphabetically
    if acquisitions_order is not None:
        # Filter to only acquisitions that exist in the dataframe
        acquisitions = [acq for acq in acquisitions_order if acq in available_acquisitions]
    else:
        acquisitions = sorted(available_acquisitions)
    
    print(f"Final acquisition order for table: {acquisitions}")
    
    # For each acquisition, find the minimum num_points to reach each threshold
    table_data = []
    for acq in acquisitions:
        acq_df = df[df['acquisition'] == acq].sort_values('num_points')
        acq_raw_df = df_raw[df_raw['acquisition'] == acq]
        
        print(f"\n{acq}: {len(acq_df)} aggregated rows")
        print(f"  num_points range: {acq_df['num_points'].min()} - {acq_df['num_points'].max()}")
        print(f"  mean_wga range: {acq_df['mean_wga'].min():.2f} - {acq_df['mean_wga'].max():.2f}")
        
        # Apply acquisition name mapping for display (keep original if not in map)
        display_name = acquisitions_map.get(acq, acq)
        print(f"  Display name: {acq} -> {display_name}")
        row = {'Acquisition': display_name}
        
        for threshold in thresholds:
            # Convert threshold to percentage (multiply by 100)
            threshold_pct = int(threshold * 100)
            
            # Find first row where mean_wga >= threshold using interpolation
            matching = acq_df[acq_df['mean_wga'] >= threshold]
            if not matching.empty:
                # Use interpolation to get more precise num_points
                interpolated_points = interpolate_num_points(acq_df, threshold)
                
                # Calculate standard deviation across runs using linear interpolation
                std_points = calculate_std_num_points_for_threshold(acq_raw_df, threshold, acq_df)
                
                if std_points is not None:
                    row[f'{threshold_pct}%'] = f"{interpolated_points:.0f} ± {std_points:.0f}"
                    print(f"    Threshold {threshold_pct}%: {interpolated_points:.0f} ± {std_points:.0f} points")
                else:
                    row[f'{threshold_pct}%'] = f"{interpolated_points:.0f}"
                    print(f"    Threshold {threshold_pct}%: {interpolated_points:.0f} points")
            else:
                row[f'{threshold_pct}%'] = '—'  # em dash for not reached
                print(f"    Threshold {threshold_pct}%: not reached")
        
        table_data.append(row)
    
    # Build LaTeX table
    latex_lines = []
    
    # Create column specification: l for acquisition, c for each threshold
    col_spec = 'l' + 'c' * len(thresholds)
    latex_lines.append(r'\begin{tabular}{' + col_spec + '}')
    latex_lines.append(r'\toprule')
    
    # Multicolumn header for WGA thresholds
    latex_lines.append(r'&\multicolumn{' + str(len(thresholds)) + r'}{c}{Worst Group Accuracy} \\')
    
    # Column headers (Acquisition + thresholds)
    header = 'Acquisition'
    for threshold in thresholds:
        threshold_pct = int(threshold * 100)
        header += f' & {threshold_pct}\\%'
    header += r' \\'
    latex_lines.append(header)
    latex_lines.append(r'\midrule')
    
    # Data rows
    for row in table_data:
        line = row['Acquisition']
        for threshold in thresholds:
            threshold_pct = int(threshold * 100)
            value = row[f'{threshold_pct}%']
            line += f" & {value}"
        line += r' \\'
        latex_lines.append(line)
    
    latex_lines.append(r'\bottomrule')
    latex_lines.append(r'\end{tabular}')
    
    return '\n'.join(latex_lines)


def calculate_std_num_points_for_threshold(acq_raw_df, threshold, acq_agg_df):
    """
    Calculate standard deviation of num_points needed to reach threshold using linear interpolation.
    
    For each run, we interpolate between discrete batch points to find the exact num_points
    needed to reach the threshold, then compute std across runs.
    
    Parameters:
    -----------
    acq_raw_df : pd.DataFrame
        Raw dataframe for a single acquisition with all runs (columns: acquisition, num_points, wga test, run_id)
    threshold : float
        The threshold value to reach
    acq_agg_df : pd.DataFrame
        Aggregated dataframe sorted by num_points (for reference)
    
    Returns:
    --------
    float or None : Standard deviation of interpolated num_points across runs
    """
    
    interpolated_points_list = []
    
    # For each run, find the interpolated num_points to reach the threshold
    for run_id, run_group in acq_raw_df.groupby('run_id'):
        # Sort by num_points for this run
        run_sorted = run_group.sort_values('num_points').reset_index(drop=True)
        
        # Check if threshold is reached
        if run_sorted['wga test'].max() < threshold:
            # Threshold not reached in this run, skip
            continue
        
        # Find first point where wga test >= threshold
        matching = run_sorted[run_sorted['wga test'] >= threshold]
        if matching.empty:
            continue
        
        first_idx = matching.index[0]
        
        if first_idx == 0:
            # Threshold reached at first point
            interpolated = float(run_sorted.loc[0, 'num_points'])
        else:
            # Interpolate between previous point and current point
            prev_points = run_sorted.loc[first_idx - 1, 'num_points']
            prev_wga = run_sorted.loc[first_idx - 1, 'wga test']
            curr_points = run_sorted.loc[first_idx, 'num_points']
            curr_wga = run_sorted.loc[first_idx, 'wga test']
            
            # Linear interpolation
            if curr_wga == prev_wga:
                interpolated = curr_points
            else:
                t = (threshold - prev_wga) / (curr_wga - prev_wga)
                interpolated = prev_points + t * (curr_points - prev_points)
        
        interpolated_points_list.append(interpolated)
    
    if len(interpolated_points_list) < 2:
        return None
    
    return float(pd.Series(interpolated_points_list).std())


acquisitions = ['entropy_per_source_soft_rank', 'n_largest_soft_rank_1', 'uniform_sources', 'entropy', 'bait', 'coreset','badge', 'random', 'random_gdro']
acquisitions_map = {
        "n_largest_soft_rank_1": "Top1-SoftRank",
        "n_largest_soft_rank_2": "Top2-SoftRank",
        "entropy_per_source_soft_rank": "SoftMax-SoftRank",
        "uniform_sources": "Uniform Sources",
        "random_gdro": "Random g-DRO",
        "entropy_per_point_soft_rank": "SoftRank",
        "entropy": "Entropy top k",
        "mi": "Mutual Information",
        "entropy_per_point_power": "Power",
        "entropy_per_point_soft_max": "SoftMax",
        "entropy_per_group_soft_rank": "SoftRank",
        "n_largest_soft_rank_1": "Top1-SoftRank",
        "n_largest_soft_rank_2": "Top2-SoftRank",
        "entropy_per_source_soft_rank": "SoftMax-SoftRank",
        "uniform_sources": " Uniform Sources",
        "random_gdro": "Random g-DRO",
        "entropy_per_source_soft_max": "SoftMax-SoftMax",
        "entropy_source_power": "SoftMax-Power",
        "n_largest_power": "TopN-Power",
        "n_largest_soft_max": "TopN-SoftMax",
        "random": "Random",
        "badge": "BADGE",
        "coreset": "Core-set",
        "bait": "BAIT"
    }

def pull_res_print_table(wb_name, thresholds=[0.60, 0.70, 0.80], acquisitions=acquisitions, acquisitions_map=acquisitions_map, dir_name=''):
    df_raw, df_agg = get_dataframe(wb_name, acquisitions=acquisitions)
    latex_table = df_to_latex_table(df_agg, df_raw, thresholds=thresholds, acquisitions_map=acquisitions_map, acquisitions_order=acquisitions)
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)

    out_path = os.path.join(dir_name, f"{wb_name}.tex")
    with open(out_path, 'w') as f:
        f.write(latex_table)
    print(f"Saved table to {out_path}")
dir_name = 'tables'
#cmnist
#pull_res_print_table('cmnist_dino_jan2', thresholds=[0.6, 0.7, 0.8], acquisitions=acquisitions, acquisitions_map=acquisitions_map, dir_name=dir_name)
#wb
pull_res_print_table('wb_results_jan', thresholds=[0.6, 0.7, 0.8], acquisitions=acquisitions, acquisitions_map=acquisitions_map, dir_name=dir_name)
pull_res_print_table('cam_results_jan', thresholds=[0.7, 0.8, 0.9], acquisitions=acquisitions, acquisitions_map=acquisitions_map,dir_name=dir_name)
