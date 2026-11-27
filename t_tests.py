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
    #if 'invest' in name:
    runs = get_runs(name, filters={"config.n_maj_sources":4})
    #else:
    #    runs = get_runs(name, filters={})
    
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
        
        # Get seed from config
        seed = json_cfg.get("seed", None)
        if seed is not None:
            seed = seed['value']
        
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
                "run_id": run_id,
                "seed": seed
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



def paired_t_test(df_raw, acq1, acq2):
    """
    Perform a one-sided paired t-test between two acquisition methods.
    
    Args:
        df_raw: Raw dataframe with columns ['acquisition', 'num_points', 'wga test', 'seed', 'run_id']
        acq1: First acquisition method name
        acq2: Second acquisition method name
    
    Returns:
        dict with keys: 'statistic', 'pvalue', 'n_pairs', 'mean_diff', 'acq1_better'
    """
    from scipy import stats
    
    # Filter data for each acquisition method
    acq1_data = df_raw[df_raw['acquisition'] == acq1].copy()
    acq2_data = df_raw[df_raw['acquisition'] == acq2].copy()
    
    if acq1_data.empty or acq2_data.empty:
        return {
            'statistic': None, 
            'pvalue': None, 
            'n_pairs': 0, 
            'mean_diff': None,
            'acq1_better': None,
            'error': f"No data found for {acq1} or {acq2}"
        }
    
    # Create pairs based on seed and num_points
    acq1_values = []
    acq2_values = []
    
    # Get all unique combinations of seed and num_points for acq1
    acq1_pairs = acq1_data[['seed', 'num_points']].drop_duplicates()
    
    for _, row in acq1_pairs.iterrows():
        seed = row['seed']
        num_points = row['num_points']
        
        # Find corresponding data point in acq2 with same seed and num_points
        acq1_match = acq1_data[(acq1_data['seed'] == seed) & 
                               (acq1_data['num_points'] == num_points)]
        acq2_match = acq2_data[(acq2_data['seed'] == seed) & 
                               (acq2_data['num_points'] == num_points)]
        
        # Only include if both acquisitions have data for this seed/num_points combination
        if not acq1_match.empty and not acq2_match.empty:
            # Take the first match (should be unique anyway)
            acq1_values.append(acq1_match['wga test'].iloc[0])
            acq2_values.append(acq2_match['wga test'].iloc[0])
    
    if len(acq1_values) == 0:
        return {
            'statistic': None, 
            'pvalue': None, 
            'n_pairs': 0, 
            'mean_diff': None,
            'acq1_better': None,
            'error': f"No common seed/num_points pairs between {acq1} and {acq2}"
        }
    
    # Convert to numpy arrays
    acq1_values = pd.Series(acq1_values)
    acq2_values = pd.Series(acq2_values)
    
    # Calculate differences (acq1 - acq2)
    differences = acq1_values - acq2_values
    mean_diff = differences.mean()
    
    # Perform one-sided paired t-test
    # H0: mean difference <= 0 (acq1 is not better than acq2)
    # H1: mean difference > 0 (acq1 is better than acq2)
    statistic, pvalue_two_sided = stats.ttest_rel(acq1_values, acq2_values)
    
    # Convert to one-sided p-value
    if statistic > 0:
        pvalue_one_sided = pvalue_two_sided / 2  # acq1 > acq2
        acq1_better = True
    else:
        pvalue_one_sided = 1 - (pvalue_two_sided / 2)  # acq1 < acq2
        acq1_better = False
    
    return {
        'statistic': statistic,
        'pvalue': pvalue_one_sided,
        'n_pairs': len(acq1_values),
        'mean_diff': mean_diff,
        'acq1_better': acq1_better,
    }



acquisitions = ['n_largest_soft_rank', 'uniform_sources']
df_raw, df_agg = get_dataframe('celeba_apr', acquisitions=acquisitions)
#df_raw, df_agg = get_dataframe('cmnist_dino_jan2', acquisitions=acquisitions)
result = paired_t_test(df_raw, 'n_largest_soft_rank', 'uniform_sources')
print(f"P-value: {result['pvalue']:.4f}, Mean diff: {result['mean_diff']:.4f} acq1 better: {result['acq1_better']}" )
