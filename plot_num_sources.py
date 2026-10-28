import wandb
import json
from collections import defaultdict
import os
import scipy
import pandas as pd
import itertools
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.colors as mcolors


def lighten_color(color, amount=0.5):
    """
    Lighten a color by blending it with white.
    amount: 0.0 returns the original color, 1.0 returns white.
    """
    try:
        c = mcolors.to_rgb(color)
    except (ValueError, AttributeError):
        return color
    c = tuple(min(1, c_i + (1 - c_i) * amount) for c_i in c)
    return c


from tools import get_cached_runs


def get_runs(name, filters, force_refresh=False):
    return get_cached_runs(name, filters, force_refresh=force_refresh, timeout=29)


def plot_sources_by_acquisition(name, acquisitions=None, dir_name=''):
    """
    Plot 'sources 0 in train' and 'sources 1 in train' vs num_points, grouped by acquisition.
    Similar structure to plot_wga_by_acquisition.
    """

    all_rows = []

    # ------------------------------------------------
    # 1. Load dataframes + configs into a single table
    # ------------------------------------------------    

    #runs = get_runs(name, filters={"config.n_maj_sources": 4, "config.num_majority_points": 40000})
    #runs = get_runs(name, filters={"config.n_maj_sources": 4})
    if 'cam' not in name:
        runs = get_runs(name, filters={"config.n_maj_sources": 4})
    else:
        runs = get_runs(name, filters={})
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
        if acq == "n_largest_soft_rank":
            m_src = json_cfg.get("m_sources_size", {})
            m_val = m_src.get("value", None) if isinstance(m_src, dict) else m_src
            if m_val is not None:
                acq = f"n_largest_soft_rank_{int(m_val)}"

        # Each df contains multiple rows with "num points", "sources 0 in train", "sources 1 in train"
        if "num points" not in df.columns or "sources 0  in train" not in df.columns or "sources 1  in train" not in df.columns:
            continue
        for _, row in df.iterrows():
            all_rows.append({
                "acquisition": acq,
                "num_points": row["num points"],
                "sources 0  in train": row["sources 0  in train"],
                "sources 1  in train": row["sources 1  in train"]
            })

    # Convert into one DataFrame
    full_df = pd.DataFrame(all_rows)
    
    if full_df.empty:
        print("No data available for plotting.")
        return
    
    # ------------------------------------------------
    # 2. Group by acquisition type and num_points
    # ------------------------------------------------
    full_df["proportion_s0"] = full_df["sources 0  in train"] / full_df["num_points"]

    agg = (full_df
           .groupby(["acquisition", "num_points"])
           .agg(mean_prop=("proportion_s0", "mean"),
                std_prop=("proportion_s0", "std"))
           .reset_index())

    # ------------------------------------------------
    # 3. Plot with distinct colors
    # ------------------------------------------------
    fig, ax1 = plt.subplots(1, 1, figsize=(10, 7))
    
    if acquisitions is None:
        acquisitions = sorted(agg["acquisition"].unique())
    
    # determine common plotting cutoff
    max_per_acq = {}
    for acq in acquisitions:
        sub_max = agg.loc[agg["acquisition"] == acq, "num_points"]
        if sub_max.empty:
            max_per_acq[acq] = -1
        else:
            max_per_acq[acq] = int(sub_max.max())
    
    valid_maxes = [v for v in max_per_acq.values() if v >= 0]
    if not valid_maxes:
        print("No valid num_points ranges to plot.")
        return
    common_max = min(valid_maxes)

    # assign fixed colors for specific acquisition names
    reserved_colors = {
        "random": "red",
        "uniform_sources": "orange",
        "random_gdro": "black",
        "entropy": "hotpink",
        "entropy_per_source_soft_rank": "blue",
        "n_largest_soft_rank_1": "green",
        "n_largest_soft_rank_2": "limegreen",
        "bait": "yellow",
        "coreset": "magenta",
        "badge": "gray"
    }
    acq_name_map = {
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
        "uniform_sources": "Uniform Sources",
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

    # build final color map
    color_map = {}
    for acq in acquisitions:
        if acq in reserved_colors:
            color_map[acq] = reserved_colors[acq]

    other_acqs = [a for a in acquisitions if a not in color_map]
    n_other = len(other_acqs)
    if n_other > 0:
        if n_other <= 20:
            cmap = mpl.cm.get_cmap("tab20")
            palette = [cmap(i) for i in range(n_other)]
        else:
            cmap1 = mpl.cm.get_cmap("tab20")
            cmap2 = mpl.cm.get_cmap("tab20b")
            cmap3 = mpl.cm.get_cmap("tab20c")
            palette = ([cmap1(i) for i in range(20)] +
                       [cmap2(i) for i in range(20)] +
                       [cmap3(i) for i in range(20)])[:n_other]
        for acq, col in zip(other_acqs, palette):
            color_map[acq] = col

    # Plot proportion of environment 0
    for idx, acq in enumerate(acquisitions):
        sub = agg[(agg["acquisition"] == acq) & (agg["num_points"] <= common_max)].sort_values("num_points")

        x = sub["num_points"].to_numpy()
        y = sub["mean_prop"].to_numpy()
        std = sub["std_prop"].to_numpy()

        color = color_map.get(acq, None)
        label = acq_name_map.get(acq, acq)
        ax1.plot(x, y, marker="o", label=label, color=color)
        ax1.fill_between(x, y - std, y + std, alpha=0.2, color=color)

    ax1.set_xlabel("Total training size", fontsize=16)
    ax1.set_ylabel("Proportion environment 0", fontsize=16)
    ax1.set_title("Proportion of environment 0 vs Total training size (Mean ± Std)", fontsize=18)
    ax1.legend(title="Acquisition", loc='lower right', fontsize=14, title_fontsize=15)
    ax1.tick_params(axis='both', which='major', labelsize=13)
    ax1.grid(True)
    
    fig.tight_layout()
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)
        fig.canvas.draw()
        

    out_path = f"{dir_name}/sources_by_acquisition_{name}.png"
    fig.canvas.draw()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()
    #plt.close(fig)
dir_name='new_figs/sources'
acquisitions = ['entropy_per_source_soft_rank', 'n_largest_soft_rank_1', 'entropy', 'random', 'uniform_sources', 'random_gdro', 'coreset', 'badge', 'bait']


# Example usage:
plot_sources_by_acquisition('celeba_apr', acquisitions=acquisitions, dir_name=dir_name)
#plot_sources_by_acquisition('wb_results_jan', acquisitions=acquisitions,dir_name=dir_name)
#plot_sources_by_acquisition('celeba_results_jan2', acquisitions=acquisitions, dir_name=dir_name)

