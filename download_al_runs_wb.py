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
import pickle
import hashlib
from datetime import datetime


CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache", "wandb_runs")
CACHE_VERSION = "v1"


def _cache_path(name, filters):
    payload = json.dumps({"name": name, "filters": filters, "version": CACHE_VERSION}, sort_keys=True)
    cache_key = hashlib.md5(payload.encode("utf-8")).hexdigest()
    return os.path.join(CACHE_DIR, f"{cache_key}.pkl")


def get_runs(name, filters, force_refresh=False):
    cache_path = _cache_path(name, filters)
    if not force_refresh and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    if force_refresh and os.path.exists(cache_path):
        try:
            os.remove(cache_path)
        except Exception:
            pass

    api = wandb.Api(timeout=50)
    runs = []
    for run_ in api.runs(name, filters=filters):
        runs.append({
            "history": run_.history(),
            "json_config": run_.json_config,
        })

    os.makedirs(CACHE_DIR, exist_ok=True)
    try:
        with open(cache_path, "wb") as f:
            pickle.dump(runs, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass

    return runs


def _write_plot_metadata(plot_paths, wandb_project, metadata_path=None):
    """Write a small metadata text file for generated plot(s)."""
    if isinstance(plot_paths, str):
        plot_paths = [plot_paths]

    if metadata_path is None:
        first_plot = plot_paths[0] if plot_paths else "plot"
        base, _ = os.path.splitext(first_plot)
        metadata_path = f"{base}_metadata.txt"

    metadata_dir = os.path.dirname(metadata_path)
    if metadata_dir:
        os.makedirs(metadata_dir, exist_ok=True)

    script_name = os.path.basename(__file__)
    created_at = datetime.now().isoformat(timespec="seconds")
    lines = [
        f"created_at: {created_at}",
        f"wandb_project: {wandb_project}",
        f"script_name: {script_name}",
        "plot_paths:",
    ]
    lines.extend(f"  - {path}" for path in plot_paths)

    with open(metadata_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return metadata_path

def plot_wga_by_acquisition(name, acquisitions=None, dir_name='', fig_name_prefix='', show_error_bars=True, metadata_path=None):
    """
    dataframes: list of pd.DataFrames
    config_files: list of paths to json configs
    """

    all_rows = []

    # ------------------------------------------------
    # 1. Load dataframes + configs into a single table
    # ------------------------------------------------    
    if 'cam' not in name:
        runs = get_runs(name, filters={"config.n_maj_sources":3})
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
        # Split n_largest_soft_rank by m_sources_size
        if acq == "n_largest_soft_rank":
            m_src = json_cfg.get("m_sources_size", {})
            m_val = m_src.get("value", None) if isinstance(m_src, dict) else m_src
            if m_val is not None:
                acq = f"n_largest_soft_rank_{int(m_val)}"
        # Each df contains multiple rows with "num points" and "wga test"
        if "num points" not in df.columns or "wga test" not in df.columns:
            continue

        for _, row in df.iterrows():
            all_rows.append({
                "acquisition": acq,
                "num_points": row["num points"],
                "wga test": row["wga test"]
            })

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

    # ------------------------------------------------
    # 3. Plot with distinct colors (tab20 supports up to 20 colors)
    # ------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 7))
    if acquisitions is None:
        acquisitions = sorted(agg["acquisition"].unique())
    n_acq = len(acquisitions)

    # determine common plotting cutoff: compute max num_points per acquisition, then take min of those maxima
    max_per_acq = {}
    for acq in acquisitions:
        sub_max = agg.loc[agg["acquisition"] == acq, "num_points"]
        if sub_max.empty:
            max_per_acq[acq] = -1
        else:
            max_per_acq[acq] = int(sub_max.max())
    # only consider acquisitions that have data (max >= 0)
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
        "entropy": "brown",
        "entropy_per_source_soft_rank": "blue",
        "n_largest_soft_rank_1": "green",
        "n_largest_soft_rank_2": "limegreen",
        "bait": "yellow",
        "coreset": "magenta",
        "badge": "gray"
    }
    acq_name_map = {
        "n_largest_soft_rank_1": "Top1-SoftRank (ours)",
        "n_largest_soft_rank_2": "Top2-SoftRank (ours)",
        "n_largest_soft_rank_3": "Top3-SoftRank (ours)",
        "m_largest_sources_soft_rank":  "Top1-SoftRank (ours)",
        "entropy_per_source_soft_rank": "SoftMax-SoftRank (ours)",
        "random_gdro": "Random g-DRO",
        "entropy_per_point_soft_rank": "SoftRank (ours)",
        "entropy": "Entropy top k",
        "mi": "Mutual Information",
        "entropy_per_point_power": "Power (ours)",
        "entropy_per_point_soft_max": "SoftMax (ours)",
        "entropy_per_group_soft_rank": "SoftRank (ours)",
        "entropy_per_source_soft_rank": "SoftMax-SoftRank (ours)",
        "uniform_sources": "Uniform Sources",
        "random_gdro": "Random g-DRO",
        "entropy_per_source_soft_max": "SoftMax-SoftMax (ours)",
        "entropy_source_power": "SoftMax-Power (ours)",
        "n_largest_power": "Top1-Power (ours)",
        "n_largest_soft_max": "Top1-SoftMax (ours)",
        "random": "Random",
        "badge": "BADGE",
        "coreset": "Core-set",
        "bait": "BAIT"
    }


    # map acquisition names for legend display


    # build final color map: reserved names get fixed colors; others get distinct hues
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

    # patterns that should be dashed when present in acquisition name
    dashed_patterns = ("uniform_sources", "n_largest_soft_rank", "entropy_per_source", "entropy_source")

    # markers: circle for "(ours)" methods, fixed shapes for baselines
    reserved_markers = {
        "random": "s",
        "uniform_sources": "^",
        "random_gdro": "D",
        "entropy": "p",
        "mi": "h",
        "badge": "*",
        "coreset": "v",
        "bait": "P",
    }
    marker_map = {}
    for acq in acquisitions:
        display_name = acq_name_map.get(acq, acq)
        if "(ours)" in display_name:
            marker_map[acq] = "o"
        else:
            marker_map[acq] = reserved_markers.get(acq, "X")

    for idx, acq in enumerate(acquisitions):
        # sub = agg[agg["acquisition"] == acq].sort_values("num_points")
        # restrict to the common range so all acquisitions plot to the same x (<= common_max)
        sub = agg[(agg["acquisition"] == acq) & (agg["num_points"] <= common_max)].sort_values("num_points")

        x = sub["num_points"].to_numpy()
        y = sub["mean_wga"].to_numpy()
        std = sub["std_wga"].to_numpy()

        color = color_map.get(acq, None)
        label = acq_name_map.get(acq, acq)
        linestyle = "--" if any(p in acq for p in dashed_patterns) else "-"
        marker = marker_map.get(acq, "o")
        ax.plot(x, y, marker=marker, label=label, color=color, linestyle=linestyle)
        if show_error_bars and len(std) == len(y):
            ax.fill_between(x, y - std, y + std, alpha=0.2, color=color)

    ax.set_xlabel("Num Points", fontsize=16)
    if 'cam' in name:
        ax.set_ylabel("WSA Test", fontsize=16)
        #ax.set_title("WSA Test vs Num Points (Mean ± Std Across Experiments), Grouped by Acquisition Type", fontsize=18)
    else:
        ax.set_ylabel("WGA Test", fontsize=16)
        #ax.set_title("WGA Test vs Num Points (Mean ± Std Across Experiments), Grouped by Acquisition Type", fontsize=18)
    ax.legend(title="Acquisition", loc='lower right', fontsize=14, title_fontsize=15)
    ax.tick_params(axis='both', which='major', labelsize=13)
    ax.grid(True)
    fig.tight_layout()
    
    out_path = f"{dir_name}/{fig_name_prefix}_wga_by_acquisition_{name}.png"
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)
        fig.canvas.draw()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    _write_plot_metadata(out_path, name, metadata_path=metadata_path)
    #plt.show()
    #plt.close(fig)

def plot_test_acc_range_by_num_points(name, dir_name='',
                                      acquisitions=None, show_error_bars=True, metadata_path=None):
    """
    Plot the range (max - min) of test accuracy columns across num_points.#
    
    For each run, find all columns ending with 'test acc', compute the range
    of values across those columns for each num_points, then aggregate and plot.
    """
    
    all_rows = []
    
    # ------------------------------------------------
    # 1. Load dataframes + configs into a single table
    # ------------------------------------------------
    if 'cam' not in name:
        runs = get_runs(name, filters={"config.n_maj_sources":3})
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
            continue
        acq = acq['value']
        # Split n_largest_soft_rank by m_sources_size
        if acq == "n_largest_soft_rank":
            m_src = json_cfg.get("m_sources_size", {})
            m_val = m_src.get("value", None) if isinstance(m_src, dict) else m_src
            if m_val is not None:
                acq = f"n_largest_soft_rank_{int(m_val)}"
        # Find all columns ending with 'test acc'
        test_acc_cols = [col for col in df.columns if col.endswith('test')]
        test_acc_cols = [col for col in test_acc_cols if 'wga' not in col]
        test_acc_cols = [col for col in test_acc_cols if 'ent' not in col]
        if not test_acc_cols or "num points" not in df.columns:
            continue
        
        # For each row, compute range across test acc columns
        for _, row in df.iterrows():
            num_points = row["num points"]
            test_acc_values = [row[col] for col in test_acc_cols if pd.notna(row[col])]
            
            if test_acc_values:
                acc_range = max(test_acc_values) - min(test_acc_values)
                all_rows.append({
                    "acquisition": acq,
                    "num_points": num_points,
                    "test_acc_range": acc_range
                })
    
    # Convert into one DataFrame
    full_df = pd.DataFrame(all_rows)
    if full_df.empty:
        print("No data collected (empty dataframe).")
        return
    
    # ------------------------------------------------
    # 2. Group by acquisition type and num_points, compute mean range
    # ------------------------------------------------
    agg = (full_df
           .groupby(["acquisition", "num_points"])
           .agg(mean_range=("test_acc_range", "mean"),
                std_range=("test_acc_range", "std"))
           .reset_index())
    
    # ------------------------------------------------
    # 3. Plot with distinct colors (tab20 supports up to 20 colors)
    # ------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 7))
    if acquisitions is None:
        acquisitions = sorted(agg["acquisition"].unique())
    n_acq = len(acquisitions)
    max_per_acq = {}
    for acq in acquisitions:
        sub_max = agg.loc[agg["acquisition"] == acq, "num_points"]
        if sub_max.empty:
            max_per_acq[acq] = -1
        else:
            max_per_acq[acq] = int(sub_max.max())
    # only consider acquisitions that have data (max >= 0)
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
        "entropy": "brown",
        "entropy_per_source_soft_rank": "blue",
        "n_largest_soft_rank_1": "green",
        "n_largest_soft_rank_2": "limegreen",
        "bait": "yellow",
        "coreset": "magenta",
        "badge": "gray"
    }

    # map acquisition names for legend display
    acq_name_map = {
        "n_largest_soft_rank_1": "Top1-SoftRank (ours)",
        "n_largest_soft_rank_2": "Top2-SoftRank (ours)",
        "n_largest_soft_rank_3": "Top3-SoftRank (ours)",
        "entropy_per_source_soft_rank": "SoftMax-SoftRank (ours)",
        "uniform_sources": "Uniform Sources",
        "random_gdro": "Random g-DRO",
        "entropy_per_point_soft_rank": "SoftRank (ours)",
        "entropy": "Entropy top k",
        "mi": "Mutual Information",
        "entropy_per_point_power": "Power",
        "entropy_per_point_soft_max": "SoftMax",
        "entropy_per_group_soft_rank": "SoftRank",
        "n_largest_soft_rank_1": "Top1-SoftRank (ours)",
        "n_largest_soft_rank_2": "Top2-SoftRank (ours)",
        "entropy_per_source_soft_rank": "SoftMax-SoftRank (ours)",
        "random_gdro": "Random g-DRO",
        "entropy_per_source_soft_max": "SoftMax-SoftMax (ours)",
        "entropy_source_power": "SoftMax-Power (ours)",
        "n_largest_power": "Top1-Power (ours)",
        "n_largest_soft_max": "Top1-SoftMax (ours)",
        "random": "Random",
        "badge": "BADGE",
        "coreset": "Core-set",
        "bait": "BAIT"
    }

    # build final color map: reserved names get fixed colors; others get distinct hues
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

    # markers: circle for "(ours)" methods, fixed shapes for baselines
    reserved_markers = {
        "random": "s",
        "uniform_sources": "^",
        "random_gdro": "D",
        "entropy": "p",
        "mi": "h",
        "badge": "*",
        "coreset": "v",
        "bait": "P",
    }
    marker_map_range = {}
    for acq in acquisitions:
        display_name = acq_name_map.get(acq, acq)
        if "(ours)" in display_name:
            marker_map_range[acq] = "o"
        else:
            marker_map_range[acq] = reserved_markers.get(acq, "X")

    for idx, acq in enumerate(acquisitions):
        # sub = agg[agg["acquisition"] == acq].sort_values("num_points")
        # restrict to the common range so all acquisitions plot to the same x (<= common_max)
        sub = agg[(agg["acquisition"] == acq) & (agg["num_points"] <= common_max)].sort_values("num_points")

        x = sub["num_points"].to_numpy()
        y = sub["mean_range"].to_numpy()
        std = sub["std_range"].to_numpy()

        color = color_map.get(acq, None)
        label = acq_name_map.get(acq, acq)
        linestyle = "--" if any(p in acq for p in ("uniform_sources", "n_largest_soft_rank", "entropy_per_source", "entropy_source")) else "-"
        marker = marker_map_range.get(acq, "o")
        ax.plot(x, y, marker=marker, label=label, color=color, linestyle=linestyle)
        if show_error_bars and len(std) == len(y):
            ax.fill_between(x, y - std, y + std, alpha=0.2, color=color)
        
    ax.set_xlabel("Num Points", fontsize=16)
    if 'cam' in name:
        ax.set_ylabel("Range of WSA ", fontsize=16)
        #ax.set_title("Range of WSA vs Num Points (Mean ± Std)", fontsize=18)
    else:
        ax.set_ylabel("Range of WGA ", fontsize=16)
        #ax.set_title("Range of WGA vs Num Points (Mean ± Std)", fontsize=18)
    
    ax.legend(title="Acquisition", bbox_to_anchor=(1.05, 1), loc='upper right', fontsize=14, title_fontsize=15)  # Changed to upper right
    ax.tick_params(axis='both', which='major', labelsize=13)
    ax.grid(True)
    fig.tight_layout()
    
    out_path = f"{dir_name}/test_acc_range_{name}.png"
    fig.canvas.draw()
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)
        fig.canvas.draw()

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    _write_plot_metadata(out_path, name, metadata_path=metadata_path)
    #plt.show()
    #plt.close(fig)



acquisitions_main = ['entropy_per_source_soft_rank', 'n_largest_soft_rank_1', 'entropy', 'random', 'uniform_sources', 'random_gdro', 'coreset', 'badge', 'bait']
# main figure for each dataset that will go in the main text
acquisitions_per_point = ['entropy_per_point_soft_rank', 'entropy_per_point_power', 'entropy_per_point_soft_max', 'entropy', 'mi',  'n_largest_soft_rank_1', 'entropy_per_source_soft_rank']
# Kirsch et al and other per point scoring methods, appendix
acquisitions_per_source = ['entropy_per_source_soft_rank', 'n_largest_soft_rank_1', 'entropy_per_source_soft_max', 'n_largest_soft_max', 'entropy_source_power', 'n_largest_power', 'uniform_sources']
# changes the different source cognisant acquisition methods, appendix
acquisitions_n1_n2 = ['n_largest_soft_rank_1','n_largest_soft_rank_2', 'uniform_sources', 'entropy', 'random']

dir_names = 'new_figs_oct'
acquisitions = acquisitions_per_source
#acquisitions_list = [acquisitions_n1_n2_n3]
acquisitions_list = [acquisitions_main, acquisitions_per_point, acquisitions_per_source, acquisitions_n1_n2]

names = ['main', 'per_point', 'per_source', 'n1_n2']

#plot_test_acc_range_by_num_points('cam_results_jan', acquisitions=acqs)
for acqs, name_prefix in zip(acquisitions_list, names):
    plot_wga_by_acquisition('wb_results_jan', acquisitions=acqs,
                            dir_name=f"{dir_names}/{name_prefix}",
                            fig_name_prefix=name_prefix)
    if name_prefix == 'main':
        plot_test_acc_range_by_num_points('wb_results_jan', dir_name=f"{dir_names}/{name_prefix}",
                                          acquisitions=acqs)

    #cmnist
    plot_wga_by_acquisition('cmnist_dino_jan2', acquisitions=acqs,
                            dir_name=f"{dir_names}/{name_prefix}",
                            fig_name_prefix=name_prefix)
    if name_prefix == 'main':
        plot_test_acc_range_by_num_points('cmnist_dino_jan2',
                                          dir_name=f"{dir_names}/{name_prefix}",
                                          acquisitions=acqs)
    
    #camelyon
    plot_wga_by_acquisition('cam_results_jan', acquisitions=acqs,
                            dir_name=f"{dir_names}/{name_prefix}",
                            fig_name_prefix=name_prefix)
    if name_prefix == 'main':
        plot_test_acc_range_by_num_points('cam_results_jan',
                                          dir_name=f"{dir_names}/{name_prefix}",
                                          acquisitions=acqs)
    #celeba
    plot_wga_by_acquisition('celeba_apr',
                            acquisitions=acqs,
                            dir_name=f"{dir_names}/{name_prefix}",
                            fig_name_prefix=name_prefix)
    if name_prefix == 'main':
        plot_test_acc_range_by_num_points('celeba_apr',
                                          dir_name=f"{dir_names}/{name_prefix}",
                                          acquisitions=acqs)

#plotting more methods
