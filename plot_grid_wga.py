"""
This script generates a grid of plots showing wga 
"""
import wandb
import json
import os
import pickle
import hashlib
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['text.usetex'] = True


CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache", "wandb_runs")
CACHE_VERSION = "v1"


def _cache_path(name, filters):
    payload = json.dumps({"name": name, "filters": filters, "version": CACHE_VERSION}, sort_keys=True)
    cache_key = hashlib.md5(payload.encode("utf-8")).hexdigest()
    return os.path.join(CACHE_DIR, f"{cache_key}.pkl")


def get_runs(name, filters, force_refresh=False):
    """Fetch runs from W&B with a disk cache.

    Args:
        name: project name passed to `wandb.Api().runs`.
        filters: filters dict for the API.
        force_refresh: if True, bypass and refresh the cache.

    Returns:
        A list of dicts with keys `history` (DataFrame) and `json_config` (str).
    """
    cache_path = _cache_path(name, filters)
    if not force_refresh and os.path.exists(cache_path):
        print(f"[plot_grid_wga] cache hit: {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    if force_refresh and os.path.exists(cache_path):
        try:
            os.remove(cache_path)
        except Exception:
            pass

    print(f"[plot_grid_wga] fetching runs from W&B for '{name}' (filters={filters})...")
    api = wandb.Api(timeout=100)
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
        print(f"[plot_grid_wga] cached {len(runs)} runs -> {cache_path}")
    except Exception as e:
        print(f"[plot_grid_wga] warning: failed to write cache: {e}")

    return runs


def _write_plot_metadata(plot_path, wandb_project, metadata_path=None):
    """Write a companion text file with plot metadata."""
    if metadata_path is None:
        base, _ = os.path.splitext(plot_path)
        metadata_path = f"{base}_metadata.txt"

    metadata_dir = os.path.dirname(metadata_path)
    if metadata_dir:
        os.makedirs(metadata_dir, exist_ok=True)

    created_at = datetime.now().isoformat(timespec="seconds")
    script_name = os.path.basename(__file__)
    lines = [
        f"created_at: {created_at}",
        f"wandb_project: {wandb_project}",
        f"script_name: {script_name}",
        f"plot_path: {plot_path}",
    ]

    with open(metadata_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return metadata_path


def plot_wga_grid(name, acquisitions=None, row_key='n_sources', col_key='n_min_sources',
                  row_values=None, col_values=None, dir_name='', metadata_path=None):
    """
    Plot WGA vs num_points in an m x n grid of subplots.
    Rows correspond to different values of row_key.
    Columns correspond to different values of col_key.
    Each subplot shows one line per acquisition.
    """
    all_rows = []

    # ------------------------------------------------
    # 1. Load data
    # ------------------------------------------------
    if 'invest' in name:
        runs = get_runs(name, filters={"config.model_name": "BayesianNetDino"})
    else:
        runs = get_runs(name, filters={})
    
    for run_ in runs:
        df = run_["history"]
        json_cfg = json.loads(run_["json_config"])

        acq_entry = json_cfg.get("acquisition", None)
        acq = acq_entry.get("value") if isinstance(acq_entry, dict) else acq_entry
        if acq == "n_largest_soft_rank":
            m_src = json_cfg.get("m_sources_size", {})
            m_val = m_src.get("value", None) if isinstance(m_src, dict) else m_src
            if m_val is not None:
                acq = f"n_largest_soft_rank_{int(m_val)}"

        row_entry = json_cfg.get(row_key, None)
        row_val = row_entry.get("value") if isinstance(row_entry, dict) else row_entry

        col_entry = json_cfg.get(col_key, None)
        col_val = col_entry.get("value") if isinstance(col_entry, dict) else col_entry
        col_val_original = col_val  # Track original value for filtering
        
        # Special case: if col_key is 'n_maj_sources', compute |S| = n_maj_sources + n_min_sources
        if col_key == 'n_maj_sources':
            n_min_entry = json_cfg.get('n_min_sources', None)
            n_min_val = n_min_entry.get("value") if isinstance(n_min_entry, dict) else n_min_entry
            if n_min_val is not None and col_val is not None:
                col_val = int(col_val) + int(n_min_val)

        if acq is None or row_val is None or col_val is None:
            continue
        if "num points" not in df.columns or "wga" not in df.columns:
            continue


        for _, row in df.iterrows():
            row_data = {
                "acquisition": acq,
                row_key: row_val,
                col_key: col_val,
                "num_points": row["num points"],
                "wga": row["wga"]
            }
            # Store original col value for filtering when col_key is 'n_maj_sources'
            if col_key == 'n_maj_sources':
                row_data["col_val_original"] = col_val_original
            all_rows.append(row_data)

    full_df = pd.DataFrame(all_rows)
    if full_df.empty:
        print("No data collected from runs.")
        return

    # ------------------------------------------------
    # 2. Determine grid values
    # ------------------------------------------------
    if row_values is None:
        row_values = sorted(full_df[row_key].unique())
    else:
        row_values = [v for v in row_values if v in full_df[row_key].unique()]

    if col_values is None:
        col_values = sorted(full_df[col_key].unique())
    else:
        # If col_key='n_maj_sources', filter using original col values
        if col_key == 'n_maj_sources' and 'col_val_original' in full_df.columns:
            # Map original col values to their corresponding transformed (sum) values
            col_val_mapping = full_df[full_df['col_val_original'].isin(col_values)].groupby('col_val_original')[col_key].first().to_dict()
            col_values = sorted([col_val_mapping[v] for v in col_values if v in col_val_mapping])
        else:
            col_values = [v for v in col_values if v in full_df[col_key].unique()]
    
    # Drop col_val_original after using it for filtering
    if 'col_val_original' in full_df.columns:
        full_df = full_df.drop(columns=['col_val_original'])

    if not row_values or not col_values:
        print(f"No matching {row_key} or {col_key} values found.")
        return

    n_rows = len(row_values)
    n_cols = len(col_values)

    # ------------------------------------------------
    # 3. Aggregate
    # ------------------------------------------------
    agg = (full_df
           .groupby(["acquisition", row_key, col_key, "num_points"])
           .agg(mean_wga=("wga", "mean"),
                std_wga=("wga", "std"))
           .reset_index())

    if acquisitions is None:
        acquisitions_to_plot = sorted(agg["acquisition"].unique())
    else:
        available = set(agg["acquisition"].unique())
        acquisitions_to_plot = [a for a in acquisitions if a in available]

    if not acquisitions_to_plot:
        print("No matching acquisitions found.")
        return

    # ------------------------------------------------
    # 4. Color and label maps
    # ------------------------------------------------
    reserved_colors = {
        "random": "red",
        "uniform_sources": "orange",
        "random_gdro": "black",
        "entropy": "brown",
        "entropy_per_source_soft_rank": "blue",
        "n_largest_soft_rank_1": "green",
        "n_largest_soft_rank_3": "limegreen",
        "bait": "yellow",
        "coreset": "magenta",
        "badge": "gray"
    }

    acq_name_map = {
        "n_largest_soft_rank_1": "Top1-SoftRank (ours)",
        "n_largest_soft_rank_3": "Top3-SoftRank (ours)",
        "entropy_per_source_soft_rank": "SoftMax-SoftRank (ours)",
        "uniform_sources": "Uniform Sources",
        "random_gdro": "Random g-DRO",
        "entropy": "Entropy top k",
        "random": "Random",
        "badge": "BADGE",
        "coreset": "Core-set",
        "bait": "BAIT",
    }

    # Patterns that should use dashed lines when present in the acquisition name
    dashed_patterns = (
        "uniform_sources",
        "n_largest_soft_rank",
        "entropy_per_source",
        "entropy_source",
    )

    color_map = {}
    for acq in acquisitions_to_plot:
        if acq in reserved_colors:
            color_map[acq] = reserved_colors[acq]
    other_acqs = [a for a in acquisitions_to_plot if a not in color_map]
    if other_acqs:
        cmap = mpl.cm.get_cmap("tab20")
        for i, acq in enumerate(other_acqs):
            color_map[acq] = cmap(i)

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
    for acq in acquisitions_to_plot:
        display_name = acq_name_map.get(acq, acq)
        if "(ours)" in display_name:
            marker_map[acq] = "o"
        else:
            marker_map[acq] = reserved_markers.get(acq, "X")

    # ------------------------------------------------
    # 5. Plot grid
    # ------------------------------------------------
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(8 * n_cols, 6 * n_rows),
                             squeeze=False)

    for i, rv in enumerate(row_values):
        for j, cv in enumerate(col_values):
            ax = axes[i][j]

            # Special case: n_sources=4, n_min_sources=3 — omit plot
            if (row_key == 'n_sources' and col_key == 'n_min_sources'
                    and rv == 4 and cv == 3):
                ax.text(0.5, 0.5,
                        r"$|S|$=4, $|S_0|$=3:" "\n"
                        "minoirty no longer minority,\nplot ommited",
                        ha='center', va='center', fontsize=14,
                        transform=ax.transAxes, wrap=True)
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            sub_agg = agg[(agg[row_key] == rv) & (agg[col_key] == cv)]

            # common max for this subplot
            max_per_acq = {}
            for acq in acquisitions_to_plot:
                s = sub_agg.loc[sub_agg["acquisition"] == acq, "num_points"]
                if not s.empty:
                    max_per_acq[acq] = int(s.max())
            valid_maxes = [v for v in max_per_acq.values() if v >= 0]
            common_max = min(valid_maxes) if valid_maxes else None

            for acq in acquisitions_to_plot:
                sub = sub_agg[sub_agg["acquisition"] == acq]
                if common_max is not None:
                    sub = sub[sub["num_points"] <= common_max]
                sub = sub.sort_values("num_points")
                if sub.empty:
                    continue

                x = sub["num_points"].to_numpy()
                y = sub["mean_wga"].to_numpy()
                std = sub["std_wga"].to_numpy()
                color = color_map.get(acq)
                label = acq_name_map.get(acq, acq)
                linestyle = "--" if any(p in acq for p in dashed_patterns) else "-"
                marker = marker_map.get(acq, "o")
                ax.plot(x, y, marker=marker, label=label, color=color, linestyle=linestyle)
                ax.fill_between(x, y - std, y + std, alpha=0.2, color=color)

            ax.set_xlabel("Num Points", fontsize=12)
            ax.set_ylabel("WGA test", fontsize=12)
            key_display = {
                'n_sources': r'$|S|$',
                'n_min_sources': r'$|S_0|$',
                'source_noise': r'source noise',
                'n_maj_sources': r'$|S|$'  # Will show total sources when computed as n_maj_sources + n_min_sources
            }
            row_disp = key_display.get(row_key, row_key)
            col_disp = key_display.get(col_key, col_key)
            title = f"{row_disp}={rv}, {col_disp}={cv}"
            if (row_key == 'n_sources' and col_key == 'n_min_sources'
                    and rv == 4 and cv == 2):
                title += "\nEnvironments e=0, 1 are balanced, no spurious correlations"
            ax.set_title(title, fontsize=14)
            ax.legend(fontsize=9, loc='lower right')
            ax.tick_params(axis='both', which='major', labelsize=11)
            ax.grid(True)

    fig.tight_layout()

    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name)

    out_path = os.path.join(dir_name, f"wga_grid_{name}_{row_key}_vs_{col_key}.png") if dir_name else f"wga_grid_{name}_{row_key}_vs_{col_key}.png"
    fig.canvas.draw()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    _write_plot_metadata(out_path, name, metadata_path=metadata_path)
    plt.show()
    plt.close(fig)


# Example usage:
dir_name = 'new_figs_oct/source_invest'
acquisitions = [
    'entropy_per_source_soft_rank', 'n_largest_soft_rank_1',
    'entropy', 'random', 'uniform_sources', 'random_gdro',
    'coreset', 'badge', 'bait'
]

print("make sure to delete cache when runs have new results")
plot_wga_grid('cmnist_sources',acquisitions=acquisitions, dir_name='new_figs_oct/fig1/',
               row_values=[4], col_values=[1])
plot_wga_grid('cmnist_noise_same_invest', col_key='source_noise', row_values=[12], dir_name='new_figs_oct/noise_invest_smaller/',
                col_values=[0.01, 0.05, 0.1],
                acquisitions=acquisitions)

plot_wga_grid('cmnist_num_sources', col_key='n_maj_sources', col_values=[3], row_key='n_min_sources', row_values=[1],
               acquisitions=acquisitions, dir_name='new_figs_oct/cmnist_source_ablations_3_maj_sources')
plot_wga_grid('celeba_apr', col_key='n_maj_sources', col_values=[3], row_key='n_min_sources', row_values=[1],
               acquisitions=acquisitions, dir_name='new_figs_oct/celeba_wb_ablations_3_maj_sources')
plot_wga_grid('wb_results_apr', col_key='n_maj_sources', col_values=[3],row_key='n_min_sources', row_values=[1],
               acquisitions=acquisitions, dir_name='new_figs_oct/celeba_wb_ablations_3_maj_sources')

plot_wga_grid('celeba_apr', col_key='n_maj_sources', col_values=[7], row_key='n_min_sources', row_values=[1],
               acquisitions=acquisitions, dir_name='new_figs_oct/celeba_wb_ablations_7_maj_sources')
plot_wga_grid('wb_results_apr', col_key='n_maj_sources', col_values=[7],row_key='n_min_sources', row_values=[1],
               acquisitions=acquisitions, dir_name='new_figs_oct/celeba_wb_ablations_7_maj_sources')
plot_wga_grid('cmnist_num_sources', col_key='n_maj_sources', col_values=[7], row_key='n_min_sources', row_values=[1],
               acquisitions=acquisitions, dir_name='new_figs_oct/cmnist_source_ablations_7_maj_sources')

plot_wga_grid('celeba_apr', col_key='n_maj_sources', col_values=[11], row_key='n_min_sources', row_values=[1],
               acquisitions=acquisitions, dir_name='new_figs_oct/celeba_wb_ablations_11_maj_sources')
plot_wga_grid('wb_results_apr', col_key='n_maj_sources', col_values=[11],row_key='n_min_sources', row_values=[1],
               acquisitions=acquisitions, dir_name='new_figs_oct/celeba_wb_ablations_11_maj_sources')
plot_wga_grid('cmnist_num_sources', col_key='n_maj_sources', col_values=[11], row_key='n_min_sources', row_values=[1],
               acquisitions=acquisitions, dir_name='new_figs_oct/cmnist_source_ablations_11_maj_sources')
