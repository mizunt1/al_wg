import wandb
import json
from collections import defaultdict
import os
import scipy
import pandas as pd

from tools import get_cached_runs


def get_runs(name='uq_wb_min_props_dino_smaller_size2', filters=None, force_refresh=False):
    return get_cached_runs(name, filters or {}, force_refresh=force_refresh, timeout=19)

def find_min_pairwise_difference(arr):
    if len(arr) < 2:
        return None  # Cannot find a pair difference with less than two elements
    arr.sort()  # Step 1: Sort the list
    min_diff = float('inf')  # Step 2: Initialize min_diff to infinity

    # Step 3 & 4: Iterate and compare adjacent elements

    for i in range(1, len(arr)):
        diff = arr[i] - arr[i-1]
        if diff < min_diff:
            min_diff = diff
    
    return min_diff  # Step 5: Return minimum difference

def score_ordering_sim(dataframe_test, dataframe_ent):
    # Given two dataframes each containing rows of datasizes
    # and their corresponding test and ent values
    # return for each data size the agreement in ordering 
    # of each group in terms of test acc and entropy.
    # entropy should be inversely correlated to test acc
    order_test = {}
    order_ent = {}
    test_similarity = {}
    for row in dataframe_test.iterrows():
        sorted_column_names = tuple(row[1].sort_values(ascending=False).index.tolist())
        order_test[row[0]]= sorted_column_names
        diff = find_min_pairwise_difference(row[1].tolist())
        test_similarity[row[0]] = diff
    for row in dataframe_ent.iterrows():
        sorted_column_names = tuple(row[1].sort_values(ascending=True).index.tolist())
        order_ent[row[0]]= sorted_column_names
    dataframe_test['order'] = dataframe_test.index.map(order_test)
    dataframe_ent['order'] = dataframe_test.index.map(order_ent)
    results = {}
    for (datasize1, row1), (datasize2, row2) in zip(dataframe_test.iterrows(), dataframe_ent.iterrows()):
        assert datasize1 == datasize2
        test_order = row1['order']
        ent_order = row2['order']
        score = scipy.stats.kendalltau(test_order, ent_order)
        results[datasize1] = score.correlation
    return results, test_similarity

def min_groups_above_maj(dataframe_test, dataframe_ent):
    # Given two dataframes each containing rows of datasizes
    # and their corresponding test and ent values
    # return for each data size the agreement in ordering 
    # of each group in terms of test acc and entropy.
    # entropy should be inversely correlated to test acc
    order_test = {}
    order_ent = {}
    for row in dataframe_test.iterrows():
        sorted_column_names = tuple(row[1].sort_values(ascending=False).index.tolist())
        order_test[row[0]]= sorted_column_names
    
    for row in dataframe_ent.iterrows():
         sorted_column_names = tuple(row[1].sort_values(ascending=False).index.tolist())
         order_ent[row[0]]= sorted_column_names
    dataframe_test['order'] = dataframe_test.index.map(order_test)
    dataframe_ent['order'] = dataframe_test.index.map(order_ent)
    results = {}
    for (datasize1, row1), (datasize2, row2) in zip(dataframe_test.iterrows(), dataframe_ent.iterrows()):
        assert datasize1 == datasize2
        test_order = row1['order']
        ent_order = row2['order']
        if 0 in test_order[:2] and 1 in test_order[:2]:
            # if majority groups have the highest accuracy
            if 2 in ent_order[:2] and 3 in ent_order[:2]:
                # if minority groups have the highest entropy
                score = 1
            else:
                score = 0 
        else:
            score = -1
            # not counted in result
        results[datasize1] = score
    return results

wb_results = {}
full_order = True
runs = get_runs()
for run_ in runs:
    if isinstance(run_, dict):
        results = run_["history"]
    else:
        results = run_.history()

    try:
        results = results.set_index('data size')
    except:
        continue
    entropy_keys = [item for item in results.keys() if 'ent' in item]
    entropy_keys.remove('celeba ent')
    test_keys = [item for item in results.keys() if 'test' in item]
    test_vals = results[test_keys]
    ent_vals = results[entropy_keys]
    ent = ent_vals.rename(columns={'ww_ent':0,'ll_ent': 1,'lw_ent':2,'wl_ent':3})
    test = test_vals.rename(
        columns={'ww test acc':0,
                 'll test acc':1,
                 'lw test acc': 2,
                 'wl test acc': 3})
    if full_order:
        results_ordering, test_similarity = score_ordering_sim(test, ent)
    else:
        results_ordering = min_groups_above_maj(test, ent)
    # for one set of results, we have agreement in ordering. 
    results['ordering_agreement'] = results.index.map(results_ordering)
    results['test min distance'] = results.index.map(test_similarity)
    min_prop = json.loads(run_.json_config)['minority_prop']['value']
    data_mode = json.loads(run_.json_config)['data_mode']['value']
    wb_results.update({min_prop: results})

import matplotlib.pyplot as plt
import matplotlib as mpl
num_plots = 9
fig, axs = plt.subplots(nrows=5, ncols=2, figsize=(6, num_plots * 2), tight_layout=True)
fig.subplots_adjust(bottom=0.2)
fig.suptitle('waterbirds', fontsize=16, fontweight='bold')
colors = mpl.colormaps.get_cmap('viridis').resampled(len(wb_results)).colors
i = 0 
threshold = 0.01
ax_list = list(axs.flat)[::-1]
celeba_results = {key: wb_results[key] for key in sorted(wb_results.keys())}
for min_prop, data in (celeba_results).items():
    try:
        ax = ax_list.pop()
    except:
        continue
    data_above_min_distance = data[data['test min distance'] > threshold]
    data_below_min_distance = data[data['test min distance'] < threshold]
    ax.plot(data_above_min_distance.index.to_list(), data_above_min_distance['ordering_agreement'].to_list(), 'o', label=min_prop)
    #ax.plot(data.index.to_list(), data['wga'].to_list(), label=min_prop)
    #ax.plot(data_below_min_distance.index.to_list(), data_below_min_distance['ordering_agreement'].to_list(), 'ro', label=min_prop)
    ax.set_title(min_prop)
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlim(100, 2000)
    i += 1

plt.legend()
plt.show()
