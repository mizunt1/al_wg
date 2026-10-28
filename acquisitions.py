from abc import ABC, abstractmethod
from epig import batch_epig
from cmnist_ram import return_log_probs
import random
from tools import calc_ent_per_source_batched, test_batched_per_source, calc_ent_per_point_batched
import numpy as np
from scipy.special import softmax
from scipy import stats
from random import randint
from stochastic_acquisition import get_stochastic_samples
import torch
from torch.nn import functional as F
from sklearn.metrics import pairwise_distances
from torch.utils.data import TensorDataset, DataLoader

class ActiveLearningAcquisitions(ABC):
    @abstractmethod
    def return_indices(self):
        pass
    @abstractmethod
    def information_for_acquisition(self):
        return None

class Random(ActiveLearningAcquisitions):
    def __init__(self, al_data=None, al_size=None):
        self.al_data = al_data
        self.al_size = al_size
    
    def information_for_acquisition(self, model):
        return None

    def return_indices(self):
        return self.al_data.get_random_available_indices(self.al_size)
    
class UniformSources(ActiveLearningAcquisitions):
    def __init__(self, al_data=None, source_proportions_in=None, al_size=None):
        self.al_data = al_data
        self.source_proportions_in = source_proportions_in
        self.al_size = al_size
    
    def information_for_acquisition(self, model):
        return None

    def return_indices(self):
        self.source_proportions = spread_remainder(self.al_size, self.source_proportions_in)
        #self.source_proportions = {0:0, 1:self.al_size, 2:0, 3:0, 4:0}
        return self.al_data.get_indices_sources(self.source_proportions)
    
def spread_remainder(al_size, source_proportions):
    source_proportions = source_proportions.copy()
    total_size = sum(source_proportions.values())
    num_sources = len(source_proportions)
    rand_int = randint(0, num_sources -1)
    if total_size == al_size:
        return source_proportions
    if total_size > al_size:
        for i in range(total_size - al_size):
            source = [*source_proportions.keys()][rand_int]
            source_proportions[source] = source_proportions[source] -1
    if total_size < al_size:
        for i in range(al_size - total_size):
            source = [*source_proportions.keys()][rand_int]
            source_proportions[source] = source_proportions[source] + 1
    assert sum(source_proportions.values()) == al_size
    
    return source_proportions

class EntropyPerSource(ActiveLearningAcquisitions):
    def __init__(self, al_data=None, al_size=None, within_source_acquisition='random',
                 softmax=True, temperature=0.1,
                 num_sources=None, mi=False):
        self.al_data = al_data
        self.pool_indices = self.al_data.pool.indices
        self.al_size = al_size
        self.within_source_acquisition = within_source_acquisition
        self.source_proportions = None
        self.source_ents = None
        self.softmax = softmax
        self.temperature = temperature
        self.num_sources = num_sources
        self.mi = mi
        self.ents = None
        self.source_ids = None
        

    def _calc_source_proportions(self, model, dataloader, al_size):
        self.source_ents, self.ents, self.source_ids = calc_ent_per_source_batched(
            model, dataloader, self.num_sources, mi=self.mi, return_averaged_only=False)
        if self.softmax:
            calculated_prob = softmax(np.array([*self.source_ents.values()])/self.temperature)
            self.source_proportions = {key: round(value*al_size) for key, value in enumerate(calculated_prob)}
            to_log = self.source_ents
        else:
            total_ent = sum(self.source_ents.values())
            self.source_proportions = {key: round((value/total_ent)*al_size) for key, value in self.source_ents.items()}
            to_log = self.source_ents
        self.source_proportions = spread_remainder(al_size, self.source_proportions)
        return to_log
    
    def information_for_acquisition(self, model):        
        to_log = self._calc_source_proportions(
            model, self.al_data.get_pool_loader(), self.al_size)
        return to_log

    def return_indices(self):
        if self.within_source_acquisition == 'random':
            return self.al_data.get_indices_sources(self.source_proportions)
        else:
            final_indices = []
            for source_id, num_points_per_s in self.source_proportions.items():
                ents_one_source = [i for (i,j) in zip(self.ents, self.source_ids) if j == source_id]
                indices_one_source = [i for (i, j) in zip(self.al_data.pool.indices, self.source_ids) if j == source_id]
                assert len(ents_one_source) == len(indices_one_source)
                candidate_batch = get_stochastic_samples(
                    torch.Tensor(ents_one_source), coldness=1, batch_size=num_points_per_s,
                    mode=self.within_source_acquisition)
                location_of_top_points = [indices_one_source[i] for i in candidate_batch.indices]
                final_indices.extend(location_of_top_points)

            return final_indices

class EntropyBatch(ActiveLearningAcquisitions):
    def __init__(self, al_data=None, al_size=None, mode='softmax'):
        self.al_data = al_data
        self.pool_indices = self.al_data.pool.indices
        self.al_size = al_size
        self.mode = mode
        self.ents = None
        self.source_ids = None
    
    def information_for_acquisition(self, model):
        pool_loader = self.al_data.get_pool_loader(64)
        self.indices = self.al_data.pool.indices
        self.ents = calc_ent_per_point_batched(model, pool_loader)
        return None

    def return_indices(self):
        candidate_batch = get_stochastic_samples(
            torch.Tensor(self.ents), coldness=1, batch_size=self.al_size,
            mode=self.mode)
        return self.indices[candidate_batch.indices]
    
class EntropyPerSourceNLargest(ActiveLearningAcquisitions):
    def __init__(self, al_data=None, al_size=None, n=1, num_sources=None, within_source_acquisition='random'):
        self.al_data = al_data
        self.al_size = al_size
        self.source_proportions = None
        self.n = n
        self.num_sources = num_sources
        self.mi = False
        self.within_source_acquisition = within_source_acquisition
        
    def _largest_ent_source(self, model, dataloader, al_size):
        self.source_ents, self.ents, self.source_ids = calc_ent_per_source_batched(
            model, dataloader, self.num_sources, mi=self.mi, return_averaged_only=False)

        max_sources0 = sorted(self.source_ents.items(), key=lambda item: item[1])[-self.n:]
        max_sources = [item[0] for item in max_sources0]
        source_prop = {key:0 for key, items in self.source_ents.items()}
        sample_per_source = round(al_size /self.n)
        for source_ in max_sources:
            source_prop[source_] = sample_per_source
        return source_prop, self.source_ents

    def return_indices(self):
        #self.source_proportions = {0:0, 1:self.al_size, 2:0, 3:0, 4:0}
        if self.within_source_acquisition == 'random':
            return self.al_data.get_indices_sources(self.source_proportions)
        else:
            final_indices = []
            for source_id, num_points_per_s in self.source_proportions.items():
                ents_one_source = [i for (i,j) in zip(self.ents, self.source_ids) if j == source_id]
                indices_one_source = [i for (i, j) in zip(self.al_data.pool.indices, self.source_ids) if j == source_id]
                assert len(ents_one_source) == len(indices_one_source)
                candidate_batch = get_stochastic_samples(
                    torch.Tensor(ents_one_source), coldness=1, batch_size=num_points_per_s,
                    mode=self.within_source_acquisition)
                location_of_top_points = [indices_one_source[i] for i in candidate_batch.indices]
                final_indices.extend(location_of_top_points)

            return final_indices

    def information_for_acquisition(self, model):
        source_proportions, source_ents = self._largest_ent_source(
            model, self.al_data.get_pool_loader(), self.al_size)
        self.source_proportions = source_proportions
        return source_ents
    

class AccuracyPerSource(ActiveLearningAcquisitions):
    def __init__(self, al_data=None, al_size=None):
        self.al_data = al_data
        self.al_size = al_size
        self.source_proportions = None
        
    def _acc_per_source_inverse(self, model, data_to_test, num_sources):
        dataloader_mini_test = self.al_data.create_dataloader_with_indices(data_to_test)
        source_accs = test_batched_per_source(model, dataloader_mini_test, num_sources)
        accs = {key: 1/ (value + 1e-2) for key, value in source_accs.items()}
        total_values = sum(accs.values()) 
        source_amounts = {key: round((value/total_values)*self.al_size) for key, value in accs.items()}
        return source_amounts

    def information_for_acquisition(self, model, data_to_test, num_sources, k=3):
        self.source_proportions = self._acc_per_source_inverse(model, data_to_test, num_sources)
        
    def return_indices(self):
        return self.al_data.get_indices_sources(self.source_proportions)

    def return_indices_random(self):
        return self.al_data.get_random_available_indices(self.al_size)

class Entropy(ActiveLearningAcquisitions):
    def __init__(self, al_data=None, al_size=None):
        self.al_data = al_data
        self.al_size = al_size
        self.entropies = None
        self.indices = None

    def information_for_acquisition(self, model):
        pool_loader = self.al_data.get_pool_loader(64)
        self.indices = self.al_data.pool.indices
        self.entropies = calc_ent_per_point_batched(model, pool_loader)
        return None
        
    def return_indices(self):
        sorted_by_ent = sorted(zip(self.entropies, self.indices), reverse=True)
        greatest_ent_points = [item[1] for item in sorted_by_ent[:self.al_size]]
        return greatest_ent_points

class MI(ActiveLearningAcquisitions):
    def __init__(self, al_data=None, al_size=None):
        self.al_data = al_data
        self.al_size = al_size
        self.mi = None
        self.indices = None

    def information_for_acquisition(self, model):
        pool_loader = self.al_data.get_pool_loader(64)
        self.indices = self.al_data.pool.indices
        self.mi = calc_ent_per_point_batched(model, pool_loader, mi=True)
        return None
    
    def return_indices(self):
        sorted_by_ent = sorted(zip(self.mi, self.indices), reverse=True)
        greatest_ent_points = [item[1] for item in sorted_by_ent[:self.al_size]]
        return greatest_ent_points


class EntropyPerSourceOrdered(ActiveLearningAcquisitions):
    def __init__(self, al_data=None, al_size=None):
        self.al_data = al_data
        self.al_size = al_size
        self.source_proportions = None

    def _ent_per_source_inverse(self, model, dataloader, num_sources, al_size):
        source_ents = calc_ent_per_source_batched(model, dataloader, num_sources)
        total_ent = sum(source_ents.values())
        normalised_ents = {key: int((value/total_ent)*al_size) for key, value in source_ents.items()}
        return normalised_ents

    def information_for_acquisition(self, model, num_sources):
        source_proportions = self._ent_per_source_inverse(
            model, self.al_data.get_pool_loader(64), num_sources, self.al_size)
        self.source_proportions = source_proportions
        self.indices_selected = []
        for source_id, proportion in source_proportions.items():
            # get all indexes for one source
            indices_all_source = self.al_data.get_indices_one_source(source_id)
            loader = self.al_data.create_dataloader_with_indices(indices_all_source, batch_size=64)
            entropies = calc_ent_per_point_batched(model, loader)
            sorted_by_ent = sorted(zip(entropies, indices_all_source), reverse=True)
            greatest_ent_points = [item[1] for item in sorted_by_ent[:proportion]]
            self.indices_selected.extend(greatest_ent_points)
        return source_proportions
    
    def return_indices(self):
        return self.indices_selected

class EntropyUniformSources(ActiveLearningAcquisitions):
    def __init__(self, al_data=None, al_size=None,
                 source_proportions=None):
        self.al_data = al_data
        self.al_size = al_size
        self.entropies = None
        self.indices = None
        self.source_proportions = source_proportions
        
    def information_for_acquisition(self, model):
        # calculate source sampling proportions
        pool_loader = self.al_data.get_pool_loader(64)
        self.indices = self.al_data.pool.indices
        self.entropies = calc_ent_per_point_batched(model, pool_loader)
        return self.entropies

    def return_indices(self):
        final_indices = []
        sorted_by_ent = sorted(zip(self.entropies, self.indices), reverse=True)
        for source_id, num_points_per_s in self.source_proportions.items():
            sorted_by_ent_one_source = [ind for ent, ind in sorted_by_ent if ind < self.al_data.source_idx[source_id+1] and ind > self.al_data.source_idx[source_id]][:num_points_per_s]
            final_indices.extend(sorted_by_ent_one_source)
        return final_indices


def _badge_init_centers(embs, probs, n):
    """K-means++ initialization on gradient embeddings for BADGE.

    Uses the speedup from Zhang et al. (Appendix D, https://arxiv.org/abs/2306.09910)
    which avoids materializing the full gradient embedding matrix by decomposing
    the distance computation into embedding and probability components.
    """
    m = len(embs)
    emb_norms_square = np.sum(embs ** 2, axis=-1)

    max_inds = np.argmax(probs, axis=-1)
    probs = -1 * probs
    probs[np.arange(m), max_inds] += 1
    prob_norms_square = np.sum(probs ** 2, axis=-1)

    chosen = set()
    chosen_list = []
    mu = None
    D2 = None

    for _ in range(n):
        if len(chosen) == 0:
            ind = np.argmax(prob_norms_square * emb_norms_square)
            mu = [((probs[ind], prob_norms_square[ind]),
                   (embs[ind], emb_norms_square[ind]))]
            X1_vec, X1_norm_square = probs, prob_norms_square
            X2_vec, X2_norm_square = embs, emb_norms_square
            Y1_vec, Y1_norm_square = mu[0][0]
            Y2_vec, Y2_norm_square = mu[0][1]
            D2 = (X1_norm_square * X2_norm_square
                  + Y1_norm_square * Y2_norm_square
                  - 2 * (X1_vec @ Y1_vec) * (X2_vec @ Y2_vec))
            D2 = np.sqrt(np.clip(D2, a_min=0, a_max=None)).ravel().astype(float)
            D2[ind] = 0
        else:
            Y1_vec, Y1_norm_square = mu[-1][0]
            Y2_vec, Y2_norm_square = mu[-1][1]
            newD = (prob_norms_square * emb_norms_square
                    + Y1_norm_square * Y2_norm_square
                    - 2 * (probs @ Y1_vec) * (embs @ Y2_vec))
            newD = np.sqrt(np.clip(newD, a_min=0, a_max=None)).ravel().astype(float)
            D2 = np.minimum(D2, newD)
            D2[chosen_list] = 0
            Ddist = (D2 ** 2) / (D2 ** 2).sum()
            customDist = stats.rv_discrete(
                name='custm', values=(np.arange(len(Ddist)), Ddist))
            ind = customDist.rvs(size=1)[0]
            while ind in chosen:
                ind = customDist.rvs(size=1)[0]
            mu.append(((probs[ind], prob_norms_square[ind]),
                       (embs[ind], emb_norms_square[ind])))
        chosen.add(ind)
        chosen_list.append(ind)

    return chosen_list


class Badge(ActiveLearningAcquisitions):
    """BADGE: Batch Active learning by Diverse Gradient Embeddings.

    Selects a batch of points from the pool by computing gradient embeddings
    (approximated via the predicted class probabilities and penultimate-layer
    embeddings) and then choosing a diverse subset using k-means++ initialization.

    Reference: Ash et al., "Deep Batch Active Learning by Diverse, Uncertain
    Gradient Lower Bounds", ICLR 2020.
    """
    def __init__(self, al_data=None, al_size=None):
        self.al_data = al_data
        self.al_size = al_size
        self.pool_indices = None
        self.embs = None
        self.probs = None

    def information_for_acquisition(self, model):
        pool_loader = self.al_data.get_pool_loader()
        self.pool_indices = self.al_data.pool.indices
        device = next(model.parameters()).device

        all_embs = []
        all_probs = []
        model.eval()
        with torch.no_grad():
            for batch in pool_loader:
                data = batch['data'].to(device)
                # get penultimate layer embeddings
                emb = model.deterministic_forward_impl(data)
                # get class probabilities through the full forward pass
                logits = model.mc_forward_impl(emb)
                prob = F.softmax(logits, dim=-1)
                all_embs.append(emb.cpu().numpy())
                all_probs.append(prob.cpu().numpy())

        self.embs = np.concatenate(all_embs, axis=0)
        self.probs = np.concatenate(all_probs, axis=0)
        return None

    def return_indices(self):
        chosen_list = _badge_init_centers(
            self.embs, self.probs, self.al_size)
        return self.pool_indices[chosen_list]


def _furthest_first(X_pool, X_labeled, n):
    """Greedy furthest-first traversal.

    Iteratively selects the pool point whose minimum distance to all
    already-selected and labeled points is largest.
    """
    m = X_pool.shape[0]
    if X_labeled.shape[0] == 0:
        min_dist = np.full(m, float("inf"))
    else:
        dist_ctr = pairwise_distances(X_pool, X_labeled)
        min_dist = np.amin(dist_ctr, axis=1)

    idxs = []
    for _ in range(n):
        idx = min_dist.argmax()
        idxs.append(idx)
        dist_new_ctr = pairwise_distances(X_pool, X_pool[[idx], :])
        min_dist = np.minimum(min_dist, dist_new_ctr[:, 0])

    return idxs


class CoreSet(ActiveLearningAcquisitions):
    """CoreSet active learning via greedy furthest-first traversal.

    Computes penultimate-layer embeddings for all data (pool + train),
    then greedily selects pool points that are maximally distant from
    the already-labeled set, approximating a coreset.

    Reference: Sener & Savarese, "Active Learning for Convolutional
    Neural Networks: A Core-Set Approach", ICLR 2018.
    """
    def __init__(self, al_data=None, al_size=None):
        self.al_data = al_data
        self.al_size = al_size
        self.pool_embs = None
        self.train_embs = None
        self.pool_indices = None

    def information_for_acquisition(self, model):
        self.pool_indices = self.al_data.pool.indices
        device = next(model.parameters()).device
        model.eval()

        def _get_embeddings(loader):
            embs = []
            with torch.no_grad():
                for batch in loader:
                    data = batch['data'].to(device)
                    emb = model.deterministic_forward_impl(data)
                    embs.append(emb.cpu().numpy())
            return np.concatenate(embs, axis=0)

        self.pool_embs = _get_embeddings(self.al_data.get_pool_loader())

        train_loader = self.al_data.get_train_and_test_and_val_loader(
            batch_size=self.al_data.batch_size)[0]
        self.train_embs = _get_embeddings(train_loader)
        return None

    def return_indices(self):
        chosen = _furthest_first(
            self.pool_embs, self.train_embs, self.al_size)
        return self.pool_indices[chosen]


def _bait_inverse(mat):
    """Numerically stable matrix inverse using torch.linalg.solve."""
    I = torch.eye(mat.size(-1), dtype=mat.dtype, device=mat.device).expand_as(mat)
    return torch.linalg.solve(mat, I)


@torch.no_grad()
def _get_exp_grad_representations(logits, features, device='cpu'):
    """Compute expected gradient representations for BAIT.

    For each sample, computes sqrt(p(y|x)) * (e_y - p(y|x)) otimes features,
    giving a (num_samples, num_classes, num_classes * feature_dim) tensor.
    """
    probas = logits.softmax(-1).to(device)
    features = features.to(device)
    num_classes = logits.size(-1)
    # factor[c, n, :] = e_c - p(y|x_n)
    factor = (torch.eye(num_classes, device=device)[:, None] - probas)
    # outer product with features, then flatten last two dims
    embedding_batch = torch.einsum("jnh,nd->njhd", factor, features).flatten(2)
    # weight by sqrt(p(y|x))
    embedding_batch = torch.sqrt(probas)[:, :, None] * embedding_batch
    return embedding_batch


@torch.no_grad()
def _bait_select_forward_backward(repr_unlabeled, acq_size, fisher_all,
                                  fisher_labeled, lmb=1, num_labeled=0, device='cpu'):
    """Greedy forward selection (2x oversample) then backward pruning for BAIT."""
    dim = repr_unlabeled.shape[-1]
    rank = repr_unlabeled.shape[-2]

    currentInv = _bait_inverse(
        lmb * torch.eye(dim, device=device) +
        fisher_labeled.to(device) * num_labeled / (num_labeled + acq_size)
    )
    repr_unlabeled = repr_unlabeled * np.sqrt(acq_size / (num_labeled + acq_size))

    fisher_all = fisher_all.to(device)
    currentInv = currentInv.to(device)

    indsAll = []
    over_sample = 2
    # Forward selection
    for i in range(int(over_sample * acq_size)):
        xt_ = repr_unlabeled.to(device)
        innerInv = _bait_inverse(
            torch.eye(rank, device=device) + xt_ @ currentInv @ xt_.transpose(1, 2))
        innerInv[torch.where(torch.isinf(innerInv))] = (
            torch.sign(innerInv[torch.where(torch.isinf(innerInv))]) * np.finfo('float32').max)
        traceEst = torch.diagonal(
            xt_ @ currentInv @ fisher_all @ currentInv @ xt_.transpose(1, 2) @ innerInv,
            dim1=-2, dim2=-1).sum(-1)
        traceEst = traceEst.detach().cpu().numpy()
        for j in np.argsort(traceEst)[::-1]:
            if j not in indsAll:
                ind = j
                break
        indsAll.append(ind)

        # Low-rank update
        del xt_
        torch.cuda.empty_cache()
        xt_ = repr_unlabeled[ind].unsqueeze(0).to(device)
        innerInv = _bait_inverse(
            torch.eye(rank, device=device) + xt_ @ currentInv @ xt_.transpose(1, 2))
        currentInv = (currentInv - currentInv @ xt_.transpose(1, 2) @ innerInv @ xt_ @ currentInv)[0]
        del xt_, innerInv
        torch.cuda.empty_cache()

    # Backward pruning
    for i in range(len(indsAll) - acq_size):
        xt_ = repr_unlabeled[indsAll].to(device)
        mat = -1 * torch.eye(rank, device=device) + xt_ @ currentInv @ xt_.transpose(1, 2)
        innerInv = _bait_inverse(mat)
        traceEst = torch.diagonal(
            xt_ @ currentInv @ fisher_all @ currentInv @ xt_.transpose(1, 2) @ innerInv,
            dim1=-2, dim2=-1).sum(-1)
        delInd = torch.argmin(-1 * traceEst).item()

        xt_ = repr_unlabeled[indsAll[delInd]].unsqueeze(0).to(device)
        innerInv = _bait_inverse(
            -1 * torch.eye(rank, device=device) + xt_ @ currentInv @ xt_.transpose(1, 2))
        currentInv = (currentInv - currentInv @ xt_.transpose(1, 2) @ innerInv @ xt_ @ currentInv)[0]
        del indsAll[delInd]

    return indsAll


class Bait(ActiveLearningAcquisitions):
    """BAIT: Bayesian-inspired Active learning by Information from Training.

    Selects a batch that maximally reduces the Fisher information gap between
    the full data and labeled data, using greedy forward-backward selection
    with Woodbury identity updates.

    Reference: Ash et al., "Gone Fishing: Neural Active Learning with Fisher
    Embeddings", NeurIPS 2021.
    """
    def __init__(self, al_data=None, al_size=None, lmb=1, fisher_batch_size=32):
        self.al_data = al_data
        self.al_size = al_size
        self.lmb = lmb
        self.fisher_batch_size = fisher_batch_size
        self.pool_indices = None
        self.repr_unlabeled = None
        self.fisher_all = None
        self.fisher_labeled = None
        self.num_labeled = None

    def information_for_acquisition(self, model):
        self.pool_indices = self.al_data.pool.indices
        device = next(model.parameters()).device
        model.eval()

        # Extract features and logits from pool
        pool_features, pool_logits = [], []
        with torch.no_grad():
            for batch in self.al_data.get_pool_loader():
                data = batch['data'].to(device)
                emb = model.deterministic_forward_impl(data)
                logits = model.mc_forward_impl(emb)
                pool_features.append(emb.cpu())
                pool_logits.append(logits.cpu())
        pool_features = torch.cat(pool_features, dim=0)
        pool_logits = torch.cat(pool_logits, dim=0)

        # Extract features and logits from labeled/train data
        train_loader = self.al_data.get_train_and_test_and_val_loader(
            batch_size=self.al_data.batch_size)[0]
        train_features, train_logits = [], []
        with torch.no_grad():
            for batch in train_loader:
                data = batch['data'].to(device)
                emb = model.deterministic_forward_impl(data)
                logits = model.mc_forward_impl(emb)
                train_features.append(emb.cpu())
                train_logits.append(logits.cpu())
        train_features = torch.cat(train_features, dim=0)
        train_logits = torch.cat(train_logits, dim=0)
        self.num_labeled = len(train_features)

        # Compute gradient representations
        repr_unlabeled = _get_exp_grad_representations(
            pool_logits, pool_features, device='cpu')
        repr_labeled = _get_exp_grad_representations(
            train_logits, train_features, device='cpu')
        repr_all = torch.cat((repr_unlabeled, repr_labeled), dim=0)

        # Build Fisher information matrices (full approximation)
        fisher_dim = (repr_all.size(-1), repr_all.size(-1))

        self.fisher_all = torch.zeros(fisher_dim)
        dl = DataLoader(TensorDataset(repr_all), batch_size=self.fisher_batch_size, shuffle=False)
        for batch_data in dl:
            repr_batch = batch_data[0]
            term = torch.matmul(repr_batch.transpose(1, 2), repr_batch)
            self.fisher_all += torch.mean(term, dim=0)

        self.fisher_labeled = torch.zeros(fisher_dim)
        dl = DataLoader(TensorDataset(repr_labeled), batch_size=self.fisher_batch_size, shuffle=False)
        for batch_data in dl:
            repr_batch = batch_data[0]
            term = torch.matmul(repr_batch.transpose(1, 2), repr_batch)
            self.fisher_labeled += torch.mean(term, dim=0)

        self.repr_unlabeled = repr_unlabeled
        return None

    def return_indices(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        chosen = _bait_select_forward_backward(
            self.repr_unlabeled, self.al_size,
            self.fisher_all, self.fisher_labeled,
            lmb=self.lmb, num_labeled=self.num_labeled,
            device=device)
        return self.pool_indices[chosen]


class EPIG_largest_entropy_source(ActiveLearningAcquisitions):
    def __init__(self, al_data=None, al_size=None,
                 num_sources=None, num_samples_target=200):
        self.al_data = al_data
        self.al_size = al_size
        self.num_samples_target = num_samples_target
        self.num_sources = num_sources
        self.scores_indices = None


    def information_for_acquisition(self, model):
        source_ents = calc_ent_per_source_batched(model,
                                                self.al_data.get_pool_loader(64), self.num_sources)
        # calculate source with maximum entropy
        source_max_ent = max(source_ents, key=source_ents.get)
        # get data for one source
        print(source_max_ent)
        indices_target = self.al_data.get_indices_one_source(source=source_max_ent, size=-1)
        # that would be the target source
        # subsample target
        sampled_target = np.random.choice(indices_target, size=self.num_samples_target, replace=False)
        target_dataloader = self.al_data.create_dataloader_with_indices(sampled_target, batch_size=64)
        # get log probs for target source and whole poolset
        # get epig scores for poolset.         
        log_probs_target = return_log_probs(model, target_dataloader)
        log_probs_pool = return_log_probs(model, self.al_data.get_pool_loader(64))
        epig_scores = batch_epig(log_probs_pool, log_probs_target)
        self.scores_indices = zip(epig_scores, self.al_data.pool.indices) 
        return source_ents
    
    def return_indices(self):
        sorted_by_score = sorted(self.scores_indices, reverse=True)
        greatest_ent_points = [item[1] for item in sorted_by_score[:self.al_size]]
        return greatest_ent_points
    
if __name__ == "__main__":
    for i in range(20):
        new = spread_remainder(30, {1:15, 2:14, 3:0})
    print(new)
    new = spread_remainder(30, {1:15, 2:15, 3:1})
    print(new)
    new = spread_remainder(30, {1:15, 2:15, 3:1})
    print(new)

