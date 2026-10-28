"""
Utility functions for data processing.

If you use code in this repository, please cite our paper as below. Many thanks.

@article{DU2023SAITS,
title = {{SAITS: Self-Attention-based Imputation for Time Series}},
journal = {Expert Systems with Applications},
volume = {219},
pages = {119619},
year = {2023},
issn = {0957-4174},
doi = {https://doi.org/10.1016/j.eswa.2023.119619},
url = {https://www.sciencedirect.com/science/article/pii/S0957417423001203},
author = {Wenjie Du and David Cote and Yan Liu},
}

or

Wenjie Du, David Cote, and Yan Liu. SAITS: Self-Attention-based Imputation for Time Series. Expert Systems with Applications, 219:119619, 2023. https://doi.org/10.1016/j.eswa.2023.119619

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: MIT


import os

import h5py
import numpy as np


def window_truncate(feature_vectors, seq_len, sliding_len=None):
    """ Generate time series samples, truncating windows from time-series data with a given sequence length.
    Parameters
    ----------
    feature_vectors: time series data, len(shape)=2, [total_length, feature_num]
    seq_len: sequence length
    sliding_len: size of the sliding window
    """
    sliding_len = seq_len if sliding_len is None else sliding_len
    starts = np.arange(0, feature_vectors.shape[0] - seq_len + 1, sliding_len)
    return np.asarray([feature_vectors[i:i + seq_len] for i in starts]).astype("float32")
    


def random_mask(vector, artificial_missing_rate):
    """generate indices for random mask"""
    assert len(vector.shape) == 1
    indices = np.where(~np.isnan(vector))[0].tolist()
    indices = np.random.choice(indices, int(len(indices) * artificial_missing_rate))
    return indices

# defino esta funcion para hacer huecos mas grandes, por defecto el hueco es uno, pero se puede cambiar
def block_starts_1d(obs, rate, gap_len):
    """obs: bool [T] (True = dato real). Inicios de bloques de gap_len horas totalmente
    observadas, sin solape ni contacto entre sí."""
    T = len(obs)
    if T < gap_len:
        return []
    expected = obs.sum() * rate / gap_len
    n_blocks = int(expected) + int(np.random.random() < expected - int(expected))
    if n_blocks == 0:
        return []
    valid = np.convolve(obs.astype(int), np.ones(gap_len, int), "valid") == gap_len
    candidates = np.random.permutation(np.flatnonzero(valid))
    margin = 1 if gap_len > 1 else 0
    taken = np.zeros(T, bool)
    chosen = []
    for s in candidates:
        if len(chosen) >= n_blocks:
            break
        if taken[max(0, s - margin): min(T, s + gap_len + margin)].any():
            continue
        taken[s:s + gap_len] = True
        chosen.append(s)
    return chosen

def add_artificial_mask(X, artificial_missing_rate, set_name, gap_len=1):
    """gap_len: int, o lista de enteros (se elige uno al azar por ventana)."""
    sample_num, seq_len, feature_num = X.shape
    if set_name == "train":
        mask = (~np.isnan(X)).astype(np.float32)
        empirical_mean_for_GRUD = np.sum(mask * np.nan_to_num(X), axis=(0, 1)) / np.sum(mask, axis=(0, 1))
        return {"X": X, "empirical_mean_for_GRUD": empirical_mean_for_GRUD}

    gap_lens = [gap_len] if isinstance(gap_len, int) else list(gap_len)
    X_hat = np.copy(X)
    for n in range(sample_num):
        g = int(np.random.choice(gap_lens))
        for f in range(feature_num):
            for s in block_starts_1d(~np.isnan(X[n, :, f]), artificial_missing_rate, g):
                X_hat[n, s:s + g, f] = np.nan
    missing_mask = (~np.isnan(X_hat)).astype(np.float32)
    indicating_mask = ((~np.isnan(X_hat)) ^ (~np.isnan(X))).astype(np.float32)
    return {"X": X, "X_hat": X_hat, "missing_mask": missing_mask, "indicating_mask": indicating_mask}

# Cambio la definicion de esta funcion: el codigo de la funcion con huecos de tamaño>1 esta arriba
"""
def add_artificial_mask(X, artificial_missing_rate, set_name):
    """"""Add artificial missing values.
    Parameters
    ----------
    X: feature vectors
    artificial_missing_rate: rate of artificial missing values that are going to be create
    set_name: dataset name, train/val/test
    """""""
    sample_num, seq_len, feature_num = X.shape
    if set_name == "train":
        # if this is train set, we don't need add artificial missing values right now.
        # If we want to apply MIT during training, dataloader will randomly mask out some values to generate X_hat

        # calculate empirical mean for model GRU-D, refer to paper
        mask = (~np.isnan(X)).astype(np.float32)
        X_filledWith0 = np.nan_to_num(X)
        empirical_mean_for_GRUD = np.sum(mask * X_filledWith0, axis=(0, 1)) / np.sum(
            mask, axis=(0, 1)
        )
        data_dict = {
            "X": X,
            "empirical_mean_for_GRUD": empirical_mean_for_GRUD,
        }
    else:
        # if this is val/test set, then we need to add artificial missing values right now,
        # because we need they are fixed
        X = X.reshape(-1)
        indices_for_holdout = random_mask(X, artificial_missing_rate)
        X_hat = np.copy(X)
        X_hat[indices_for_holdout] = np.nan  # X_hat contains artificial missing values
        missing_mask = (~np.isnan(X_hat)).astype(np.float32)
        # indicating_mask contains masks indicating artificial missing values
        indicating_mask = ((~np.isnan(X_hat)) ^ (~np.isnan(X))).astype(np.float32)

        data_dict = {
            "X": X.reshape([sample_num, seq_len, feature_num]),
            "X_hat": X_hat.reshape([sample_num, seq_len, feature_num]),
            "missing_mask": missing_mask.reshape([sample_num, seq_len, feature_num]),
            "indicating_mask": indicating_mask.reshape(
                [sample_num, seq_len, feature_num]
            ),
        }

    return data_dict
"""

def saving_into_h5(saving_dir, data_dict, classification_dataset):
    """Save data into h5 file.
    Parameters
    ----------
    saving_dir: path of saving dir
    data_dict: data dictionary containing train/val/test sets
    classification_dataset: boolean, if this is a classification dataset
    """

    def save_each_set(handle, name, data):
        single_set = handle.create_group(name)
        if classification_dataset:
            single_set.create_dataset("labels", data=data["labels"].astype(int))
        single_set.create_dataset("X", data=data["X"].astype(np.float32))
        if name in ["val", "test"]:
            single_set.create_dataset("X_hat", data=data["X_hat"].astype(np.float32))
            single_set.create_dataset(
                "missing_mask", data=data["missing_mask"].astype(np.float32)
            )
            single_set.create_dataset(
                "indicating_mask", data=data["indicating_mask"].astype(np.float32)
            )

    saving_path = os.path.join(saving_dir, "datasets.h5")
    with h5py.File(saving_path, "w") as hf:
        hf.create_dataset(
            "empirical_mean_for_GRUD",
            data=data_dict["train"]["empirical_mean_for_GRUD"],
        )
        save_each_set(hf, "train", data_dict["train"])
        save_each_set(hf, "val", data_dict["val"])
        save_each_set(hf, "test", data_dict["test"])
