"""
The unified dataloader for all models' dataset loading.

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

import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def parse_delta(masks, seq_len, feature_num):
    """generate deltas from masks, used in BRITS"""
    deltas = []
    for h in range(seq_len):
        if h == 0:
            deltas.append(np.zeros(feature_num))
        else:
            deltas.append(np.ones(feature_num) + (1 - masks[h]) * deltas[-1])
    return np.asarray(deltas)


def fill_with_last_observation(arr):
    """namely forward-fill nan values
    https://stackoverflow.com/questions/41190852/most-efficient-way-to-forward-fill-nan-values-in-numpy-array
    """
    mask = np.isnan(arr)
    idx = np.where(~mask, np.arange(mask.shape[1]), 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = arr[np.arange(idx.shape[0])[:, None], idx]
    out = np.nan_to_num(out)  # if nan still exists then fill with 0
    return out


class LoadDataset(Dataset):
    def __init__(self, file_path, seq_len, feature_num, model_type):
        super(LoadDataset, self).__init__()
        self.file_path = file_path
        self.seq_len = seq_len
        self.feature_num = feature_num
        self.model_type = model_type


class LoadValTestDataset(LoadDataset):
    """Loading process of val or test set"""

    def __init__(self, file_path, set_name, seq_len, feature_num, model_type):
        super(LoadValTestDataset, self).__init__(
            file_path, seq_len, feature_num, model_type
        )
        with h5py.File(self.file_path, "r") as hf:  # read data from h5 file
            self.X = hf[set_name]["X"][:]
            self.X_hat = hf[set_name]["X_hat"][:]
            self.missing_mask = hf[set_name]["missing_mask"][:]
            self.indicating_mask = hf[set_name]["indicating_mask"][:]

        # fill missing values with 0
        self.X = np.nan_to_num(self.X)
        self.X_hat = np.nan_to_num(self.X_hat)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.model_type in ["Transformer", "SAITS"]:
            sample = (
                torch.tensor(idx),
                torch.from_numpy(self.X_hat[idx].astype("float32")),
                torch.from_numpy(self.missing_mask[idx].astype("float32")),
                torch.from_numpy(self.X[idx].astype("float32")),
                torch.from_numpy(self.indicating_mask[idx].astype("float32")),
            )
        elif self.model_type in ["BRITS", "MRNN"]:
            forward = {
                "X_hat": self.X_hat[idx],
                "missing_mask": self.missing_mask[idx],
                "deltas": parse_delta(
                    self.missing_mask[idx], self.seq_len, self.feature_num
                ),
            }
            backward = {
                "X_hat": np.flip(forward["X_hat"], axis=0).copy(),
                "missing_mask": np.flip(forward["missing_mask"], axis=0).copy(),
            }
            backward["deltas"] = parse_delta(
                backward["missing_mask"], self.seq_len, self.feature_num
            )
            sample = (
                torch.tensor(idx),
                # for forward
                torch.from_numpy(forward["X_hat"].astype("float32")),
                torch.from_numpy(forward["missing_mask"].astype("float32")),
                torch.from_numpy(forward["deltas"].astype("float32")),
                # for backward
                torch.from_numpy(backward["X_hat"].astype("float32")),
                torch.from_numpy(backward["missing_mask"].astype("float32")),
                torch.from_numpy(backward["deltas"].astype("float32")),
                torch.from_numpy(self.X[idx].astype("float32")),
                torch.from_numpy(self.indicating_mask[idx].astype("float32")),
            )
        else:
            assert ValueError, f"Error model type: {self.model_type}"
        return sample

# defino esta fucncion para hacer huecos mas largos en los datos de train
def block_starts_1d(obs, rate, gap_len):
    """obs: bool [T] (True = dato real). Devuelve inicios de bloques de gap_len horas
    totalmente observadas y sin solape ni contacto entre sí."""
    T = len(obs)
    if T < gap_len:
        return []
    expected = obs.sum() * rate / gap_len
    n_blocks = int(expected) + int(np.random.random() < expected - int(expected))  # redondeo estocástico
    if n_blocks == 0:
        return []
    valid = np.convolve(obs.astype(int), np.ones(gap_len, int), "valid") == gap_len
    candidates = np.random.permutation(np.flatnonzero(valid))
    margin = 1 if gap_len > 1 else 0          # para gap 1 se comporta como máscara puntual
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

# ══════════════════════════════════════════════════════════════════════════
#  Huecos de entrenamiento realistas (longitudes empíricas + simultaneidad)
#  Duplica la lógica de data_processing_utils.add_artificial_mask(gap_model=...),
#  pero por ventana, porque el dataloader trabaja muestra a muestra.
# ══════════════════════════════════════════════════════════════════════════
class RealisticGapModel:
    """Longitudes empíricas de hueco por contaminante + P(j falta | i falta).
    Se guarda en datasets.h5 (gap_cond, gap_lengths_flat, gap_lengths_sizes) al generar el dataset."""

    def __init__(self, lengths, cond, max_gap_len):
        self.cond = np.asarray(cond, float)
        pools = [np.asarray(l, int) for l in lengths]
        self.pools = [p[p <= max_gap_len] for p in pools]   # lo que no cabe en la ventana se descarta
        self.can_seed = np.array([len(p) > 0 for p in self.pools])
        if not self.can_seed.any():
            raise ValueError(f"Ningún hueco del gap_model cabe en seq_len // 2 = {max_gap_len}.")
        # nº medio de celdas enmascaradas por evento (semilla repartida entre contaminantes con pool)
        cells = [p.mean() * (1 + self.cond[i].sum() - self.cond[i, i]) if len(p) else 0.0
                 for i, p in enumerate(self.pools)]
        self.mean_event_cells = float(np.sum(cells) / max(int(self.can_seed.sum()), 1))

    @classmethod
    def from_h5(cls, hf, max_gap_len):
        """Modelo para ENTRENAMIENTO: usa gap_train_* si existe (longitudes de train distintas de las de
        val/test, ver --train_gap_lens); si no, el mismo gap_* que val/test."""
        pre = "gap_train_" if "gap_train_cond" in hf else "gap_"
        if pre + "cond" not in hf:
            return None
        flat, sizes = hf[pre + "lengths_flat"][:], hf[pre + "lengths_sizes"][:]
        lengths = np.split(flat, np.cumsum(sizes)[:-1])
        return cls(lengths, hf[pre + "cond"][:], max_gap_len)

def realistic_gap_window(X, target_features, model, rate, rng, max_window_frac=0.5, max_retries=5):
    """X: [seq_len, F] con NaN en lo faltante real. Devuelve X_hat con huecos artificiales.
    Nº de eventos ~ Poisson(rate * celdas_observadas / celdas_medias_por_evento): la tasa se cumple
    EN MEDIA (algunas ventanas sin huecos y otras con uno largo), igual que en val/test."""
    L = X.shape[0]
    cols = list(target_features)
    P = len(cols)
    obs = ~np.isnan(X[:, cols])
    n_obs = int(obs.sum())
    X_hat = np.copy(X)
    if n_obs == 0 or not model.can_seed.any():
        return X_hat
    n_events = rng.poisson(rate * n_obs / model.mean_event_cells)
    taken = np.zeros_like(obs)
    cap = max_window_frac * n_obs
    masked = 0
    for _ in range(n_events):
        for _try in range(max_retries):
            w = (obs & ~taken).sum(0) * model.can_seed
            if w.sum() == 0:
                break
            i = int(rng.choice(P, p=w / w.sum()))
            g = int(rng.choice(model.pools[i]))
            # posiciones válidas: g celdas observadas SIN contacto (±1 paso) con huecos reales ni artificiales
            bad_i = np.convolve((taken[:, i] | ~obs[:, i]).astype(int), np.ones(3, int), "same") > 0
            valid = np.flatnonzero(np.convolve((~bad_i).astype(int), np.ones(g, int), "valid") == g)
            if len(valid) == 0:
                continue
            s = int(rng.choice(valid))
            cells = np.zeros((L, P), bool)
            for j in range(P):
                if j == i or rng.random() < model.cond[i, j]:
                    # el contaminante j solo se enmascara si TODO su tramo está libre y sin contacto con otro hueco
                    bad_j = np.convolve((taken[:, j] | ~obs[:, j]).astype(int), np.ones(3, int), "same") > 0
                    if not bad_j[s:s + g].any():
                        cells[s:s + g, j] = True
            new = int(cells.sum())
            if new == 0 or masked + new > cap:
                continue
            taken |= cells
            masked += new
            break
    rows, cs = np.nonzero(taken)
    X_hat[rows, np.asarray(cols)[cs]] = np.nan
    return X_hat


class LoadTrainDataset(LoadDataset):
    """Loading process of train set"""
    # def __init__ ha sido modificada con respecto a la original
    def __init__(self, file_path, seq_len, feature_num, model_type, masked_imputation_task,
                     artificial_missing_rate=None, gap_lens=(1,), target_features=None,
                     realistic_gaps=None, max_window_frac=0.5):
        super().__init__(file_path, seq_len, feature_num, model_type)
        self.masked_imputation_task = masked_imputation_task
        self.gap_lens = [g for g in gap_lens if g <= seq_len // 2]
        assert len(self.gap_lens) > 0, "ningún gap_len cabe en seq_len // 2"
        self.target_features = target_features
        self.realistic_gaps = realistic_gaps
        self.max_window_frac = max_window_frac
        self.gap_model = None
        with h5py.File(self.file_path, "r") as hf:
            self.X = hf["train"]["X"][:]
            if self.target_features is None and "pollutant_indices" in hf:
                self.target_features = hf["pollutant_indices"][:].tolist()
            if self.realistic_gaps is not False:      # None = autodetectar; True = exigir; False = modo antiguo
                self.gap_model = RealisticGapModel.from_h5(hf, seq_len // 2)
            if artificial_missing_rate is None:
                artificial_missing_rate = float(hf["gap_train_rate"][()]) \
                    if (self.gap_model is not None and "gap_train_rate" in hf) else 0.2
            self.artificial_missing_rate = artificial_missing_rate
        if self.target_features is None:
            self.target_features = list(range(feature_num))
        if self.realistic_gaps and self.gap_model is None:
            raise ValueError("realistic_gaps=True pero datasets.h5 no contiene gap_cond/gap_lengths_*: "
                             "regenera el dataset con --realistic_gaps.")
        if self.gap_model is not None:
            assert len(self.target_features) == len(self.gap_model.pools), \
                "target_features no coincide con las columnas del gap_model"

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        X = self.X[idx]                                   # [seq_len, feature_num]
        if self.masked_imputation_task:
            X_hat = np.copy(X)
            if self.gap_model is not None:
                rng = np.random.default_rng(np.random.randint(2**31 - 1))  # reproducible con np.random.seed
                X_hat = realistic_gap_window(X, self.target_features, self.gap_model,
                                             self.artificial_missing_rate, rng, self.max_window_frac)
            else:
                gap_len = int(np.random.choice(self.gap_lens))   # tamaño de hueco distinto en cada muestra
                for f in self.target_features:                   # solo contaminantes, eje temporal
                    for s in block_starts_1d(~np.isnan(X[:, f]), self.artificial_missing_rate, gap_len):
                        X_hat[s:s + gap_len, f] = np.nan
            missing_mask = (~np.isnan(X_hat)).astype(np.float32)
            indicating_mask = ((~np.isnan(X)) ^ (~np.isnan(X_hat))).astype(np.float32)
            X = np.nan_to_num(X)
            X_hat = np.nan_to_num(X_hat)
            # (ya no hace falta reshape: X, X_hat y las máscaras tienen forma [seq_len, feature_num])
            if self.model_type in ["Transformer", "SAITS"]:
                sample = (
                    torch.tensor(idx),
                    torch.from_numpy(X_hat.astype("float32")),
                    torch.from_numpy(missing_mask.astype("float32")),
                    torch.from_numpy(X.astype("float32")),
                    torch.from_numpy(indicating_mask.astype("float32")),
                )
            elif self.model_type in ["BRITS", "MRNN"]:
                forward = {
                    "X_hat": X_hat,
                    "missing_mask": missing_mask,
                    "deltas": parse_delta(missing_mask, self.seq_len, self.feature_num),
                }

                backward = {
                    "X_hat": np.flip(forward["X_hat"], axis=0).copy(),
                    "missing_mask": np.flip(forward["missing_mask"], axis=0).copy(),
                }
                backward["deltas"] = parse_delta(
                    backward["missing_mask"], self.seq_len, self.feature_num
                )
                sample = (
                    torch.tensor(idx),
                    # for forward
                    torch.from_numpy(forward["X_hat"].astype("float32")),
                    torch.from_numpy(forward["missing_mask"].astype("float32")),
                    torch.from_numpy(forward["deltas"].astype("float32")),
                    # for backward
                    torch.from_numpy(backward["X_hat"].astype("float32")),
                    torch.from_numpy(backward["missing_mask"].astype("float32")),
                    torch.from_numpy(backward["deltas"].astype("float32")),
                    torch.from_numpy(X.astype("float32")),
                    torch.from_numpy(indicating_mask.astype("float32")),
                )
            else:
                assert ValueError, f"Error model type: {self.model_type}"
        else:
            # if training without masked imputation task, then there is no need to artificially mask out observed values
            missing_mask = (~np.isnan(X)).astype(np.float32)
            X = np.nan_to_num(X)
            if self.model_type in ["Transformer", "SAITS"]:
                sample = (
                    torch.tensor(idx),
                    torch.from_numpy(X.astype("float32")),
                    torch.from_numpy(missing_mask.astype("float32")),
                )
            elif self.model_type in ["BRITS", "MRNN"]:
                forward = {
                    "X": X,
                    "missing_mask": missing_mask,
                    "deltas": parse_delta(missing_mask, self.seq_len, self.feature_num),
                }
                backward = {
                    "X": np.flip(forward["X"], axis=0).copy(),
                    "missing_mask": np.flip(forward["missing_mask"], axis=0).copy(),
                }
                backward["deltas"] = parse_delta(
                    backward["missing_mask"], self.seq_len, self.feature_num
                )
                sample = (
                    torch.tensor(idx),
                    # for forward
                    torch.from_numpy(forward["X"].astype("float32")),
                    torch.from_numpy(forward["missing_mask"].astype("float32")),
                    torch.from_numpy(forward["deltas"].astype("float32")),
                    # for backward
                    torch.from_numpy(backward["X"].astype("float32")),
                    torch.from_numpy(backward["missing_mask"].astype("float32")),
                    torch.from_numpy(backward["deltas"].astype("float32")),
                )
            else:
                assert ValueError, f"Error model type: {self.model_type}"
        return sample


class LoadDataForImputation(LoadDataset):
    """Load all data for imputation, we don't need do any artificial mask here,
    just input original data into models and let them impute missing values"""

    def __init__(self, file_path, set_name, seq_len, feature_num, model_type):
        super(LoadDataForImputation, self).__init__(
            file_path, seq_len, feature_num, model_type
        )
        with h5py.File(self.file_path, "r") as hf:  # read data from h5 file
            self.X = hf[set_name]["X"][:]
        self.missing_mask = (~np.isnan(self.X)).astype(np.float32)
        self.X = np.nan_to_num(self.X)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.model_type in ["Transformer", "SAITS"]:
            sample = (
                torch.tensor(idx),
                torch.from_numpy(self.X[idx].astype("float32")),
                torch.from_numpy(self.missing_mask[idx].astype("float32")),
            )
        elif self.model_type in ["BRITS", "MRNN"]:
            forward = {
                "X": self.X[idx],
                "missing_mask": self.missing_mask[idx],
                "deltas": parse_delta(
                    self.missing_mask[idx], self.seq_len, self.feature_num
                ),
            }

            backward = {
                "X": np.flip(forward["X"], axis=0).copy(),
                "missing_mask": np.flip(forward["missing_mask"], axis=0).copy(),
            }
            backward["deltas"] = parse_delta(
                backward["missing_mask"], self.seq_len, self.feature_num
            )
            sample = (
                torch.tensor(idx),
                # for forward
                torch.from_numpy(forward["X"].astype("float32")),
                torch.from_numpy(forward["missing_mask"].astype("float32")),
                torch.from_numpy(forward["deltas"].astype("float32")),
                # for backward
                torch.from_numpy(backward["X"].astype("float32")),
                torch.from_numpy(backward["missing_mask"].astype("float32")),
                torch.from_numpy(backward["deltas"].astype("float32")),
            )
        else:
            assert ValueError, f"Error model type: {self.model_type}"
        return sample


class UnifiedDataLoader:
    def __init__(
        self,
        dataset_path,
        seq_len,
        feature_num,
        model_type,
        batch_size=1024,
        num_workers=4,
        masked_imputation_task=False,
        artificial_missing_rate=None,
        gap_lens=(1,),
        realistic_gaps=None,
    ):
        """
        dataset_path: path of directory storing h5 dataset;
        seq_len: sequence length, i.e. time steps;
        feature_num: num of features, i.e. feature dimensionality;
        batch_size: size of mini batch;
        num_workers: num of subprocesses for data loading;
        model_type: model type, determine returned values;
        masked_imputation_task: whether to return data for masked imputation task, only for training/validation sets;
        artificial_missing_rate / gap_lens: máscara de entrenamiento (modo antiguo);
        realistic_gaps: None = usar el gap_model de datasets.h5 si existe (y su tasa gap_train_rate), True = exigirlo,
        False = modo antiguo; en modo realista se ignora gap_lens;
        """
        self.dataset_path = os.path.join(dataset_path, "datasets.h5")
        self.seq_len = seq_len
        self.feature_num = feature_num
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.model_type = model_type
        self.masked_imputation_task = masked_imputation_task
        self.artificial_missing_rate = artificial_missing_rate
        self.gap_lens = gap_lens
        self.realistic_gaps = realistic_gaps

        self.train_dataset, self.train_loader, self.train_set_size = None, None, None
        self.val_dataset, self.val_loader, self.val_set_size = None, None, None
        self.test_dataset, self.test_loader, self.test_set_size = None, None, None

    def get_train_val_dataloader(self):
        self.train_dataset = LoadTrainDataset(
            self.dataset_path,
            self.seq_len,
            self.feature_num,
            self.model_type,
            self.masked_imputation_task,
            artificial_missing_rate=self.artificial_missing_rate,
            gap_lens=self.gap_lens,
            realistic_gaps=self.realistic_gaps,
        )
        self.val_dataset = LoadValTestDataset(
            self.dataset_path, "val", self.seq_len, self.feature_num, self.model_type
        )
        self.train_set_size = self.train_dataset.__len__()
        self.val_set_size = self.val_dataset.__len__()
        self.train_loader = DataLoader(
            self.train_dataset,
            self.batch_size,
            shuffle=True, #las secuencias se mezclan, pero los instantes temporales dentro de una propia secuencia no se desordenan 
            num_workers=self.num_workers,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        return self.train_loader, self.val_loader

    def get_test_dataloader(self):
        self.test_dataset = LoadValTestDataset(
            self.dataset_path, "test", self.seq_len, self.feature_num, self.model_type
        )
        self.test_set_size = self.test_dataset.__len__()
        self.test_loader = DataLoader(
            self.test_dataset,
            self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        return self.test_loader

    def prepare_dataloader_for_imputation(self, set_name):
        data_for_imputation = LoadDataForImputation(
            self.dataset_path, set_name, self.seq_len, self.feature_num, self.model_type
        )
        dataloader_for_imputation = DataLoader(
            data_for_imputation, self.batch_size, shuffle=False
        )
        return dataloader_for_imputation

    def prepare_all_data_for_imputation(self):
        train_set_for_imputation = self.prepare_dataloader_for_imputation("train")
        val_set_for_imputation = self.prepare_dataloader_for_imputation("val")
        test_set_for_imputation = self.prepare_dataloader_for_imputation("test")
        return train_set_for_imputation, val_set_for_imputation, test_set_for_imputation
