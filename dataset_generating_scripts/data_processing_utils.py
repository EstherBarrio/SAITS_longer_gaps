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

# ══════════════════════════════════════════════════════════════════════════
#  Huecos de longitud fija (modo anterior, sin cambios)
# ══════════════════════════════════════════════════════════════════════════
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

# ══════════════════════════════════════════════════════════════════════════
#  Huecos realistas: longitudes empíricas + coincidencia entre contaminantes
# ══════════════════════════════════════════════════════════════════════════
def _run_lengths(is_nan):
    """Longitudes (en pasos) de las rachas consecutivas de True en un vector booleano. True son huecos, False son datos reales."""
    is_nan = np.asarray(is_nan, bool)
    if not is_nan.any():
        return np.array([], dtype=int)
    padded = np.concatenate([[False], is_nan, [False]]).astype(int) #se añaden falsos extremos al inicio y al final para detectar los cambios de estado
    d = np.diff(padded) # 1 cuando empieza una racha de True, -1 cuando termina
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return (ends - starts).astype(int) # longitudes de las rachas de True (huecos)


def estimate_gap_model(nan_mask):
    """Estima el modelo de huecos a partir de la serie continua REAL (sin enventanar).
    Usar solo el tramo de entrenamiento para no filtrar información de val/test.

    Parameters
    --------
    nan_mask : bool array [T, P]. True = dato faltante. Columnas = contaminantes,
               en el MISMO orden que `feature_idx` de add_artificial_mask.

    Returns
    -------
    dict con
      "lengths": lista de P arrays con las longitudes empíricas de hueco de cada contaminante
      "cond":    matriz PxP, cond[i, j] = P(j falta | i falta) a nivel horario
    """
    nan_mask = np.asarray(nan_mask, bool)
    P = nan_mask.shape[1]
    lengths = [_run_lengths(nan_mask[:, p]) for p in range(P)]
    m = nan_mask.astype(float)
    joint = m.T @ m                                   # horas en que faltan i y j a la vez
    cond = joint / np.maximum(m.sum(0)[:, None], 1)   # fila i: P(j | i)
    np.fill_diagonal(cond, 1.0)
    return {"lengths": lengths, "cond": cond}

def make_gap_model(gap_model, fixed_len=None, coincidence="empirical"):
    """Variante controlada del modelo estimado con estimate_gap_model.

    fixed_len   : None → longitudes empíricas; int → todos los huecos miden exactamente fixed_len;
                  lista → cada hueco mide una de esas longitudes, elegida al azar.
    coincidence : "empirical" → P(j falta | i falta) de los datos reales;
                  "all"       → todos los contaminantes fallan siempre a la vez;
                  "none"      → cada contaminante falla de forma independiente.
    """
    P = len(gap_model["lengths"])
    if fixed_len is None:
        lengths = gap_model["lengths"]
    else:                                              # int o lista de enteros (uno al azar por evento)
        lens = np.atleast_1d(fixed_len).astype(int)
        lengths = [lens.copy() for _ in range(P)]    
        
    if coincidence == "empirical":
        cond = np.asarray(gap_model["cond"], float)
    elif coincidence == "all":
        cond = np.ones((P, P))
    elif coincidence == "none":
        cond = np.eye(P)
    else:
        raise ValueError("coincidence debe ser 'empirical', 'all' o 'none'")
    return {"lengths": lengths, "cond": cond}


def _inject_realistic_gaps(X, rate, gap_model, feature_idx, max_gap_len, max_window_frac, max_tries, rng):
    """Devuelve X_hat con huecos artificiales. Cada 'evento' elige una ventana al azar, un
    contaminante semilla, una longitud del pool empírico y una posición; el resto de
    contaminantes se enmascaran en el mismo tramo con probabilidad cond[semilla, j].

    El presupuesto (rate) es GLOBAL sobre todo el conjunto, no por ventana: así los huecos
    largos y simultáneos caben (algunas ventanas quedan sin huecos y otras con uno largo),
    en vez de recortarse artificialmente hacia huecos cortos."""
    N, L, _ = X.shape
    feature_idx = list(feature_idx)
    P = len(feature_idx)
    pools = [np.asarray(l, int) for l in gap_model["lengths"]]
    cond = np.asarray(gap_model["cond"], float)
    assert len(pools) == P and cond.shape == (P, P), "gap_model no encaja con feature_idx"

    max_gap_len = max(1, min(L - 2, max_gap_len if max_gap_len is not None else L // 2))
    pools = [p[p <= max_gap_len] for p in pools]       # lo que no cabe en una ventana se descarta
    can_seed = np.array([len(p) > 0 for p in pools])

    obs = ~np.isnan(X[:, :, feature_idx])              # [N, L, P]
    taken = np.zeros_like(obs)                         # celdas enmascaradas artificialmente
    n_obs_win = obs.sum((1, 2))
    target = rate * obs.sum()
    cap = max_window_frac * n_obs_win                  # tope de celdas enmascaradas por ventana
    masked = 0
    win_masked = np.zeros(N, int)
    wins = np.flatnonzero(n_obs_win > 0)
    if len(wins) == 0 or not can_seed.any():
        return np.copy(X)

    for _ in range(max_tries):
        if masked >= target:
            break
        n = int(rng.choice(wins))
        w = obs[n].sum(0) * can_seed
        if w.sum() == 0:
            continue
        i = rng.choice(P, p=w / w.sum())
        g = int(rng.choice(pools[i]))
        # posiciones válidas: g celdas observadas SIN contacto (±1 paso) con huecos reales ni artificiales
        bad_i = np.convolve((taken[n, :, i] | ~obs[n, :, i]).astype(int), np.ones(3, int), "same") > 0
        valid = np.flatnonzero(np.convolve((~bad_i).astype(int), np.ones(g, int), "valid") == g)
        if len(valid) == 0:
            continue
        s = int(rng.choice(valid))
        cells = np.zeros((L, P), bool)
        for j in range(P):
            if j == i or rng.random() < cond[i, j]:
                # el contaminante j solo se enmascara si TODO su tramo está libre y sin contacto con otro hueco
                bad_j = np.convolve((taken[n, :, j] | ~obs[n, :, j]).astype(int), np.ones(3, int), "same") > 0
                if not bad_j[s:s + g].any():
                    cells[s:s + g, j] = True
        new = int(cells.sum())
        if new == 0 or win_masked[n] + new > cap[n]:
            continue
        taken[n] |= cells
        win_masked[n] += new
        masked += new

    X_hat = np.copy(X)
    nn, tt, pp = np.nonzero(taken)
    X_hat[nn, tt, np.asarray(feature_idx)[pp]] = np.nan
    return X_hat


def add_artificial_mask(X, artificial_missing_rate, set_name, gap_len=1,
                        gap_model=None, feature_idx=None, max_gap_len=None,
                        max_window_frac=0.5, max_tries=None, seed=None):
    """Añade huecos artificiales a val/test (en train solo calcula la media empírica).

    Modos
    -----
    * gap_model=None  → modo anterior: gap_len int, o lista de enteros (uno al azar por ventana),
                        aplicado a todas las features, de forma independiente.
    * gap_model=dict  → modo realista (ver estimate_gap_model): longitudes tomadas de la
                        distribución empírica de cada contaminante y huecos simultáneos entre
                        contaminantes según P(j falta | i falta). La tasa es global (todo el
                        conjunto), no por ventana.

    Parameters
    ----------
    X : [N, L, F] con NaN en los datos reales faltantes.
    artificial_missing_rate : fracción (aprox.) de celdas observadas de los contaminantes a enmascarar.
    feature_idx : índices (en el eje F) de los contaminantes, en el mismo orden que las
                  columnas con las que se estimó gap_model. Obligatorio en modo realista.
    max_gap_len : longitud máxima de hueco (por defecto L//2); los huecos reales más largos
                  no caben en una ventana y se descartan del pool.
    max_window_frac : máximo de celdas observadas de contaminantes que puede enmascararse en una
                      misma ventana (por defecto 0.5), para dejar contexto al modelo.
    max_tries : intentos máximos de colocar eventos (por defecto, 50 por cada evento esperado).
    seed : semilla para reproducibilidad del modo realista.
    """
    sample_num, seq_len, feature_num = X.shape
    if set_name == "train":
        mask = (~np.isnan(X)).astype(np.float32)
        empirical_mean_for_GRUD = np.sum(mask * np.nan_to_num(X), axis=(0, 1)) / np.sum(mask, axis=(0, 1))
        return {"X": X, "empirical_mean_for_GRUD": empirical_mean_for_GRUD}

    if gap_model is not None:
        if feature_idx is None:
            raise ValueError("En modo realista hay que pasar feature_idx (columnas de los contaminantes).")
        rng = np.random.default_rng(seed)
        if max_tries is None:
            max_tries = 50 * int(np.sum(~np.isnan(X[:, :, list(feature_idx)])) * artificial_missing_rate / 2 + 10)
        X_hat = _inject_realistic_gaps(X, artificial_missing_rate, gap_model, feature_idx,
                                       max_gap_len, max_window_frac, max_tries, rng)
    else:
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
