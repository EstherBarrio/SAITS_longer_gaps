"""
Script adaptado para generar el dataset personalizado de imputación para datos de calidad del aire de 
la estacion de Palau Reial a partir de un único CSV.
Inspirado en el benchmark de SAITS.
"""

import argparse
import os
import sys
import h5py
import numpy as np
import pickle
np.random.seed(42)

import pandas as pd
from sklearn.preprocessing import StandardScaler
from tsdb import pickle_dump

#sys.path.append("..")
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from modeling.utils import setup_logger
from dataset_generating_scripts.data_processing_utils import (
    window_truncate, add_artificial_mask, saving_into_h5, estimate_gap_model, make_gap_model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate custom air quality dataset from a single CSV")
    parser.add_argument("--file_path", help="path of the custom dataset CSV file", type=str)
    parser.add_argument(
        "--artificial_missing_rate",
        help="artificially mask out additional values for evaluation",
        type=float,
        default=0.1,
    )
    parser.add_argument("--train_missing_rate", type=float, default=None,
                    help="tasa de huecos artificiales en train; por defecto igual a --artificial_missing_rate")
    parser.add_argument("--seq_len", help="sequence length", type=int, default=24)
    parser.add_argument("--dataset_name",
        help="name of generated dataset, will be the name of saving dir",
        type=str,
        default="mi_dataset_custom",
    )
    parser.add_argument("--gap_len",
        help="length of continuous missing gaps",
        type=int,
        default=1,
    )
    parser.add_argument("--val_gap_lens", type=int, nargs="+", 
        help="gap lengths for the val set (one chosen at random per window); defaults to --gap_len", default=None)
    parser.add_argument("--saving_path", type=str, help="parent dir of generated dataset", default=".")
    parser.add_argument("--realistic_gaps", action="store_true")
    parser.add_argument("--fixed_gap_len", type=int, default=None)
    parser.add_argument("--train_gap_lens", type=int, nargs="+", default=None,
                    help="train gap lengths; val/test use --fixed_gap_len")
    parser.add_argument("--coincidence", choices=["empirical", "all", "none"], default="empirical")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.val_gap_lens is None:
        args.val_gap_lens = [args.gap_len]

    dataset_saving_dir = os.path.join(args.saving_path, args.dataset_name)
    if not os.path.exists(dataset_saving_dir):
        os.makedirs(dataset_saving_dir)

    logger = setup_logger(
        os.path.join(dataset_saving_dir + "/dataset_generating.log"),
        "Generate Custom dataset",
        mode="w",
    )
    logger.info(args)

    # 1. Leer tu dataset personalizado directamente
    logger.info(f"Reading custom dataset from {args.file_path}")
    df = pd.read_csv(args.file_path)

    # 2. Asegurarte de manejar la columna de fecha/hora (ajusta el nombre si es distinto, ej: 'datetime' o 'date_time')
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
    elif "date_time" in df.columns:
        df["datetime"] = pd.to_datetime(df["date_time"])
    else:
        raise ValueError("El dataset debe contener una columna de fecha y hora ('datetime' o 'date_time').")

    date_time = df["datetime"]
    
    # 3. Seleccionar únicamente las características numéricas (excluyendo la fecha)
    feature_cols = [col for col in df.columns if col not in ["datetime", "date_time"]]
    args.feature_names = feature_cols
    args.feature_num = len(args.feature_names)
    
    logger.info(f"Total features selected: {args.feature_num} -> {args.feature_names}")
    logger.info(
        f"Original df missing rate: "
        f"{(df[args.feature_names].isna().sum().sum() / (df.shape[0] * args.feature_num)):.3f}"
    )

    total_len = len(df)
    train_idx = int(total_len * 0.7)
    val_idx = int(total_len * 0.85)

    train_set = df.iloc[:train_idx]
    val_set = df.iloc[train_idx:val_idx]
    test_set = df.iloc[val_idx:]

    logger.info(f"Train samples: {len(train_set)}, Val samples: {len(val_set)}, Test samples: {len(test_set)}")

    scaler = StandardScaler()
    train_set_X = scaler.fit_transform(train_set.loc[:, args.feature_names])
    val_set_X = scaler.transform(val_set.loc[:, args.feature_names])
    test_set_X = scaler.transform(test_set.loc[:, args.feature_names])

    train_set_X = window_truncate(train_set_X, args.seq_len)
    val_set_X = window_truncate(val_set_X, args.seq_len)
    test_set_X = window_truncate(test_set_X, args.seq_len)

    # =========================================================================
    # 7. FILTRAR PARA QUE LA MÁSCARA ARTIFICIAL SEA SOLO PARA CONTAMINANTES
    # =========================================================================
    import numpy as np

    pollutant_keywords = ["O3", "NO2", "NO", "SO2", "CO"] 
 
    pollutant_indices = [
        i for i, col in enumerate(args.feature_names) 
        if any(keyword in col for keyword in pollutant_keywords)
    ]
    non_pollutant_indices = [
        i for i in range(len(args.feature_names)) 
        if i not in pollutant_indices
    ]
    logger.info(f"Índices de contaminantes (sí tendrán máscara artificial): {pollutant_indices}")
    logger.info(f"Índices sin máscara artificial: {non_pollutant_indices}")

    gap_model, train_gap_model = None, None
    if args.realistic_gaps:
        if args.fixed_gap_len is not None:
            assert args.fixed_gap_len <= args.seq_len // 2, "el hueco fijo debe caber en seq_len // 2"
        nan_train = train_set[args.feature_names].iloc[:, pollutant_indices].isna().to_numpy()
        base_model = estimate_gap_model(nan_train)
        gap_model = make_gap_model(base_model, fixed_len=args.fixed_gap_len, coincidence=args.coincidence)
        if args.train_gap_lens:
            assert max(args.train_gap_lens) <= args.seq_len // 2, "las longitudes de train deben caber en seq_len // 2"
            train_gap_model = make_gap_model(base_model, fixed_len=args.train_gap_lens, coincidence=args.coincidence)


    # Función auxiliar para procesar un conjunto (train, val o test) dividiendo las columnas
    def process_split_set(data_X, set_name):
        X_pollutants = data_X[:, :, pollutant_indices]
        X_others = data_X[:, :, non_pollutant_indices] if non_pollutant_indices else None

        # Llamamos a la función oficial de la librería
        gap = args.val_gap_lens if set_name == "val" else args.gap_len
        #result_dict = add_artificial_mask(X_pollutants, args.artificial_missing_rate, set_name, gap_len=gap)
        if args.realistic_gaps and set_name != "train":
            seed = args.seed + (1 if set_name == "val" else 2)   # val y test distintos
            result_dict = add_artificial_mask(
                X_pollutants, args.artificial_missing_rate, set_name,
                gap_model=gap_model, feature_idx=range(X_pollutants.shape[2]), seed=seed)
        else:
            gap = args.val_gap_lens if set_name == "val" else args.gap_len
            result_dict = add_artificial_mask(X_pollutants, args.artificial_missing_rate, set_name, gap_len=gap)

        if X_others is not None:
            others_missing_mask = (~np.isnan(X_others)).astype(np.float32)
            X_others_filled = np.nan_to_num(X_others, nan=0.0)

            # Reconstruir X común para todos los sets
            full_X = np.zeros_like(data_X)
            full_X[:, :, pollutant_indices] = result_dict["X"]
            full_X[:, :, non_pollutant_indices] = X_others_filled
            result_dict["X"] = full_X

            if set_name == "train":
                # Para train, reconstruimos la empirical_mean y el diccionario de train
                # Reconstruimos una missing_mask temporal para el cálculo de la media si fuera necesario
                full_missing_mask = np.zeros_like(data_X)
                full_missing_mask[:, :, pollutant_indices] = (~np.isnan(result_dict["X"][:, :, pollutant_indices])).astype(np.float32)
                full_missing_mask[:, :, non_pollutant_indices] = others_missing_mask
                
                # Recalcular la media empírica de GRU-D abarcando todas las columnas combinadas
                mask_all = full_missing_mask
                X_filled_all = np.nan_to_num(full_X)
                empirical_mean_for_GRUD = np.sum(mask_all * X_filled_all, axis=(0, 1)) / (np.sum(mask_all, axis=(0, 1)) + 1e-5)
                result_dict["empirical_mean_for_GRUD"] = empirical_mean_for_GRUD
            
            else:
                # Para val y test, reconstruimos también X_hat, missing_mask y indicating_mask
                others_indicating_mask = np.zeros_like(X_others, dtype=np.float32)
                
                full_X_hat = np.zeros_like(data_X)
                full_missing_mask = np.zeros_like(data_X)
                full_indicating_mask = np.zeros_like(data_X)

                full_X_hat[:, :, pollutant_indices] = result_dict["X_hat"]
                full_X_hat[:, :, non_pollutant_indices] = X_others_filled

                full_missing_mask[:, :, pollutant_indices] = result_dict["missing_mask"]
                full_missing_mask[:, :, non_pollutant_indices] = others_missing_mask

                full_indicating_mask[:, :, pollutant_indices] = result_dict["indicating_mask"]
                full_indicating_mask[:, :, non_pollutant_indices] = others_indicating_mask

                result_dict["X_hat"] = full_X_hat
                result_dict["missing_mask"] = full_missing_mask
                result_dict["indicating_mask"] = full_indicating_mask

        return result_dict

    # 2. Generar los diccionarios finales aplicando la lógica separada
    train_set_dict = process_split_set(train_set_X, "train")
    val_set_dict = process_split_set(val_set_X, "val")
    test_set_dict = process_split_set(test_set_X, "test")

    logger.info(
        f'In val set, num of artificially-masked pollutant values: {val_set_dict["indicating_mask"].sum()}'
    )
    logger.info(
        f'In test set, num of artificially-masked pollutant values: {test_set_dict["indicating_mask"].sum()}'
    )

    processed_data = {
        "train": train_set_dict,
        "val": val_set_dict,
        "test": test_set_dict,
    }

    logger.info(
        f"Feature num: {args.feature_num},\n"
        f'Sample num in train set: {len(train_set_dict["X"])}\n'
        f'Sample num in val set: {len(val_set_dict["X"])}\n'
        f'Sample num in test set: {len(test_set_dict["X"])}\n'
    )

    # 8. Guardar en formato H5 y serializar el escalador
    saving_into_h5(dataset_saving_dir, processed_data, classification_dataset=False)
    with h5py.File(os.path.join(dataset_saving_dir, "datasets.h5"), "a") as hf:
        hf.create_dataset("pollutant_indices", data=np.array(pollutant_indices))
        if gap_model is not None:
            hf.create_dataset("gap_cond", data=gap_model["cond"])
            hf.create_dataset("gap_lengths_flat", data=np.concatenate(gap_model["lengths"]))
            hf.create_dataset("gap_lengths_sizes", data=np.array([len(l) for l in gap_model["lengths"]]))
            hf.create_dataset("gap_train_rate",
                  data=args.train_missing_rate if args.train_missing_rate is not None
                  else args.artificial_missing_rate)
        if train_gap_model is not None:
            hf.create_dataset("gap_train_cond", data=train_gap_model["cond"])
            hf.create_dataset("gap_train_lengths_flat", data=np.concatenate(train_gap_model["lengths"]))
            hf.create_dataset("gap_train_lengths_sizes", data=np.array([len(l) for l in train_gap_model["lengths"]]))
    #pickle_dump(scaler, os.path.join(dataset_saving_dir, 'scaler'))
    with open(os.path.join(dataset_saving_dir, "scaler"), "wb") as f:
        pickle.dump(scaler, f)
    logger.info(f"All done. Saved to {dataset_saving_dir}.")
