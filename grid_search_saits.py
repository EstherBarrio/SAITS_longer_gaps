import os
import subprocess
import configparser

# 1. Definir la ruta de tu config base y los hiperparámetros a probar
BASE_CONFIG_PATH = "configs/AirQuality_SAITS_base.ini"

# Puedes añadir o cambiar los valores que quieras testear en esta "parrilla" (Grid Search)
hyperparameter_grid = {
    "lr": [0.001, 0.0005],
    "d_model": [128, 256],
    "dropout": [0.1, 0.2]
}

def update_config_and_run(lr, d_model, dropout):
    config = configparser.ConfigParser()
    config.read(BASE_CONFIG_PATH)

    # Modificar los valores en las secciones correspondientes del .ini
    config.set("training", "lr", str(lr))
    config.set("model", "d_model", str(d_model))
    config.set("model", "dropout", str(dropout))

    # Definir un nombre único para el modelo basado en los hiperparámetros probados
    model_name = f"SAITS_lr{lr}_dm{d_model}_drop{dropout}"
    config.set("model", "model_name", model_name)

    # Guardar un archivo temporal de configuración
    temp_config_path = f"configs/temp_{model_name}.ini"
    with open(temp_config_path, "w") as configfile:
        config.write(configfile)

    print(f"\n--- [INICIANDO ENTRENAMIENTO] ---")
    print(f"Configuración: lr={lr}, d_model={d_model}, dropout={dropout}")

    # Ejecutar el script de entrenamiento de SAITS usando el config temporal
    cmd = ["python", "run_models.py", "--config_path", temp_config_path]
    try:
        subprocess.run(cmd, check=True)
        print(f"--- [FINALIZADO CON ÉXITO] ---")
    except subprocess.CalledProcessError as e:
        print(f"--- [ERROR EN EL ENTRENAMIENTO] --- {e}")
    
    # Limpiar el archivo temporal
    if os.path.exists(temp_config_path):
        os.remove(temp_config_path)

if __name__ == "__main__":
    # Generar todas las combinaciones posibles automáticamente (Grid Search)
    import itertools
    keys = hyperparameter_grid.keys()
    values = hyperparameter_grid.values()
    
    for combination in itertools.product(*values):
        params = dict(zip(keys, combination))
        update_config_and_run(
            lr=params["lr"],
            d_model=params["d_model"],
            dropout=params["dropout"]
        )