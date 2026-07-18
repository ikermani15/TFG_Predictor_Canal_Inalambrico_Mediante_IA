import os
import numpy as np
import torch
from torch.utils.data import Dataset
from m_config import Config

class ScheduledDataset(Dataset):
    """
    Carga pares (h_est, h_real) para entrenamiento realista.
    Input al modelo: h_est (estimación ruidosa)
    Target: h_real (canal verdadero)
    """
    def __init__(self, split="train", force_preprocess=False):
        path_est  = os.path.join(Config.processed_dir, f"{split}_{Config.dataset_file_est}")
        path_real = os.path.join(Config.processed_dir, f"{split}_{Config.dataset_file}")

        if force_preprocess or not os.path.exists(path_est):
            print("Preprocesando dataset...")
            self._preprocess()

        print("Cargando:", path_est)
        print("Cargando:", path_real)

        self.H_est  = np.load(path_est)   # (T, 128, 2) — input ruidoso
        self.H_real = np.load(path_real)  # (T, 128, 2) — target limpio

        self.window = Config.window_size
        self.length = self.H_est.shape[0] - self.window - Config.N_model_pred
        print("Dataset length:", self.length)

    def _preprocess(self):
        def load_and_process(filepath):
            H = np.load(filepath)
            H = H.T
            H = np.stack([H.real, H.imag], axis=-1)
            return H

        H_est  = load_and_process(
            os.path.join(Config.data_dir, Config.dataset_file_est))
        H_real = load_and_process(
            os.path.join(Config.data_dir, Config.dataset_file))

        T = H_est.shape[0]
        train_end = int(T * Config.train_ratio)
        val_end   = int(T * (Config.train_ratio + Config.val_ratio))

        # Normalizar con la potencia de h_real del train
        power = np.mean(H_real[:train_end, ..., 0]**2 +
                        H_real[:train_end, ..., 1]**2)
        scale = np.sqrt(power + 1e-12)

        for H, name in [(H_est, Config.dataset_file_est),
                        (H_real, Config.dataset_file)]:
            H /= scale
            for sp, sl in [("train", slice(None, train_end)),
                           ("val",   slice(train_end, val_end)),
                           ("test",  slice(val_end, None))]:
                out_path = os.path.join(Config.processed_dir, f"{sp}_{name}")
                if not os.path.exists(out_path):  # no sobreescribir si ya existe
                    np.save(out_path, H[sl])
                    print(f"Guardado: {out_path}")
                else:
                    print(f"Ya existe, omitiendo: {out_path}")

        print("Dataset guardado.")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Ventana de entrada: h_est (ruidoso)
        x = self.H_est[idx : idx + self.window]
        # Target: h_real (limpio)
        y = self.H_real[idx + self.window :
                        idx + self.window + Config.N_model_pred]

        return torch.from_numpy(x).float(), torch.from_numpy(y).float()