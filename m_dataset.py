import os
import numpy as np
import torch
from torch.utils.data import Dataset
from m_config import Config

class ChannelDataset(Dataset):
    def __init__(self, split="train", force_preprocess=False):
        processed_path = os.path.join(Config.processed_dir, f"{split}_{Config.dataset_file}")
        
        if force_preprocess or not os.path.exists(processed_path):
            print("Preprocesando dataset...")
            self._preprocess()

        print("Cargando:", processed_path)
        self.H = np.load(processed_path)
        self.window = Config.window_size
        self.length = self.H.shape[0] - self.window - Config.N_model_pred
        print("Dataset length:", self.length)

    # PREPROCESS
    def _preprocess(self):
        path = os.path.join(Config.data_dir, Config.dataset_file)
        print("Cargando:", path)

        H = np.load(path)
        print("Shape original:", H.shape)

        # (128 , T) -> (T , 128)
        H = H.T

        # separar real / imag
        H = np.stack([H.real, H.imag], axis=-1)

        print("Shape complejo:", H.shape)

        T = H.shape[0]

        train_end = int(T * Config.train_ratio)
        val_end = int(T * (Config.train_ratio + Config.val_ratio))

        H_train = H[:train_end]
        H_val = H[train_end:val_end]
        H_test = H[val_end:]

        # NORMALIZACIÓN
        power = np.mean(H_train[...,0]**2 + H_train[...,1]**2)
        scale = np.sqrt(power + 1e-12)

        H_train /= scale
        H_val /= scale
        H_test /= scale

        os.makedirs(Config.processed_dir, exist_ok=True)

        np.save(os.path.join(Config.processed_dir,f"train_{Config.dataset_file}"),H_train)
        np.save(os.path.join(Config.processed_dir,f"val_{Config.dataset_file}"),H_val)
        np.save(os.path.join(Config.processed_dir,f"test_{Config.dataset_file}"),H_test)

        print("Dataset guardado.")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        x = self.H[idx : idx + self.window]                          # (50, 128, 2) — igual
        y = self.H[idx + self.window : idx + self.window + Config.N_model_pred]  # (N_model_pred, 128, 2) — NUEVO (Matriz)

        return torch.from_numpy(x).float(), torch.from_numpy(y).float()

if __name__ == "__main__":
    dataset = ChannelDataset("train", force_preprocess=True)
    print("Dataset length:", len(dataset))
    x,y = dataset[0]
    print("X shape:",x.shape)
    print("y shape:",y.shape)

    # Comprobar correlación entre taps
    H = np.load(os.path.join(Config.data_dir, Config.dataset_file))
    H = H.T
    step = Config.prediction_step
    h1 = H[:-step]
    h2 = H[step:]
    num = np.mean(h1 * np.conj(h2))
    den = np.mean(np.abs(h1)**2)
    corr = np.abs(num / den)
    print("Temporal correlation:", corr)