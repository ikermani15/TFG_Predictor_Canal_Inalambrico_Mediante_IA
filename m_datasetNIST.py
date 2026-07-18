import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from m_configNIST import Config


class NISTDataset(Dataset):
    def __init__(self, split="train", force_preprocess=False):
        processed_path = os.path.join(
            Config.processed_dir,
            f"{split}_{Config.nist_var}.npy"
        )
        meta_path = processed_path.replace(".npy", "_blocks.npy")

        if force_preprocess or not os.path.exists(processed_path):
            print("Preprocesando dataset NIST...")
            self._preprocess()

        print("Cargando:", processed_path)
        self.H = np.load(processed_path)           # (T_valido, taps, 2)
        self.blocks = np.load(meta_path)           # (N_bloques, 2) — inicio/fin en H
        self.window = Config.window_size

        # Construir índices válidos: solo ventanas dentro del mismo bloque
        self.indices = []
        for blk_start, blk_end in self.blocks:
            blk_len = blk_end - blk_start
            max_idx = blk_len - self.window - Config.N_model_pred
            for i in range(max_idx):
                self.indices.append(blk_start + i)

        print(f"Ventanas válidas ({split}): {len(self.indices)}")

    def _preprocess(self):
        print(f"Cargando: {Config.nist_mat_path} — variable: {Config.nist_var}")

        with h5py.File(Config.nist_mat_path, "r") as f:
            data = f[Config.nist_var]
            H = data["real"][:] + 1j * data["imag"][:]

        if H.shape[0] == 241:
            H = H.T
        print(f"Shape original: {H.shape}")

        # Seleccionar taps con menos del 10% de NaNs
        nan_ratio = np.isnan(H).mean(axis=0)
        taps_validos = np.where(nan_ratio < 0.10)[0][:128]
        H = H[:, taps_validos]
        print(f"Taps seleccionados: {len(taps_validos)}")

        # Instantes válidos
        instantes_validos = ~np.isnan(H).any(axis=1)
        print(f"Instantes válidos: {instantes_validos.sum()} / {len(instantes_validos)}")

        # Extraer bloques continuos
        min_block = Config.window_size + Config.N_model_pred + 1
        bloques = []
        inicio = None
        for i, valido in enumerate(instantes_validos):
            if valido and inicio is None:
                inicio = i
            elif not valido and inicio is not None:
                if i - inicio >= min_block:
                    bloques.append((inicio, i))
                inicio = None
        if inicio is not None and len(instantes_validos) - inicio >= min_block:
            bloques.append((inicio, len(instantes_validos)))

        print(f"Bloques utilizables: {len(bloques)}")

        # Filtro de correlación ANTES de extraer datos
        bloques_filtrados = []
        for a, b in bloques:
            blk = H[a:b]
            if len(blk) < 2:
                continue
            h1, h2 = blk[:-1], blk[1:]
            corr = np.abs(np.mean(h1 * np.conj(h2))) / (np.mean(np.abs(h1)**2) + 1e-12)
            if corr >= 0.5:
                bloques_filtrados.append((a, b))

        print(f"Bloques tras filtro (corr >= 0.5): {len(bloques_filtrados)} de {len(bloques)}")
        bloques = bloques_filtrados

        # Extraer y concatenar SOLO los bloques filtrados
        H_bloques = [H[a:b] for a, b in bloques]
        H_concat_complejo = np.concatenate(H_bloques, axis=0)

        # Escala sobre magnitud compleja
        power = np.mean(np.abs(H_concat_complejo) ** 2)
        scale = np.sqrt(power + 1e-12)
        print(f"Scale calculado: {scale:.6e}")

        H_concat_complejo /= scale

        # Separar real e imag DESPUÉS de normalizar
        H_concat = np.stack(
            [H_concat_complejo.real, H_concat_complejo.imag], axis=-1
        ).astype(np.float32)

        print(f"Potencia tras normalizar: {np.mean(H_concat[...,0]**2 + H_concat[...,1]**2):.4f}")

        # Posiciones de bloques filtrados en H_concat
        posiciones = []
        cursor = 0
        for seg in H_bloques:
            posiciones.append((cursor, cursor + len(seg)))
            cursor += len(seg)
        posiciones = np.array(posiciones)

        # Split aleatorio
        np.random.seed(42)
        idx = np.random.permutation(len(posiciones))
        n = len(posiciones)
        train_end = int(n * Config.train_ratio)
        val_end   = int(n * (Config.train_ratio + Config.val_ratio))

        splits = {
            "train": posiciones[idx[:train_end]],
            "val":   posiciones[idx[train_end:val_end]],
            "test":  posiciones[idx[val_end:]]
        }

        for sp, blks in splits.items():
            total = sum(b - a for a, b in blks)
            print(f"  {sp}: {len(blks)} bloques, {total} instantes totales")

        os.makedirs(Config.processed_dir, exist_ok=True)
        for sp, blks in splits.items():
            out_data = os.path.join(Config.processed_dir,
                                    f"{sp}_{Config.nist_var}.npy")
            out_meta = out_data.replace(".npy", "_blocks.npy")
            np.save(out_data, H_concat)
            np.save(out_meta, blks)
            print(f"Guardado: {out_data}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]
        x = self.H[t : t + self.window]
        y = self.H[t + self.window : t + self.window + Config.N_model_pred]
        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


if __name__ == "__main__":
    dataset = NISTDataset("train", force_preprocess=True)
    print("Length train:", len(dataset))
    x, y = dataset[0]
    print("X shape:", x.shape)
    print("Y shape:", y.shape)

    val = NISTDataset("val")
    print("Length val:", len(val))

    test = NISTDataset("test")
    print("Length test:", len(test))