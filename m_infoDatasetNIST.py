'''
import h5py
import numpy as np

with h5py.File("data/NIST_Samples.mat", "r") as f:
    def print_structure(name, obj):
        if hasattr(obj, 'shape'):
            print(f"  {name}: shape={obj.shape}, dtype={obj.dtype}")
        else:
            print(f"  {name}/")
    
    f.visititems(print_structure)
'''
'''
import h5py
import numpy as np

with h5py.File("data/NIST_Samples.mat", "r") as f:
    data = f["h_AAplant_2G"]
    H = data["real"][:] + 1j * data["imag"][:]

print(f"Shape: {H.shape}")
print(f"NaNs totales: {np.isnan(H).sum()}")
print(f"NaNs por tap (primeros 10): {np.isnan(H[:, :10]).sum(axis=0)}")
print(f"Taps con más del 50% NaN: {(np.isnan(H).mean(axis=0) > 0.5).sum()}")
print(f"Taps con más del 90% NaN: {(np.isnan(H).mean(axis=0) > 0.9).sum()}")

# Ver distribución temporal de NaNs
nan_por_instante = np.isnan(H).sum(axis=1)
print(f"\nInstantes sin ningún NaN: {(nan_por_instante == 0).sum()}")
print(f"Instantes con algún NaN: {(nan_por_instante > 0).sum()}")
print(f"Instantes con todos NaN: {(nan_por_instante == 128).sum()}")
'''
'''
import h5py
import numpy as np

with h5py.File("data/NIST_Samples.mat", "r") as f:
    data = f["h_AAplant_2G"]
    H = data["real"][:] + 1j * data["imag"][:]

# Ver qué taps son utilizables (menos del 10% de NaNs)
nan_ratio_por_tap = np.isnan(H).mean(axis=0)
taps_validos = np.where(nan_ratio_por_tap < 0.10)[0]
print(f"Taps con menos del 10% NaN: {len(taps_validos)}")
print(f"Rango de taps válidos: {taps_validos[0]} a {taps_validos[-1]}")

# Ver qué instantes temporales tienen todos los taps válidos completos
H_valido = H[:, taps_validos]
instantes_completos = ~np.isnan(H_valido).any(axis=1)
print(f"Instantes completamente válidos: {instantes_completos.sum()}")
print(f"Porcentaje: {instantes_completos.mean()*100:.1f}%")

# Ver si hay bloques continuos de instantes válidos
bloques = []
inicio = None
for i, valido in enumerate(instantes_completos):
    if valido and inicio is None:
        inicio = i
    elif not valido and inicio is not None:
        bloques.append((inicio, i, i - inicio))
        inicio = None
if inicio is not None:
    bloques.append((inicio, len(instantes_completos), len(instantes_completos) - inicio))

bloques_largos = [(a, b, n) for a, b, n in bloques if n > 100]
print(f"\nBloques continuos con más de 100 instantes válidos: {len(bloques_largos)}")
for a, b, n in bloques_largos[:10]:
    print(f"  t={a} a t={b}: {n} instantes")
'''
'''
import numpy as np
import os

H = np.load("processed/train_h_AAplant_2G.npy")
blocks = np.load("processed/train_h_AAplant_2G_blocks.npy")

print(f"Shape H_concat: {H.shape}")
print(f"Bloques train: {len(blocks)}")

# Correlación temporal dentro de cada bloque
corrs = []
for a, b in blocks:
    blk = H[a:b, :, 0] + 1j * H[a:b, :, 1]
    if len(blk) < 2:
        continue
    h1 = blk[:-1]
    h2 = blk[1:]
    num = np.mean(h1 * np.conj(h2))
    den = np.mean(np.abs(h1)**2)
    corrs.append(np.abs(num / den))

print(f"\nCorrelación temporal media entre instantes consecutivos:")
print(f"  Media : {np.mean(corrs):.4f}")
print(f"  Min   : {np.min(corrs):.4f}")
print(f"  Max   : {np.max(corrs):.4f}")

# Ver rango de valores
print(f"\nRango de valores en H_concat:")
print(f"  Real — min: {H[...,0].min():.4f}, max: {H[...,0].max():.4f}")
print(f"  Imag — min: {H[...,1].min():.4f}, max: {H[...,1].max():.4f}")
print(f"  Potencia media: {np.mean(H[...,0]**2 + H[...,1]**2):.4f}")
'''
import numpy as np

for split in ["train", "val", "test"]:
    H = np.load(f"processed/{split}_h_AAplant_2G.npy")
    blocks = np.load(f"processed/{split}_h_AAplant_2G_blocks.npy")
    
    power = np.mean(H[...,0]**2 + H[...,1]**2)
    
    corrs = []
    for a, b in blocks:
        if b - a < 2:
            continue
        blk = H[a:b,:,0] + 1j*H[a:b,:,1]
        h1, h2 = blk[:-1], blk[1:]
        corr = np.abs(np.mean(h1*np.conj(h2)) / (np.mean(np.abs(h1)**2) + 1e-12))
        corrs.append(corr)
    
    print(f"\n{split}:")
    print(f"  Bloques: {len(blocks)}, Instantes: {sum(b-a for a,b in blocks)}")
    print(f"  Potencia media: {power:.4f}")
    print(f"  Correlación temporal media: {np.mean(corrs):.4f}")
    print(f"  Correlación min/max: {np.min(corrs):.4f} / {np.max(corrs):.4f}")