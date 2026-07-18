import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from m_dataset import ChannelDataset
from m_model import CNNLSTM
from m_config import Config
import os

def mse_loss(pred, target):
    return torch.mean((pred - target) ** 2)

def mae_loss(pred, target):
    return torch.mean(torch.abs(pred - target))

def nmse(pred, target):
    error = torch.sum((pred - target) ** 2)
    power = torch.sum(target ** 2)
    return error / (power + 1e-12)

def nmse_per_step(pred, target):
    # NMSE para cada paso de prediccion por separado. pred/target: (B, N_model_pred, 128, 2)
    errors = torch.sum((pred - target) ** 2, dim=(0, 2, 3))   # (N_model_pred,)
    power  = torch.sum(target ** 2,           dim=(0, 2, 3))   # (N_model_pred,)
    return (errors / (power + 1e-12)).cpu().numpy()

def evaluate():
    device = torch.device(Config.device if torch.cuda.is_available() else "cpu")

    test_dataset = ChannelDataset(split=f"test")
    test_loader  = DataLoader(test_dataset, batch_size=Config.batch_size, shuffle=False)

    model = CNNLSTM().to(device)
    model.load_state_dict(torch.load(f"models/model_{Config.dataset_file}_multistep_N{Config.N_model_pred}_Ventana{Config.window_size}.pth", map_location=device))
    model.eval()

    # Acumuladores globales
    total_mse = total_mae = total_nmse = 0
    pers_mse  = pers_mae  = pers_nmse  = 0
    nmse_steps = np.zeros(Config.N_model_pred)   # NMSE por paso

    all_preds = []
    all_trues = []
    all_pers  = []

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)   # (B, 50, 128, 2)
            y = y.to(device)   # (B, N_model_pred, 128, 2)

            h_last = x[:, -1].unsqueeze(1)          # (B, 1, 128, 2)
            delta_pred = model(x)                    # (B, N_model_pred, 128, 2)
            h_pred = h_last + delta_pred             # (B, N_model_pred, 128, 2)

            # Persistence: repite h_last N_model_pred veces
            h_pers = h_last.expand_as(y)             # (B, N_model_pred, 128, 2)

            total_mse  += mse_loss(h_pred, y).item()
            total_mae  += mae_loss(h_pred, y).item()
            total_nmse += nmse(h_pred, y).item()

            pers_mse   += mse_loss(h_pers, y).item()
            pers_mae   += mae_loss(h_pers, y).item()
            pers_nmse  += nmse(h_pers, y).item()

            nmse_steps += nmse_per_step(h_pred, y)

            all_preds.append(h_pred.cpu().numpy())
            all_trues.append(y.cpu().numpy())
            all_pers.append(h_pers.cpu().numpy())

    n = len(test_loader)

    print(f"\nPrediccion de los {Config.N_model_pred} canales siguientes (multi-output directo)")
    print(f"Modelo cargado : model_{Config.dataset_file}_multistep_N{Config.N_model_pred}_Ventana{Config.window_size}.pth")
    print(f"Modelo entrenado con {Config.window_size} ventanas")

    print("\n===== MODEL =====")
    print(f"MSE  : {total_mse/n:.6f}")
    print(f"MAE  : {total_mae/n:.6f}")
    print(f"NMSE : {total_nmse/n:.6f}")

    print("\n===== PERSISTENCE =====")
    print(f"MSE  : {pers_mse/n:.6f}")
    print(f"MAE  : {pers_mae/n:.6f}")
    print(f"NMSE : {pers_nmse/n:.6f}")

    print("\n===== NMSE por paso =====")
    for k, v in enumerate(nmse_steps / n):
        print(f"  t+{k+1}: {v:.6f}")

    # ── Concatenar resultados ──────────────────────────────────────────────────
    all_preds = np.concatenate(all_preds)   # (N_test, N_model_pred, 128, 2)
    all_trues = np.concatenate(all_trues)
    all_pers  = np.concatenate(all_pers)

    # ── Elegir muestra aleatoria y paso de prediccion ─────────────────────────
    idx  = np.random.randint(0, len(all_preds))
    step = 0   # índice dentro de N_model_pred (0 = t+1, N_model_pred-1 = t+N)

    h_pred_c = all_preds[idx, step, :, 0] + 1j * all_preds[idx, step, :, 1]
    h_true_c = all_trues[idx, step, :, 0] + 1j * all_trues[idx, step, :, 1]
    h_pers_c = all_pers [idx, step, :, 0] + 1j * all_pers [idx, step, :, 1]

    err_model = np.abs(h_pred_c - h_true_c)
    err_pers  = np.abs(h_pers_c - h_true_c)

    nmse_model_s = np.sum(err_model**2) / np.sum(np.abs(h_true_c)**2)
    nmse_pers_s  = np.sum(err_pers**2)  / np.sum(np.abs(h_true_c)**2)
    print(f"\nMuestra aleatoria (idx={idx}, paso t+{step+1})")
    print(f"  NMSE modelo      : {nmse_model_s:.6f}")
    print(f"  NMSE persistence : {nmse_pers_s:.6f}")

    # ── Plot 1: muestra aleatoria ──────────────────────────────────────────────
    fig1, axes1 = plt.subplots(2, 1, figsize=(12, 7))

    axes1[0].plot(np.abs(h_true_c), label="True", linewidth=1.2)
    axes1[0].plot(np.abs(h_pred_c), "--", label="Model", linewidth=1.0)
    axes1[0].plot(np.abs(h_pers_c), ":", label="Persistence", linewidth=1.0)
    axes1[0].legend()
    axes1[0].set_title(f"Channel Magnitude — muestra {idx}, paso t+{step+1}")
    axes1[0].set_xlabel("Tap")
    axes1[0].set_ylabel("|h|")

    axes1[1].plot(err_model, "--", label=f"Model (NMSE={nmse_model_s:.4f})")
    axes1[1].plot(err_pers,  ":",  label=f"Persistence (NMSE={nmse_pers_s:.4f})")
    axes1[1].legend()
    axes1[1].set_title("Absolute Error per Tap")
    axes1[1].set_xlabel("Tap")
    axes1[1].set_ylabel("|error|")

    fig1.tight_layout()
    os.makedirs("res", exist_ok=True)
    path1 = f"res/eval_sample_{Config.dataset_file}_N{Config.N_model_pred}_Ventana{Config.window_size}.png"
    fig1.savefig(path1)
    plt.close(fig1)
    print(f"Plot 1 guardado en {path1}")

    # ── Plot 2: evolución del NMSE por paso ───────────────────────────────────
    fig2, axes2 = plt.subplots(2, 1, figsize=(10, 7))

    steps_x = np.arange(1, Config.N_model_pred + 1)
    nmse_model_steps = nmse_steps / n
    nmse_pers_mean   = pers_nmse / n

    axes2[0].plot(steps_x, nmse_model_steps, marker="o", label="Model")
    axes2[0].axhline(y=nmse_pers_mean, color="r", linestyle=":", label="Persistence (media)")
    axes2[0].legend()
    axes2[0].set_title("NMSE por paso de prediccion (escala lineal)")
    axes2[0].set_xlabel("Paso (t+k)")
    axes2[0].set_ylabel("NMSE")
    axes2[0].set_xticks(steps_x)

    axes2[1].semilogy(steps_x, nmse_model_steps, marker="o", label="Model")
    axes2[1].axhline(y=nmse_pers_mean, color="r", linestyle=":", label="Persistence (media)")
    axes2[1].legend()
    axes2[1].set_title("NMSE por paso de prediccion (escala logaritmica)")
    axes2[1].set_xlabel("Paso (t+k)")
    axes2[1].set_ylabel("NMSE (log)")
    axes2[1].set_xticks(steps_x)

    fig2.tight_layout()
    path2 = f"res/eval_nmse_steps_{Config.dataset_file}_N{Config.N_model_pred}_Ventana{Config.window_size}.png"
    fig2.savefig(path2)
    plt.close(fig2)
    print(f"Plot 2 guardado en {path2}")

if __name__ == "__main__":
    evaluate()