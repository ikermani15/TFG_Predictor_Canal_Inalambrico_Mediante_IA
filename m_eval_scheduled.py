import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from torch.utils.data import DataLoader
from scheduledDataset import ScheduledDataset
from m_model import CNNLSTM
from m_config import Config


def mse_loss(pred, target):
    return torch.mean((pred - target) ** 2)

def mae_loss(pred, target):
    return torch.mean(torch.abs(pred - target))

def nmse(pred, target):
    error = torch.sum((pred - target) ** 2)
    power = torch.sum(target ** 2)
    return error / (power + 1e-12)

def nmse_per_step(pred, target):
    errors = torch.sum((pred - target) ** 2, dim=(0, 2, 3))
    power  = torch.sum(target ** 2,           dim=(0, 2, 3))
    return (errors / (power + 1e-12)).cpu().numpy()


def evaluate():
    device = torch.device(Config.device if torch.cuda.is_available() else "cpu")

    # ScheduledDataset devuelve (h_est, h_real) — input ruidoso, target limpio
    test_dataset = ScheduledDataset(split="test")
    test_loader  = DataLoader(test_dataset, batch_size=Config.batch_size,
                              shuffle=False)

    # Cargar modelo entrenado con h_est y predicciones
    model_name = (f"models/model_scheduled_pmax{Config.scheduled_p_max}_N{Config.N_model_pred}_Ventana{Config.window_size}_{Config.dataset_file}.pth")

    # Cargar modelo entrenado con h_real
    #model_name = (f"models/model_{Config.dataset_file}_multistep_N{Config.N_model_pred}_Ventana{Config.window_size}.pth")

    model = CNNLSTM().to(device)
    model.load_state_dict(torch.load(model_name, map_location=device))
    model.eval()

    print(f"Modelo cargado : {model_name}")
    print(f"Input eval     : h_est  ({Config.dataset_file_est})")
    print(f"Target eval    : h_real ({Config.dataset_file})")
    print(f"Prediccion de los {Config.N_model_pred} canales siguientes\n")

    total_mse = total_mae = total_nmse = 0
    pers_mse  = pers_mae  = pers_nmse  = 0
    nmse_steps = np.zeros(Config.N_model_pred)

    all_preds = []
    all_trues = []
    all_pers  = []

    with torch.no_grad():
        for x_est, y_real in test_loader:
            x_est  = x_est.to(device)    # (B, window, 128, 2) — input ruidoso
            y_real = y_real.to(device)   # (B, N_pred, 128, 2) — target limpio

            h_last     = x_est[:, -1].unsqueeze(1)   # (B, 1, 128, 2)
            delta_pred = model(x_est)                 # (B, N_pred, 128, 2)
            h_pred     = h_last + delta_pred          # (B, N_pred, 128, 2)

            # Persistence: repite el último h_est conocido
            h_pers = h_last.expand_as(y_real)

            total_mse  += mse_loss(h_pred, y_real).item()
            total_mae  += mae_loss(h_pred, y_real).item()
            total_nmse += nmse(h_pred, y_real).item()

            pers_mse   += mse_loss(h_pers, y_real).item()
            pers_mae   += mae_loss(h_pers, y_real).item()
            pers_nmse  += nmse(h_pers, y_real).item()

            nmse_steps += nmse_per_step(h_pred, y_real)

            all_preds.append(h_pred.cpu().numpy())
            all_trues.append(y_real.cpu().numpy())
            all_pers.append(h_pers.cpu().numpy())

    n = len(test_loader)

    print("===== MODEL (input: h_est → pred: h_real) =====")
    print(f"MSE  : {total_mse/n:.6f}")
    print(f"MAE  : {total_mae/n:.6f}")
    print(f"NMSE : {total_nmse/n:.6f}")

    print("\n===== PERSISTENCE (último h_est vs h_real) =====")
    print(f"MSE  : {pers_mse/n:.6f}")
    print(f"MAE  : {pers_mae/n:.6f}")
    print(f"NMSE : {pers_nmse/n:.6f}")

    print("\n===== NMSE por paso =====")
    for k, v in enumerate(nmse_steps / n):
        print(f"  t+{k+1}: {v:.6f}")

    # ── Muestra aleatoria ──────────────────────────────────────────────────────
    all_preds = np.concatenate(all_preds)
    all_trues = np.concatenate(all_trues)
    all_pers  = np.concatenate(all_pers)

    idx  = np.random.randint(0, len(all_preds))
    step = 0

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

    # ── Plots ──────────────────────────────────────────────────────────────────
    fig1, axes1 = plt.subplots(2, 1, figsize=(12, 7))
    tag = f"scheduled_pmax{Config.scheduled_p_max}_N{Config.N_model_pred}_V{Config.window_size}"
    fig1.suptitle(f"Scheduled eval (h_est→h_real) — {Config.dataset_file}", fontsize=9)

    axes1[0].plot(np.abs(h_true_c), label="h_real (true)", linewidth=1.2)
    axes1[0].plot(np.abs(h_pred_c), "--", label="Model pred", linewidth=1.0)
    axes1[0].plot(np.abs(h_pers_c), ":",  label="Persistence (h_est)", linewidth=1.0)
    axes1[0].legend()
    axes1[0].set_title(f"Channel Magnitude — muestra {idx}, paso t+{step+1}")
    axes1[0].set_xlabel("Tap")
    axes1[0].set_ylabel("|h|")

    axes1[1].plot(err_model, "--", label=f"Model error (NMSE={nmse_model_s:.4f})")
    axes1[1].plot(err_pers,  ":",  label=f"Persistence error (NMSE={nmse_pers_s:.4f})")
    axes1[1].legend()
    axes1[1].set_title("Absolute Error per Tap")
    axes1[1].set_xlabel("Tap")
    axes1[1].set_ylabel("|error|")

    fig1.tight_layout()
    os.makedirs("res", exist_ok=True)
    path1 = f"res/eval_scheduled_{Config.dataset_file}_{tag}.png"
    fig1.savefig(path1, dpi=150)
    plt.close(fig1)
    

if __name__ == "__main__":
    evaluate()