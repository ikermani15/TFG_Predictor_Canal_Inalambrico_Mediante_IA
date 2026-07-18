import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from torch.utils.data import DataLoader
from m_datasetNIST import NISTDataset
from m_model import CNNLSTM
#from m_configNIST import Config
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

    test_dataset = NISTDataset(split="test")
    test_loader  = DataLoader(test_dataset, batch_size=Config.batch_size,
                              shuffle=False)

    real_taps  = test_dataset.H.shape[1]
    model_path = (f"models/model_{Config.nist_var}"
                  f"_multistep_N{Config.N_model_pred}"
                  f"_Ventana{Config.window_size}.pth")

    model = CNNLSTM(taps=real_taps).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"Modelo   : {model_path}")
    print(f"Variable : {Config.nist_var}")
    print(f"Ventana  : {Config.window_size}  |  N_pred: {Config.N_model_pred}")
    print(f"Taps     : {real_taps}\n")

    total_mse = total_mae = total_nmse = 0
    pers_mse  = pers_mae  = pers_nmse  = 0
    nmse_steps = np.zeros(Config.N_model_pred)

    all_preds, all_trues, all_pers = [], [], []

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)

            h_last     = x[:, -1].unsqueeze(1)
            delta_pred = model(x)
            h_pred     = h_last + delta_pred
            h_pers     = h_last.expand_as(y)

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

    print("===== MODEL =====")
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

    nmse_m = np.sum(err_model**2) / np.sum(np.abs(h_true_c)**2)
    nmse_p = np.sum(err_pers**2)  / np.sum(np.abs(h_true_c)**2)

    print(f"\nMuestra aleatoria (idx={idx}, paso t+{step+1})")
    print(f"  NMSE modelo      : {nmse_m:.6f}")
    print(f"  NMSE persistence : {nmse_p:.6f}")

    os.makedirs("res", exist_ok=True)
    tag = f"{Config.nist_var}_N{Config.N_model_pred}_V{Config.window_size}"

    fig1, axes1 = plt.subplots(2, 1, figsize=(12, 7))
    fig1.suptitle(f"NIST eval — {Config.nist_var} — ventana {Config.window_size}", fontsize=10)

    axes1[0].plot(np.abs(h_true_c), label="True", linewidth=1.2)
    axes1[0].plot(np.abs(h_pred_c), "--", label="Model", linewidth=1.0)
    axes1[0].plot(np.abs(h_pers_c), ":", label="Persistence", linewidth=1.0)
    axes1[0].legend()
    axes1[0].set_title(f"Channel Magnitude — muestra {idx}, paso t+{step+1}")
    axes1[0].set_xlabel("Tap")
    axes1[0].set_ylabel("|h|")

    axes1[1].plot(err_model, "--", label=f"Model (NMSE={nmse_m:.4f})")
    axes1[1].plot(err_pers,  ":", label=f"Persistence (NMSE={nmse_p:.4f})")
    axes1[1].legend()
    axes1[1].set_title("Absolute Error per Tap")
    axes1[1].set_xlabel("Tap")
    axes1[1].set_ylabel("|error|")

    fig1.tight_layout()
    fig1.savefig(f"res/eval_nist_{tag}.png", dpi=150)
    plt.close(fig1)

    fig2, axes2 = plt.subplots(2, 1, figsize=(10, 7))
    fig2.suptitle(f"NMSE por paso — NIST — {Config.nist_var}", fontsize=10)
    steps_x = np.arange(1, Config.N_model_pred + 1)

    for ax, logy in zip(axes2, [False, True]):
        fn = ax.semilogy if logy else ax.plot
        fn(steps_x, nmse_steps / n, marker="o", label="Model")
        ax.axhline(y=pers_nmse/n, color="r", linestyle=":", label="Persistence")
        ax.legend()
        ax.set_xlabel("Paso (t+k)")
        ax.set_ylabel("NMSE (log)" if logy else "NMSE")
        ax.set_title("Escala logarítmica" if logy else "Escala lineal")
        ax.set_xticks(steps_x)

    fig2.tight_layout()
    fig2.savefig(f"res/eval_nist_steps_{tag}.png", dpi=150)
    plt.close(fig2)
    print(f"\nPlots guardados en res/")


if __name__ == "__main__":
    evaluate()