import torch
import os
import numpy as np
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


def scheduled_prob(epoch, num_epochs, p_max):
    """Sube linealmente de 0 a p_max a lo largo del entrenamiento."""
    return p_max * (epoch / max(num_epochs - 1, 1))


def build_mixed_window(x_est, model, device, p_pred):
    """
    x_est : (B, T, 128, 2) — ventana de h_est (ruidoso)
    Sustituye posiciones temporales con probabilidad p_pred
    por predicciones propias del modelo.
    Devuelve x_mixed (B, T, 128, 2).
    """
    if p_pred <= 0:
        return x_est

    x_mixed = x_est.clone()

    with torch.no_grad():
        for t in range(1, x_est.shape[1]):
            if torch.rand(1).item() < p_pred:
                inp = x_mixed[:, :t, :, :]
                if inp.shape[1] < 2:
                    continue
                delta   = model(inp)                        # (B, N_pred, 128, 2)
                h_last  = x_mixed[:, t-1, :, :]            # (B, 128, 2)
                pred_t  = h_last + delta[:, 0, :, :]       # (B, 128, 2)
                x_mixed[:, t, :, :] = pred_t

    return x_mixed


def train_scheduled():
    device = torch.device(Config.device if torch.cuda.is_available() else "cpu")

    train_dataset = ScheduledDataset(split="train")
    val_dataset   = ScheduledDataset(split="val")

    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=Config.batch_size, shuffle=False, num_workers=0)

    model = CNNLSTM(
        taps=Config.taps,
        channels=Config.channels,
        cnn_channels=Config.cnn_channels,
        hidden_size=Config.hidden_size,
        num_layers=Config.num_layers,
        dropout=Config.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=Config.lr, weight_decay=1e-5)
    best_nmse = float("inf")
    p_max     = Config.scheduled_p_max
    os.makedirs("models", exist_ok=True)

    print(f"\nEntrenamiento Scheduled (Experimento C)")
    print(f"  Input  : h_est  ({Config.dataset_file_est})")
    print(f"  Target : h_real ({Config.dataset_file})")
    print(f"  p_max  : {p_max}")

    for epoch in range(Config.num_epochs):
        p_pred = scheduled_prob(epoch, Config.num_epochs, p_max)
        model.train()

        train_mse = train_mae = train_nmse = 0.0

        for x_est, y_real in train_loader:
            x_est  = x_est.to(device)   # (B, T, 128, 2) — input ruidoso
            y_real = y_real.to(device)  # (B, N_pred, 128, 2) — target limpio

            # Mezclar h_est con predicciones propias
            x_mixed = build_mixed_window(x_est, model, device, p_pred)

            optimizer.zero_grad()

            delta_pred = model(x_mixed)                   # (B, N_pred, 128, 2)
            h_last     = x_mixed[:, -1].unsqueeze(1)      # (B, 1, 128, 2)
            delta_true = y_real - h_last
            loss       = mse_loss(delta_pred, delta_true)

            loss.backward()
            optimizer.step()

            h_pred = h_last + delta_pred
            train_mse  += mse_loss(h_pred, y_real).item()
            train_mae  += mae_loss(h_pred, y_real).item()
            train_nmse += nmse(h_pred, y_real).item()

        n = len(train_loader)
        train_mse /= n; train_mae /= n; train_nmse /= n

        # Validación (sin scheduled sampling — ventana limpia de h_est)
        model.eval()
        val_mse = val_mae = val_nmse = 0.0

        with torch.no_grad():
            for x_est, y_real in val_loader:
                x_est  = x_est.to(device)
                y_real = y_real.to(device)

                delta_pred = model(x_est)
                h_last     = x_est[:, -1].unsqueeze(1)
                h_pred     = h_last + delta_pred

                val_mse  += mse_loss(h_pred, y_real).item()
                val_mae  += mae_loss(h_pred, y_real).item()
                val_nmse += nmse(h_pred, y_real).item()

        n = len(val_loader)
        val_mse /= n; val_mae /= n; val_nmse /= n

        print(f"\nEpoch {epoch+1}/{Config.num_epochs}  [p_pred={p_pred:.3f}]")
        print(f"Train - MSE {train_mse:.6f} | NMSE {train_nmse:.6f} | " f"MAE {train_mae:.6f}")
        print(f"Val   - MSE {val_mse:.6f} | NMSE {val_nmse:.6f} | " f"MAE {val_mae:.6f}")

        if val_nmse < best_nmse:
            best_nmse = val_nmse
            model_name = (f"models/model_scheduled"
                          f"_pmax{p_max}"
                          f"_N{Config.N_model_pred}"
                          f"_Ventana{Config.window_size}"
                          f"_{Config.dataset_file}.pth")
            torch.save(model.state_dict(), model_name)
            print(f"Modelo guardado → {model_name}")

    print("\nEntrenamiento finalizado")


if __name__ == "__main__":
    train_scheduled()