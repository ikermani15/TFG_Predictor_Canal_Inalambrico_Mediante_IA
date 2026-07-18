import torch
import os
from torch.utils.data import DataLoader
from m_datasetNIST import NISTDataset as ChannelDataset
from m_model import CNNLSTM
from m_configNIST import Config

def mse_loss(pred, target):
    return torch.mean((pred - target) ** 2)

def mae_loss(pred, target):
    return torch.mean(torch.abs(pred - target))

def nmse(pred, target):
    error = torch.sum((pred - target) ** 2)
    power = torch.sum(target ** 2)
    return error / (power + 1e-12)

def train():
    device = torch.device(Config.device if torch.cuda.is_available() else "cpu")
    train_dataset = ChannelDataset(split=f"train")
    real_taps = train_dataset.H.shape[1]   # puede ser < 128
    print(f'real_taps : {real_taps}')
    val_dataset = ChannelDataset(split=f"val")
    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.batch_size, shuffle=False)

    #print("Dataset length:", train_dataset.length)

    model = CNNLSTM(
        taps=real_taps,   # usar taps reales del dataset
        channels=Config.channels,
        cnn_channels=Config.cnn_channels,
        hidden_size=Config.hidden_size,
        num_layers=Config.num_layers,
        dropout=Config.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=Config.lr, weight_decay=1e-5)

    patience          = 8
    epochs_sin_mejora = 0
    best_nmse = float("inf")

    os.makedirs("models", exist_ok=True)

    for epoch in range(Config.num_epochs):
        model.train()

        train_mse = train_mae = train_nmse = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            delta_pred = model(x)

            h_last = x[:, -1].unsqueeze(1)          # (B, 1, 128, 2)
            delta_true = y - h_last                  # broadcast → (B, N_model_pred, 128, 2)

            loss = mse_loss(delta_pred, delta_true)  # promedia sobre todos los pasos

            loss.backward()
            optimizer.step()

            h_pred = h_last + delta_pred

            train_mse += mse_loss(h_pred, y).item()
            train_mae += mae_loss(h_pred, y).item()
            train_nmse += nmse(h_pred, y).item()

        n = len(train_loader)

        train_mse /= n
        train_mae /= n
        train_nmse /= n

        # VALIDATION
        model.eval()

        val_mse = val_mae = val_nmse = 0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)

                delta_pred = model(x)

                h_last = x[:, -1].unsqueeze(1)   # (B, 1, 128, 2)
                h_pred = h_last + delta_pred     # broadcast → (B, N_model_pred, 128, 2)

                val_mse += mse_loss(h_pred, y).item()
                val_mae += mae_loss(h_pred, y).item()
                val_nmse += nmse(h_pred, y).item()

        n = len(val_loader)

        val_mse /= n
        val_mae /= n
        val_nmse /= n

        print(f"\nEpoch {epoch+1}/{Config.num_epochs}")
        print(f"Train - MSE {train_mse:.6f} | NMSE {train_nmse:.6f} | MAE {train_mae:.6f}")
        print(f"Val   - MSE {val_mse:.6f} | NMSE {val_nmse:.6f} | MAE {val_mae:.6f}")

        if val_nmse < best_nmse:
            best_nmse         = val_nmse
            epochs_sin_mejora = 0
            torch.save(model.state_dict(),
                    f"models/model_{Config.nist_var}"
                    f"_multistep_N{Config.N_model_pred}"
                    f"_Ventana{Config.window_size}.pth")
            print("Modelo guardado (mejor NMSE)")
        else:
            epochs_sin_mejora += 1
            if epochs_sin_mejora >= patience:
                print(f"\nEarly stopping en época {epoch+1} "
                    f"(sin mejora en {patience} épocas)")
                break

    print("\nEntrenamiento finalizado")

if __name__ == "__main__":
    train()