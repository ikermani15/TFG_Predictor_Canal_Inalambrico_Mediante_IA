import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from m_dataset import ChannelDataset
from m_model import CNNLSTM
from m_config import Config


# ── Métricas ──────────────────────────────────────────────────────────────────
def nmse_np(pred, target):
    """NMSE sobre arrays numpy complejos (taps,)"""
    err   = np.sum(np.abs(pred - target) ** 2)
    power = np.sum(np.abs(target) ** 2)
    return err / (power + 1e-12)

def nmse_batch_np(pred, target):
    """NMSE sobre arrays numpy (B, taps, 2) → escalar"""
    pred_c   = pred[..., 0]   + 1j * pred[..., 1]
    target_c = target[..., 0] + 1j * target[..., 1]
    err   = np.sum(np.abs(pred_c - target_c) ** 2)
    power = np.sum(np.abs(target_c) ** 2)
    return err / (power + 1e-12)


# ── Simulación de cadena de predicción ───────────────────────────────────────
def predict_chain(H, model, device, window, N_pred, M_real):
    """
    Simula el esquema: M_real canales reales → N_pred predichos → M_real reales → ...
    Arranca con una ventana inicial completamente real.

    H        : (T, 128, 2)
    Devuelve : H_out    (T, 128, 2)  canales reales o predichos según corresponde
               is_real  (T,) bool    True = canal real, False = predicho
    """
    T      = H.shape[0]
    H_out  = H.copy()
    is_real = np.ones(T, dtype=bool)

    win = H[:window].copy()   # ventana inicial real
    t   = window

    while t < T:
        # ── bloque predicho ──────────────────────────────────────────────────
        x = torch.from_numpy(win).unsqueeze(0).float().to(device)
        with torch.no_grad():
            delta = model(x)[0].cpu().numpy()   # (N_pred, 128, 2)

        h_last = win[-1]
        block  = h_last[None] + delta           # (N_pred, 128, 2)

        for k in range(N_pred):
            if t + k >= T:
                break
            H_out[t + k]   = block[k]
            is_real[t + k] = False

        t += N_pred
        if t >= T:
            break

        # ── bloque real ──────────────────────────────────────────────────────
        for _ in range(M_real):
            if t >= T:
                break
            win = np.roll(win, -1, axis=0)
            win[-1] = H[t]       # canal real entra en la ventana
            # is_real[t] ya es True
            t += 1

    return H_out, is_real


# ── Evaluación global sobre test.npy ─────────────────────────────────────────
def evaluate_global(H, model, device, window, N_pred, M_real, num_trials):
    """
    Divide test.npy en num_trials bloques independientes (cada uno con ventana
    inicial real limpia). Calcula NMSE medio en cada posición dentro del ciclo
    (N_pred posiciones predichas + M_real reales).

    Devuelve:
      nmse_by_pos   (N_pred + M_real,)  NMSE medio en cada posición del ciclo
      nmse_pers_pos (N_pred + M_real,)  ídem para persistence
      nmse_global_model   escalar       NMSE global sobre todas las predicciones
      nmse_global_pers    escalar       ídem persistence
    """
    cycle   = N_pred + M_real
    T       = H.shape[0]

    # Acumuladores por posición dentro del ciclo
    nmse_sum      = np.zeros(cycle)
    nmse_pers_sum = np.zeros(cycle)
    counts        = np.zeros(cycle, dtype=int)

    # Para NMSE global
    all_err_model = 0.0
    all_err_pers  = 0.0
    all_power     = 0.0

    block_size = window + cycle * 10   # cada trial cubre 10 ciclos completos

    rng = np.random.default_rng(42)

    for _ in range(num_trials):
        # Punto de inicio aleatorio con suficiente margen
        if T - block_size < 1:
            start = 0
        else:
            start = rng.integers(0, T - block_size)

        H_block = H[start : start + block_size]

        H_out, is_real = predict_chain(
            H_block, model, device, window, N_pred, M_real
        )

        # Recorrer el bloque y acumular por posición en el ciclo
        t   = window
        pos = 0   # posición dentro del ciclo actual

        while t < len(H_block):
            h_pred_c = H_out[t, :, 0]   + 1j * H_out[t, :, 1]
            h_true_c = H_block[t, :, 0] + 1j * H_block[t, :, 1]
            h_pers_c = H_block[t-1, :, 0] + 1j * H_block[t-1, :, 1]  # persistence = t-1

            err_m = np.sum(np.abs(h_pred_c - h_true_c) ** 2)
            err_p = np.sum(np.abs(h_pers_c - h_true_c) ** 2)
            pw    = np.sum(np.abs(h_true_c) ** 2)

            nmse_sum[pos]      += err_m / (pw + 1e-12)
            nmse_pers_sum[pos] += err_p / (pw + 1e-12)
            counts[pos]        += 1

            # Acumulado global (solo posiciones predichas)
            if not is_real[t]:
                all_err_model += err_m
                all_err_pers  += err_p
                all_power     += pw

            pos = (pos + 1) % cycle
            t  += 1

    counts = np.maximum(counts, 1)
    nmse_by_pos   = nmse_sum      / counts
    nmse_pers_pos = nmse_pers_sum / counts

    nmse_global_model = all_err_model / (all_power + 1e-12)
    nmse_global_pers  = all_err_pers  / (all_power + 1e-12)

    return nmse_by_pos, nmse_pers_pos, nmse_global_model, nmse_global_pers


# ── Evaluación local (una ventana aleatoria) ──────────────────────────────────
def evaluate_local(H, model, device, window, N_pred, M_real, prediction_horizon):
    """
    Elige un punto aleatorio en test y predice prediction_horizon pasos hacia
    adelante usando el esquema M_real/N_pred. Devuelve arrays de NMSE paso a paso.
    """
    rng   = np.random.default_rng()
    start = rng.integers(0, H.shape[0] - window - prediction_horizon)

    H_local = H[start : start + window + prediction_horizon]
    H_out, is_real = predict_chain(
        H_local, model, device, window, N_pred, M_real
    )

    nmse_curve      = []
    nmse_pers_curve = []
    real_mask       = []

    for t in range(window, len(H_local)):
        h_pred_c = H_out[t, :, 0]    + 1j * H_out[t, :, 1]
        h_true_c = H_local[t, :, 0]  + 1j * H_local[t, :, 1]
        h_pers_c = H_local[t-1, :, 0] + 1j * H_local[t-1, :, 1]

        nmse_curve.append(nmse_np(h_pred_c, h_true_c))
        nmse_pers_curve.append(nmse_np(h_pers_c, h_true_c))
        real_mask.append(is_real[t])

    return (np.array(nmse_curve), np.array(nmse_pers_curve),
            np.array(real_mask), start)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    N_pred   = Config.N_pred
    M_real   = Config.M_real
    overhead = M_real / (N_pred + M_real) * 100
    window   = Config.window_size
    horizon  = Config.prediction_horizon
    trials   = Config.num_trials

    device = torch.device(Config.device if torch.cuda.is_available() else "cpu")

    # Cargar test
    test_dataset = ChannelDataset(split=f"test")
    H = test_dataset.H   # (T, 128, 2)

    # Cargar modelo
    model = CNNLSTM().to(device)
    model.load_state_dict(torch.load(f"models/model_{Config.dataset_file}_multistep_N{Config.N_model_pred}_Ventana{Config.window_size}.pth", map_location=device,))
    model.eval()

    print(f"\nModelo : model_{Config.dataset_file}_multistep_N{Config.N_model_pred}_Ventana{Config.window_size}.pth")

    # ── Cabecera consola ──────────────────────────────────────────────────────
    print("=" * 55)
    print("  Evaluación multistep — cadena de predicción")
    print("=" * 55)
    print(f"  N_pred   : {N_pred}  (canales predichos por bloque)")
    print(f"  M_real   : {M_real}  (canales reales entre bloques)")
    print(f"  Overhead : {overhead:.1f}%  (pilotos / total)")
    print(f"  Trials   : {trials}")
    print("=" * 55)

    # ── Evaluación global ─────────────────────────────────────────────────────
    print("\nEjecutando evaluación global...")
    nmse_by_pos, nmse_pers_pos, nmse_global_model, nmse_global_pers = evaluate_global(
        H, model, device, window, N_pred, M_real, trials
    )

    print("\n===== NMSE GLOBAL (solo posiciones predichas) =====")
    print(f"  Modelo      : {nmse_global_model:.6f}")
    print(f"  Persistence : {nmse_global_pers:.6f}")
    print(f"  Mejora      : x{nmse_global_pers / (nmse_global_model + 1e-12):.2f}")

    print("\n===== NMSE por posición en el ciclo =====")
    cycle = N_pred + M_real
    for pos in range(cycle):
        tipo = "REAL " if pos >= N_pred else "PRED "
        print(f"  pos {pos+1:3d} [{tipo}]: modelo={nmse_by_pos[pos]:.6f}  "
              f"pers={nmse_pers_pos[pos]:.6f}")

    # ── Evaluación local ──────────────────────────────────────────────────────
    print("\nEjecutando evaluación local (ventana aleatoria)...")
    nmse_curve, nmse_pers_curve, real_mask, start_idx = evaluate_local(
        H, model, device, window, N_pred, M_real, horizon
    )

    print(f"\n===== NMSE LOCAL (inicio en t={start_idx}) =====")
    print(f"  NMSE medio modelo      : {nmse_curve.mean():.6f}")
    print(f"  NMSE medio persistence : {nmse_pers_curve.mean():.6f}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    os.makedirs("res", exist_ok=True)
    tag = f"N{N_pred}_M{M_real}"
    config_str = (f"N_pred={N_pred}  M_real={M_real}  "
                  f"Overhead={overhead:.1f}%  |  {Config.dataset_file}")

    # -- Plot 1: NMSE local paso a paso ---------------------------------------
    steps = np.arange(1, len(nmse_curve) + 1)
    pred_steps = np.where(~real_mask)[0] + 1
    real_steps = np.where( real_mask)[0] + 1

    fig1, axes1 = plt.subplots(2, 1, figsize=(14, 8))
    fig1.suptitle(f"NMSE local — {config_str}", fontsize=10)

    for ax, logy in zip(axes1, [False, True]):
        plot_fn = ax.semilogy if logy else ax.plot
        plot_fn(steps, nmse_curve,      color="steelblue", linewidth=0.9,
                label="Model")
        plot_fn(steps, nmse_pers_curve, color="tomato",    linewidth=0.9,
                linestyle="--", label="Persistence")

        # Marcar posiciones reales con líneas verticales verdes
        for rs in real_steps:
            ax.axvline(x=rs, color="green", linewidth=0.6, alpha=0.5)

        # Añadir una sola etiqueta para la leyenda de las líneas verdes
        ax.axvline(x=real_steps[0] if len(real_steps) else 1,
                   color="green", linewidth=0.6, alpha=0.5, label="Canal real")

        ax.legend(fontsize=8)
        ax.set_xlabel("Paso (t)")
        ylabel = "NMSE (log)" if logy else "NMSE"
        ax.set_ylabel(ylabel)
        title  = "Escala logarítmica" if logy else "Escala lineal"
        ax.set_title(title)

    fig1.tight_layout()
    path1 = f"res/multistep_local_{Config.dataset_file}_{tag}_Ventana{Config.window_size}.png"
    fig1.savefig(path1, dpi=150)
    plt.close(fig1)
    print(f"\nPlot 1 guardado en {path1}")

    # -- Plot 2: NMSE global por posición en el ciclo -------------------------
    pos_labels = [f"P{i+1}" if i < N_pred else f"R{i-N_pred+1}"
                  for i in range(cycle)]
    colors_bar = ["steelblue" if i < N_pred else "green" for i in range(cycle)]

    fig2, axes2 = plt.subplots(2, 1, figsize=(max(8, cycle * 0.6 + 2), 8))
    fig2.suptitle(f"NMSE global por posición en el ciclo — {config_str}",
                  fontsize=10)

    for ax, logy in zip(axes2, [False, True]):
        bars = ax.bar(pos_labels, nmse_by_pos, color=colors_bar,
                      alpha=0.8, label="Model")
        ax.plot(pos_labels, nmse_pers_pos, color="tomato", marker="o",
                linewidth=1.2, linestyle="--", label="Persistence")

        if logy:
            ax.set_yscale("log")

        # Leyenda de colores de barras
        from matplotlib.patches import Patch
        handles = [
            Patch(color="steelblue", alpha=0.8, label="Predicho (modelo)"),
            Patch(color="green",     alpha=0.8, label="Real (piloto)"),
            plt.Line2D([0], [0], color="tomato", marker="o",
                       linestyle="--", label="Persistence"),
        ]
        ax.legend(handles=handles, fontsize=8)
        ax.set_xlabel("Posición en el ciclo")
        ylabel = "NMSE (log)" if logy else "NMSE"
        ax.set_ylabel(ylabel)
        title  = "Escala logarítmica" if logy else "Escala lineal"
        ax.set_title(title)

    fig2.tight_layout()
    path2 = f"res/multistep_global_{Config.dataset_file}_{tag}_Ventana{Config.window_size}.png"
    fig2.savefig(path2, dpi=150)
    plt.close(fig2)
    print(f"Plot 2 guardado en {path2}")


if __name__ == "__main__":
    main()