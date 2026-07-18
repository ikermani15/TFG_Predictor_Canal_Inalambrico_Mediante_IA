class Config:
    # Dataset
    data_dir = "data"
    processed_dir = "processed"
    dataset_file = "TDL_D_85ns_fd1000_SNR10_h_real.npy"

    window_size = 50 #20 NIST
    taps = 128
    channels = 2

    # CNN
    cnn_channels = 32 #16 NIST

    # LSTM
    hidden_size = 128 #32 NIST
    num_layers = 2 #1 NIST
    dropout = 0.2 #0.4 NIST

    # Training
    prediction_horizon_train = 5
    batch_size = 128 #64 NIST
    lr = 5e-4 #1e-4 NIST
    num_epochs = 30 #50 NIST
    device = "cuda"

    # Split
    train_ratio = 0.7
    val_ratio = 0.15

    # Prediccion pasos a futuro
    prediction_step = 1

    # Multistep
    prediction_horizon = 100
    N_model_pred = 5
    N_pred = 5
    M_real = 50     # Igual a window_size (para probar diferentes ventanas de reales)
    num_trials = 400
    overhead = (M_real / (N_pred + M_real)) * 100

    # Scheduled Training
    scheduled_p_max = 0.5 # Probabilidad máxima de usar predicción propia
    dataset_file_est = "TDL_D_85ns_fd1000_SNR10_h_est.npy"

    # NIST
    nist_mat_path = "data/NIST_Samples.mat"
    nist_var      = "h_AAplant_2G"   # cambiar para cada recorrido/frecuencia
    nist_taps     = 128