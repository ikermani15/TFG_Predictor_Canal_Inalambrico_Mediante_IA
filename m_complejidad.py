from thop import profile
import torch
from m_model import CNNLSTM
#from m_config import Config
from m_configNIST import Config

model = CNNLSTM()
# Input de ejemplo con la shape correcta
x = torch.randn(1, Config.window_size, Config.taps, Config.channels)
flops, params = profile(model, inputs=(x,))
print(f"FLOPs  : {flops/1e6:.2f} M")
print(f"Params : {params/1e3:.2f} K")