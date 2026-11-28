import torch

print("PyTorch version:",torch.__version__)
print("CUDA available:",torch.cuda.is_available())
print("Name of CUDA device:",torch.cuda.get_device_name())
print("Total Memory if CUDA Device:", torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), "GB"  )

