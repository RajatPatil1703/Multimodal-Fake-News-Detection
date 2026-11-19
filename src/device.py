import torch

# Require NVIDIA GPU
if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU is unavailable. "
        "Please check your NVIDIA driver and PyTorch installation."
    )

# GPU device
DEVICE = torch.device("cuda:0")

# GPU information
GPU_NAME = torch.cuda.get_device_name(0)
GPU_MEMORY = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

# Mixed precision configuration
USE_AMP = True

print("\n===================================")
print("       GPU CONFIGURATION")
print("===================================")
print("Device:", DEVICE)
print("GPU:", GPU_NAME)
print(f"GPU Memory: {GPU_MEMORY:.2f} GB")
print("Mixed Precision:", USE_AMP)
print("CUDA Version:", torch.version.cuda)
print("===================================\n")


def get_device():
    return DEVICE


def clear_gpu_memory():
    torch.cuda.empty_cache()


def show_gpu_memory():
    allocated = torch.cuda.memory_allocated(DEVICE) / (1024 ** 2)
    reserved = torch.cuda.memory_reserved(DEVICE) / (1024 ** 2)

    print(f"GPU Memory Allocated: {allocated:.2f} MB")
    print(f"GPU Memory Reserved: {reserved:.2f} MB")
