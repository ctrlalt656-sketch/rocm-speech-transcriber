import torch

def get_hardware_info():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        has_hip = hasattr(torch.version, "hip") and torch.version.hip is not None
        return {
            "device": "cuda:0",
            "name": name,
            "is_rocm": "AMD" in name or "Instinct" in name or has_hip,
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        }
    return {"device": "cpu", "name": "CPU Emulation", "is_rocm": False, "vram_gb": 0.0}
