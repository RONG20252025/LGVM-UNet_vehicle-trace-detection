import sys
print("Python:", sys.version)

try:
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA version:", torch.version.cuda)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
except ImportError as e:
    print("torch NOT found:", e)

deps = [
    "nibabel", "h5py", "tqdm", "visdom", "dominate",
    "skimage", "scipy", "numpy", "PIL", "cv2",
    "torchvision", "pandas"
]

print("\n--- Dependency Check ---")
for dep in deps:
    try:
        m = __import__(dep)
        ver = getattr(m, "__version__", "ok")
        print(f"  [OK] {dep} = {ver}")
    except ImportError:
        print(f"  [MISSING] {dep}")
