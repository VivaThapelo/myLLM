import torch
import time

device = "cuda"

a = torch.randn(4096, 4096, device=device, dtype=torch.float16)
b = torch.randn(4096, 4096, device=device, dtype=torch.float16)

for _ in range(10):
    c = torch.matmul(a, b)

torch.cuda.synchronize()
start = time.time()

for _ in range(100):
    c = torch.matmul(a, b)

torch.cuda.synchronize()
elapsed = time.time() - start

print("GPU:", torch.cuda.get_device_name(0))
print("Time:", elapsed)
print("Average:", elapsed / 100)
