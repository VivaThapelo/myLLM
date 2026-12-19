import torch
import time

n = 6144
a = torch.randn(n, n, device="cuda", dtype=torch.float16)
b = torch.randn(n, n, device="cuda", dtype=torch.float16)

for i in range(5):
    for _ in range(10):
        c = a @ b

    torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(50):
        c = a @ b

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    tflops = (2 * n**3 * 50) / elapsed / 1e12

    print(f"Run {i+1}: {tflops:.2f} TFLOPS")
