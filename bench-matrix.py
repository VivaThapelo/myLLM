import torch
import time

sizes = [2048, 4096, 6144, 8192]

for n in sizes:
    print(f"\nMatrix size: {n}")

    try:
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)

        for _ in range(10):
            c = a @ b

        torch.cuda.synchronize()
        start = time.perf_counter()

        for _ in range(30):
            c = a @ b

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        tflops = (2 * n**3 * 30) / elapsed / 1e12

        print(f"Average: {elapsed / 30 * 1000:.3f} ms")
        print(f"Performance: {tflops:.2f} TFLOPS")

        del a, b, c
        torch.cuda.empty_cache()

    except torch.cuda.OutOfMemoryError:
        print("VRAM limit reached")
        torch.cuda.empty_cache()
