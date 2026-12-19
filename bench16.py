import torch
import time

print("GPU:", torch.cuda.get_device_name(0))
print("BF16 supported:", torch.cuda.is_bf16_supported())

for dtype in [torch.float16, torch.bfloat16, torch.float32]:

    a = torch.randn(4096, 4096, device="cuda", dtype=dtype)
    b = torch.randn(4096, 4096, device="cuda", dtype=dtype)

    for _ in range(20):
        c = torch.matmul(a, b)

    torch.cuda.synchronize()
    start = time.perf_counter()

    for _ in range(100):
        c = torch.matmul(a, b)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    print(dtype, "Average:", elapsed / 100 * 1000, "ms")
