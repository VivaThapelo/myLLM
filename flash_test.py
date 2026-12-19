import torch
import time
from torch.nn.attention import sdpa_kernel, SDPBackend

device = "cuda"
dtype = torch.float16

B, H, S, D = 2, 16, 2048, 64

q = torch.randn(B, H, S, D, device=device, dtype=dtype)
k = torch.randn(B, H, S, D, device=device, dtype=dtype)
v = torch.randn(B, H, S, D, device=device, dtype=dtype)

print("GPU:", torch.cuda.get_device_name(0))

for causal in [False, True]:
    print("\nCausal:", causal)

    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):

            for _ in range(30):
                out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=causal
                )

            torch.cuda.synchronize()

            start = time.perf_counter()

            for _ in range(100):
                out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=causal
                )

            torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            print("Average:", elapsed / 100 * 1000, "ms")

    except Exception as e:
        print("Flash Attention unavailable:", e)
