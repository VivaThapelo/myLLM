import torch
import time

device = "cuda"
dtype = torch.float16

B, H, S, D = 2, 16, 2048, 64

q = torch.randn(B, H, S, D, device=device, dtype=dtype)
k = torch.randn(B, H, S, D, device=device, dtype=dtype)
v = torch.randn(B, H, S, D, device=device, dtype=dtype)

print("GPU:", torch.cuda.get_device_name(0))

for causal in [False, True]:
    try:
        for _ in range(10):
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=causal
            )

        torch.cuda.synchronize()
        start = time.perf_counter()

        for _ in range(50):
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=causal
            )

        torch.cuda.synchronize()

        print(
            "Causal:", causal,
            "Average:", (time.perf_counter() - start) / 50 * 1000,
            "ms"
        )

    except Exception as e:
        print("Error:", e)
