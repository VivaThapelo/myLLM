import torch
import time

device = "cuda"

class TransformerBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = torch.nn.MultiheadAttention(
            512, 8, batch_first=True
        )
        self.ff = torch.nn.Sequential(
            torch.nn.Linear(512, 2048),
            torch.nn.GELU(),
            torch.nn.Linear(2048, 512)
        )

    def forward(self, x):
        a, _ = self.attn(x, x, x, need_weights=False)
        x = x + a
        return x + self.ff(x)

model = TransformerBlock().to(
    device=device, dtype=torch.float16
).eval()

x = torch.randn(
    8, 512, 512,
    device=device,
    dtype=torch.float16
)

compiled = torch.compile(model)

for name, fn in [
    ("Eager", model),
    ("Compiled", compiled)
]:
    try:
        with torch.no_grad():
            for _ in range(10):
                y = fn(x)

            torch.cuda.synchronize()
            start = time.perf_counter()

            for _ in range(50):
                y = fn(x)

            torch.cuda.synchronize()

            print(
                name,
                (time.perf_counter() - start) / 50 * 1000,
                "ms"
            )

    except Exception as e:
        print(name, "FAILED:", repr(e))
