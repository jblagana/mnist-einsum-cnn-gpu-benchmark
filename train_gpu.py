"""MNIST einsum-CNN — GPU version (identical logic, device=cuda, timing added)."""
import math, time
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets, transforms

torch.manual_seed(0)
import numpy as np
np.random.seed(0)

from gpu_select import pick_single, restrict_to

# Auto-pick an idle GPU (queries nvidia-smi for live mem/util) instead of
# guessing. Must happen BEFORE torch initializes the CUDA context.
_best = pick_single()          # single most-idle free card
restrict_to([_best])
device = "cuda" if torch.cuda.is_available() else "cpu"
print("torch:", torch.__version__, "| device:", device,
      f"| gpu: {torch.cuda.get_device_name(0) if device=='cuda' else 'n/a'}", flush=True)

transform = transforms.Compose([transforms.ToTensor()])
train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_ds  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
BATCH = 128
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                                           num_workers=4, pin_memory=True)
test_loader  = torch.utils.data.DataLoader(test_ds,  batch_size=BATCH, shuffle=False,
                                           num_workers=4, pin_memory=True)

def conv2d(x, w, b):
    x_win = F.unfold(x, kernel_size=(3, 3), padding=1)
    x_win = x_win.view(x.size(0), w.size(1), 3, 3, -1)
    out = torch.einsum("ocik,ncikl->nol", w, x_win)
    out = out + b.view(1, -1, 1)
    H = W = x.size(-1)
    return out.view(x.size(0), w.size(0), H, W)

def avgpool2d(x, k=2):
    N, C, H, W = x.shape
    x = x.view(N, C, H // k, k, W // k, k)
    return x.mean(dim=(3, 5))

def linear(x, w, b):
    return torch.einsum("oi,ni->no", w, x) + b

def cross_entropy(logits, target):
    logp = torch.log_softmax(logits, dim=-1)
    return -logp[torch.arange(logp.size(0)), target].mean()

def global_avg_pool(x):
    return x.mean(dim=(-2, -1))

class EinsumCNN(nn.Module):
    def __init__(self, in_ch=1, n_class=10):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(16, in_ch, 3, 3))
        self.b1 = nn.Parameter(torch.zeros(16))
        self.w2 = nn.Parameter(torch.empty(32, 16, 3, 3))
        self.b2 = nn.Parameter(torch.zeros(32))
        self.w3 = nn.Parameter(torch.empty(64, 32, 3, 3))
        self.b3 = nn.Parameter(torch.zeros(64))
        self.fc_w = nn.Parameter(torch.empty(n_class, 64))
        self.fc_b = nn.Parameter(torch.zeros(n_class))
        self._init()
    def _init(self):
        for p in (self.w1, self.w2, self.w3, self.fc_w):
            n = p.size(1) * p.size(2) * p.size(3) if p.dim() == 4 else p.size(1)
            std = math.sqrt(2.0 / n)
            torch.nn.init.normal_(p, 0.0, std)
    def forward(self, x):
        x = torch.relu(conv2d(x, self.w1, self.b1))
        x = avgpool2d(x)
        x = torch.relu(conv2d(x, self.w2, self.b2))
        x = avgpool2d(x)
        x = torch.relu(conv2d(x, self.w3, self.b3))
        x = global_avg_pool(x)
        x = linear(x, self.fc_w, self.fc_b)
        return x

model = EinsumCNN().to(device)
print("parameters:", f"{sum(p.numel() for p in model.parameters()):,}", flush=True)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def evaluate(loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
            pred = model(xb).argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    return correct / total

EPOCHS = 5
t_start = time.time()
history = []
for epoch in range(1, EPOCHS + 1):
    model.train()
    t_ep = time.time()
    running = 0.0
    for xb, yb in train_loader:
        xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(xb)
        loss = cross_entropy(logits, yb)
        loss.backward()
        optimizer.step()
        running += loss.item() * xb.size(0)
    train_loss = running / len(train_ds)
    acc = evaluate(test_loader)
    history.append((epoch, train_loss, acc))
    print(f"epoch {epoch}/{EPOCHS}  loss={train_loss:.4f}  test_acc={acc*100:.2f}%  epoch_time={time.time()-t_ep:.2f}s", flush=True)
total_time = time.time() - t_start
print(f"\nFINAL TEST ACCURACY: {history[-1][2]*100:.2f}%", flush=True)
print(f"TOTAL TRAIN TIME: {total_time:.2f}s", flush=True)
