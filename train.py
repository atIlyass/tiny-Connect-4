"""Train the tiny Connect-4 transformer on solver labels.

usage: uv run train.py --steps 60000 --name c4
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from c4 import ROOT


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.qkv, self.proj = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n2, self.fc, self.out = nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(a)
        return x + self.out(F.gelu(self.fc(self.n2(x)), approximate="tanh"))


class Net(nn.Module):
    """Encoder-only transformer over the 42 cells."""

    def __init__(self, d=96, layers=8, heads=4):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads)
        self.tok = nn.Embedding(3, d)
        self.pos = nn.Parameter(torch.randn(42, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.policy = nn.Linear(6 * d, 1)  # per-column logit
        self.value = nn.Linear(d, 3)  # L/D/W

    def forward(self, boards):
        x = self.tok(boards) + self.pos
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        cols = x.view(-1, 6, 7, x.shape[-1]).permute(0, 2, 1, 3).flatten(2)
        return self.policy(cols).squeeze(-1), self.value(x.mean(1))


def targets(labels):
    """legal mask, optimal-move mask, best outcome class (0 L, 1 D, 2 W)."""
    legal = labels < 3
    best = torch.where(legal, labels, -1).amax(1)
    return legal, legal & (labels == best[:, None]), best


def losses(model, boards, labels):
    logits, vlogits = model(boards)
    legal, opt, best = targets(labels)
    lp = logits.float().masked_fill(~legal, -1e9).log_softmax(1)
    policy = -lp.masked_fill(~opt, -1e9).logsumexp(1).mean()
    value = F.cross_entropy(vlogits.float(), best)
    return policy, value, lp


@torch.no_grad()
def accuracy(model, boards, labels, bs=8192):
    """Fraction of positions where the argmax move is optimal."""
    model.eval()
    hits = []
    for i in range(0, len(boards), bs):
        b, l = boards[i:i + bs], labels[i:i + bs]
        logits, _ = model(b)
        legal, opt, _ = targets(l)
        pick = logits.masked_fill(~legal, -1e9).argmax(1)
        hits.append(opt.gather(1, pick[:, None]).squeeze(1))
    model.train()
    return torch.cat(hits)


def load(path, dev):
    z = np.load(path)
    return (torch.tensor(z["boards"], dtype=torch.long, device=dev),
            torch.tensor(z["labels"], dtype=torch.long, device=dev),
            torch.tensor(z["ply"], dtype=torch.long, device=dev))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="c4")
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    a = ap.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    trb, trl, _ = load(ROOT / "data" / "train.npz", dev)
    teb, tel, _ = load(ROOT / "data" / "test.npz", dev)
    model = Net(a.d, a.layers, a.heads).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params:,} params, train {len(trb):,}, test {len(teb):,}", flush=True)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0}],
                            lr=a.lr, betas=(0.9, 0.98))
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))

    (ROOT / "weights").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    log = open(ROOT / "results" / f"train_{a.name}.jsonl", "w")
    t0, run_p, run_v, n = time.time(), 0.0, 0.0, 0
    for step in range(1, a.steps + 1):
        idx = torch.randint(len(trb), (a.bs,), device=dev)
        b, l = trb[idx], trl[idx]
        if step % 2:  # mirror
            b, l = b.view(-1, 6, 7).flip(2).reshape(-1, 42), l.flip(1)
        p_loss, v_loss, _ = losses(model, b, l)
        loss = p_loss + 0.5 * v_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_p, run_v, n = run_p + p_loss.detach(), run_v + v_loss.detach(), n + 1
        if step % 250 and step != a.steps:
            continue
        rec = dict(step=step, total_steps=a.steps, policy=round((run_p / n).item(), 4),
                   value=round((run_v / n).item(), 4), lr=sched.get_last_lr()[0], min=round((time.time() - t0) / 60, 2))
        run_p, run_v, n = 0.0, 0.0, 0
        if step % 1000 == 0 or step == a.steps:
            acc = accuracy(model, teb, tel).float().mean().item()
            rec["test_acc"] = round(acc, 4)
            torch.save({"cfg": model.cfg, "state": model.state_dict(), "step": step, "test_acc": acc},
                       ROOT / "weights" / f"{a.name}.pt")
        print(rec, flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
    print(f"final test accuracy {acc:.4f}")


if __name__ == "__main__":
    main()
