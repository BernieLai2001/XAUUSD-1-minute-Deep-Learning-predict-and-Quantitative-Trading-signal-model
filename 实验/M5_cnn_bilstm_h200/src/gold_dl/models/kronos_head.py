# Kronos（预训练的 K 线基础模型，github.com/shiyu-coder/Kronos，MIT）+ 我们自己的输出层，预测同样的 6 个头 × 3 类
# 结构：
#   1. 每个样本取 60 分钟原始 K 线 [open, high, low, close, volume, amount]，按窗口自己的均值和标准差标准化、截断到 ±5
#      （和 Kronos 自己的预测、微调代码一样；只用窗口内的数据，不看未来）
#   2. Kronos 分词器（始终用预训练权重、始终冻结）把每分钟变成两个离散 token（s1 粗、s2 细）
#   3. Kronos 主干：token 嵌入 + 时间嵌入（分钟、小时、星期、日、月）→ n 层因果 Transformer → RMSNorm
#      主干是因果的，所以取最后一分钟的隐藏状态作为整个窗口的表示（d_model 维）
#   4. 输出层：Linear(d_model, 18) → (6, 3)，和其他模型的输出头完全相同；损失 = 屏蔽空标签的交叉熵（按有标签的头平均）
# 重新训练哪些层（train_layers）：0 = 冻结主干只训练输出层；k = 再训练最后 k 层 Transformer + 最后的 RMSNorm；
#   "all" = 整个主干（含嵌入层）。分词器不训练（它决定输入的离散化，两种初始化下都用同一个预训练分词器）
# 初始化（init）："pretrained" = Hugging Face 上的预训练权重；"random" = 同样的结构，用 Kronos 自己的初始化方法随机初始化
#   "预训练有没有用"的比较只改这一项，其余（分词器、输出层、训练流程、学习率）完全相同
# 训练：Adam，批量 256，最多 max_epochs 个 epoch，按验证集前一半（val1）的损失早停（耐心 patience），恢复 val1 损失最低那一轮
#   冻结主干时，主干对每个样本的输出是固定的，先算一遍存起来，再只训练输出层（结果和每批重算一样，只是快得多）
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gold_dl.config import CFG, ROOT, path

TR = CFG["training"]
SIZES = {"mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k"),
         "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base"),
         "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base")}
CLIP = 5.0


def kronos_classes():
    """Kronos 的模型代码不在 PyPI 上：从 KRONOS_SRC（默认 third_party/Kronos，git clone 下来的仓库）导入"""
    src = os.environ.get("KRONOS_SRC", str(ROOT / "third_party" / "Kronos"))
    if not os.path.isdir(os.path.join(src, "model")):
        sys.exit(f"找不到 Kronos 代码：git clone --depth 1 https://github.com/shiyu-coder/Kronos.git {src}")
    sys.path.insert(0, src)
    from model import Kronos, KronosTokenizer
    sys.path.remove(src)
    return Kronos, KronosTokenizer


def device():
    if torch.cuda.is_available():
        return torch.device("cuda"), f"{torch.cuda.get_device_name(0)}, mixed precision"
    if torch.backends.mps.is_available():
        return torch.device("mps"), "Apple Metal (MPS), float32"
    return torch.device("cpu"), "CPU, float32"


def load_ohlcv(arr):
    k = np.load(path("model_data", "kronos_ohlcv.npz"))
    assert np.array_equal(k["time_ns"], arr["time_ns"]), "kronos_ohlcv.npz 和 model_arrays.npz 不对齐：重跑 export_kronos_ohlcv.py"
    return k["ohlcva"], k["stamp"].astype(np.uint8)


def norm_windows(ohlcva, end, L):
    """[N, L, 6]：每个窗口、每一列各自标准化（只用这 L 分钟），截断到 ±CLIP"""
    x = ohlcva[end[:, None] + np.arange(-L + 1, 1)[None, :]].astype(np.float64)
    x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-5)
    return np.clip(x, -CLIP, CLIP).astype(np.float32)


def tokenize(size, ohlcva, ends, L, dev, batch=2048):
    """分词结果和初始化、训练方式无关，存到 model_data/ 下重复使用。ends: {split: 行号}；返回 {split: (s1, s2)}，int16 [N, L]"""
    cache = path("model_data", f"kronos_tokens_{SIZES[size][1].split('/')[-1]}_L{L}.npz")
    if cache.exists():
        c = np.load(cache)
        if all(np.array_equal(c[f"end_{s}"], e) for s, e in ends.items()):
            return {s: (c[f"s1_{s}"], c[f"s2_{s}"]) for s in ends}
    _, KronosTokenizer = kronos_classes()
    tok = KronosTokenizer.from_pretrained(SIZES[size][1]).to(dev).eval()
    out, save = {}, {}
    t0 = time.time()
    with torch.no_grad():
        for s, end in ends.items():
            s1, s2 = [], []
            for i in range(0, len(end), batch):
                x = torch.from_numpy(norm_windows(ohlcva, end[i:i + batch], L)).to(dev)
                a, b = tok.encode(x, half=True)
                s1.append(a.cpu().numpy().astype(np.int16))
                s2.append(b.cpu().numpy().astype(np.int16))
            out[s] = (np.concatenate(s1), np.concatenate(s2))
            save.update({f"end_{s}": end, f"s1_{s}": out[s][0], f"s2_{s}": out[s][1]})
    np.savez(cache, **save)
    print(f"tokenized {sum(len(e) for e in ends.values())} windows in {time.time() - t0:.0f}s -> {cache.name}", flush=True)
    return out


def load_trunk(size, init, seed):
    Kronos, _ = kronos_classes()
    if init == "pretrained":
        return Kronos.from_pretrained(SIZES[size][0])
    cfg = Kronos.from_pretrained(SIZES[size][0])._hub_mixin_config   # 只取结构参数
    torch.manual_seed(seed)
    return Kronos(**cfg)


class KronosHead(nn.Module):
    def __init__(self, trunk, train_layers, n_heads=6, dropout=0.0):
        super().__init__()
        self.trunk = trunk
        n = len(trunk.transformer)
        self.k = n if train_layers == "all" else int(train_layers)
        assert 0 <= self.k <= n
        self.full = train_layers == "all"
        self.split = n - self.k
        for p in trunk.parameters():
            p.requires_grad = False
        trainable = list(trunk.transformer[self.split:]) + ([trunk.norm] if self.k else [])
        trainable += [trunk.embedding, trunk.time_emb] if self.full else []
        for m in trainable:
            for p in m.parameters():
                p.requires_grad = True
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(trunk.d_model, n_heads * 3)
        self.n_heads = n_heads

    def train(self, mode=True):
        """冻结的部分始终在 eval 模式（不加 dropout），只有要训练的部分跟着 mode 切换"""
        super().train(mode)
        t = self.trunk
        if not self.full:
            for m in [t.embedding, t.time_emb, t.token_drop] + list(t.transformer[:self.split]):
                m.eval()
        if self.k == 0:
            t.norm.eval()
        t.dep_layer.eval()
        t.head.eval()
        return self

    def features(self, s1, s2, stamp):
        t = self.trunk
        with torch.set_grad_enabled(self.full and torch.is_grad_enabled()):
            x = t.token_drop(t.embedding([s1, s2]) + t.time_emb(stamp))
        with torch.no_grad():   # 冻结的前 n - k 层（"all" 时 split = 0，这里不运行）
            for layer in t.transformer[:self.split]:
                x = layer(x)
        for layer in t.transformer[self.split:]:
            x = layer(x)
        # 因果 Transformer：最后一分钟的隐藏状态看过整个窗口。RMSNorm 按位置各自归一化，只对最后一分钟做结果相同；
        # 而且得到的是新张量，不会像 norm(x)[:, -1] 那样拖住整个 [B, L, d] 的显存（缓存全部样本的表示时会显存不足）
        return t.norm(x[:, -1])

    def head(self, h):
        return self.out(self.drop(h)).view(-1, self.n_heads, 3)

    def forward(self, s1, s2, stamp):
        return self.head(self.features(s1, s2, stamp))


def masked_ce(logits, y):
    """和 data_pipeline.masked_sparse_ce 相同：−1 = 标签为空，按有标签的头平均"""
    mask = (y >= 0).float()
    ce = F.cross_entropy(logits.float().reshape(-1, 3), y.clamp(min=0).reshape(-1).long(), reduction="none")
    return (ce * mask.reshape(-1)).sum() / mask.sum().clamp(min=1.0)


class Data:
    """一个划分的全部输入，放在设备上：s1、s2 [N, L]，stamp [N, L, 5]，y [N, 6]"""

    def __init__(self, toks, stamp_all, end, y, L, dev):
        self.s1 = torch.from_numpy(toks[0].astype(np.int64)).to(dev)
        self.s2 = torch.from_numpy(toks[1].astype(np.int64)).to(dev)
        self.stamp = torch.from_numpy(stamp_all[end[:, None] + np.arange(-L + 1, 1)[None, :]]).to(dev)
        self.y = torch.from_numpy(y.astype(np.int64)).to(dev)
        self.n = len(end)

    def batch(self, idx):
        return self.s1[idx], self.s2[idx], self.stamp[idx]


def _autocast(dev):
    return torch.autocast("cuda", dtype=torch.float16) if dev.type == "cuda" else torch.autocast(dev.type, enabled=False)


@torch.no_grad()
def _features_all(model, d, dev, batch=1024):
    model.eval()
    hs = []
    for i in range(0, d.n, batch):
        idx = torch.arange(i, min(i + batch, d.n), device=dev)
        with _autocast(dev):
            hs.append(model.features(*d.batch(idx)).float())
    return torch.cat(hs)


def train(model, data_tr, data_v1, seed, dev, trunk_lr, max_epochs=None, batch=256):
    """返回 (每个 epoch 的记录, 停止信息)；model 停在 val1 损失最低那一轮的权重"""
    max_epochs = max_epochs or TR["max_epochs"]
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model.to(dev)
    frozen = model.k == 0
    if frozen:   # 主干固定：先把每个样本的表示算出来，之后只训练输出层
        t0 = time.time()
        h_tr, h_v1 = _features_all(model, data_tr, dev), _features_all(model, data_v1, dev)
        print(f"cached trunk features {tuple(h_tr.shape)} in {time.time() - t0:.0f}s", flush=True)
    head_params = list(model.out.parameters())
    trunk_params = [p for p in model.trunk.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": TR["learning_rate"]}] + ([{"params": trunk_params, "lr": trunk_lr}] if trunk_params else [])
    opt = torch.optim.Adam(groups)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    def run_logits(d, h=None, bs=1024):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, d.n, bs):
                idx = torch.arange(i, min(i + bs, d.n), device=dev)
                with _autocast(dev):
                    out.append((model.head(h[idx]) if h is not None else model(*d.batch(idx))).float())
        return torch.cat(out)

    hist = {"loss": [], "val_loss": [], "epoch_seconds": []}
    best, best_state, bad = np.inf, None, 0
    keep = {n for n, p in model.named_parameters() if p.requires_grad}   # 早停时只保存要训练的参数
    for ep in range(max_epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(data_tr.n, generator=gen).to(dev)
        tot, cnt = 0.0, 0
        for i in range(0, data_tr.n, batch):
            idx = perm[i:i + batch]
            with _autocast(dev):
                logits = model.head(h_tr[idx]) if frozen else model(*data_tr.batch(idx))
            loss = masked_ce(logits, data_tr.y[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(head_params + trunk_params, 3.0)   # 和 Kronos 微调代码一样
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(idx)
            cnt += len(idx)
        vl = masked_ce(run_logits(data_v1, h_v1 if frozen else None), data_v1.y).item()
        hist["loss"].append(tot / cnt)
        hist["val_loss"].append(vl)
        hist["epoch_seconds"].append(time.time() - t0)
        print(f"epoch {ep + 1}: loss {tot / cnt:.5f}, val1 loss {vl:.5f}, {time.time() - t0:.0f}s", flush=True)
        if vl < best:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k in keep}
        else:
            bad += 1
            if bad >= TR["patience"]:
                break
    model.load_state_dict(best_state, strict=False)
    b = int(np.argmin(hist["val_loss"]))
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info = {"epochs_run": len(hist["val_loss"]), "best_epoch": b + 1, "best_val1_loss": hist["val_loss"][b],
            "params": int(sum(p.numel() for p in model.parameters())), "trainable_params": int(n_tr),
            "epoch_seconds_mean": float(np.mean(hist["epoch_seconds"][1:] or hist["epoch_seconds"]))}
    return hist, info


def predict_logits(model, d, dev, batch=1024):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, d.n, batch):
            idx = torch.arange(i, min(i + batch, d.n), device=dev)
            with _autocast(dev):
                out.append(model(*d.batch(idx)).float().cpu())
    return torch.cat(out).numpy()
