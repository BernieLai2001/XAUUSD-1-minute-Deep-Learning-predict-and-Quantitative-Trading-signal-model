# 不用 TensorFlow 的 CNN-BiLSTM 前向计算（numpy），用于实盘每分钟预测
#   权重：cluster 上 cbl_live.py 保存的 live/seed<s>.weights.npz（键 = 层序号|层名|权重序号|路径）
#   结构和激活函数从同一次保存的 .keras 文件里的 config.json 读（不需要 TensorFlow 就能读）
#   结构：Conv1D(same) → BatchNorm → ReLU（× n）→ Bidirectional(LSTM) → Dense(ReLU) → [Dropout] → Dense(18) → Reshape(6, 3)
#   LSTM 门的顺序与 Keras 相同：i, f, c, o；c 用 tanh，门用 sigmoid
import json
import zipfile
from pathlib import Path

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


ACT = {"relu": lambda x: np.maximum(x, 0), "linear": lambda x: x, "tanh": np.tanh, "sigmoid": _sigmoid}


class CBL:
    def __init__(self, weights_npz, keras_file):
        z = np.load(weights_npz)
        by_layer = {}
        for k in z.files:
            li, name, wi, _ = k.split("|", 3)
            by_layer.setdefault(int(li), {})[int(wi)] = z[k].astype(np.float64)
        cfg = json.loads(zipfile.ZipFile(keras_file).read("config.json"))
        layers = [l for l in cfg["config"]["layers"] if l["class_name"] != "InputLayer"]
        self.layers = []
        for li, l in enumerate(layers):
            w = [by_layer.get(li, {})[i] for i in sorted(by_layer.get(li, {}))]
            self.layers.append((l["class_name"], l["config"], w))

    def _lstm(self, x, k, r, b, act, ract):
        B, T, _ = x.shape
        U = r.shape[0]
        h, c = np.zeros((B, U)), np.zeros((B, U))
        xw = x @ k + b
        for t in range(T):
            z = xw[:, t] + h @ r
            i, f, g, o = ract(z[:, :U]), ract(z[:, U:2 * U]), act(z[:, 2 * U:3 * U]), ract(z[:, 3 * U:])
            c = f * c + i * g
            h = o * act(c)
        return h

    def logits(self, x):
        """x：(B, L, F) 或 (L, F)，返回 (B, 6, 3) 的 logits"""
        # macOS Accelerate 的 matmul 会误报 overflow/divide 警告（结果正确，已和集群输出核对到 1e-6）
        with np.errstate(all="ignore"):
            out = self._logits(x)
        assert np.isfinite(out).all(), "模型输出里有 NaN/inf"
        return out

    def _logits(self, x):
        x = np.asarray(x, np.float64)
        if x.ndim == 2:
            x = x[None]
        for cls, c, w in self.layers:
            if cls == "Conv1D":
                assert c["padding"] == "same" and c["strides"] in ([1], 1) and c["dilation_rate"] in ([1], 1)
                k = w[0]
                K = k.shape[0]
                pl = (K - 1) // 2
                xp = np.pad(x, ((0, 0), (pl, K - 1 - pl), (0, 0)))
                T = x.shape[1]
                x = sum(xp[:, j:j + T] @ k[j] for j in range(K)) + (w[1] if c.get("use_bias", True) else 0)
                x = ACT[c.get("activation", "linear")](x)
            elif cls == "BatchNormalization":
                g, b, m, v = w
                x = (x - m) / np.sqrt(v + c["epsilon"]) * g + b
            elif cls == "ReLU":
                x = np.maximum(x, 0)
            elif cls == "Bidirectional":
                lc = c["layer"]["config"]
                assert c.get("merge_mode", "concat") == "concat" and not lc.get("return_sequences", False)
                act, ract = ACT[lc["activation"]], ACT[lc["recurrent_activation"]]
                hf = self._lstm(x, *w[0:3], act, ract)
                hb = self._lstm(x[:, ::-1], *w[3:6], act, ract)
                x = np.concatenate([hf, hb], -1)
            elif cls == "Dense":
                x = ACT[c["activation"]](x @ w[0] + (w[1] if c.get("use_bias", True) else 0))
            elif cls in ("Dropout", "GaussianNoise"):
                pass                                   # 预测时不起作用
            elif cls == "Reshape":
                x = x.reshape((x.shape[0],) + tuple(c["target_shape"]))
            else:
                raise ValueError(f"不认识的层：{cls}")
        return x

    def probs(self, x):
        lg = self.logits(x)
        e = np.exp(lg - lg.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)


class Ensemble:
    """几个种子的模型，概率取平均"""

    def __init__(self, folder, seeds=(42, 43, 44)):
        folder = Path(folder)
        self.models = [CBL(folder / f"seed{s}.weights.npz", folder / f"seed{s}.keras") for s in seeds]
        self.meta = [json.load(open(folder / f"seed{s}.json")) for s in seeds]

    def probs(self, x):
        return np.mean([m.probs(x) for m in self.models], axis=0)
