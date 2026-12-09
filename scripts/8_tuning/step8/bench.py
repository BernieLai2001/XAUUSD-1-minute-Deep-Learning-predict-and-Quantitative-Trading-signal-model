# 本机测速：随机数据，batch 256，只测每一步训练要多少毫秒（不涉及任何真实数据）
import time, sys, numpy as np, keras
sys.path.insert(0, "../step3"); import arch as A
F, L = 33, 60
CFG = [("conv1d", {"filters": 64}), ("conv1d", {"filters": 256}), ("conv1d", {"filters": 512}), ("conv1d", {"filters": 128, "layers": 3}),
       ("lstm", {"units": 64}), ("lstm", {"units": 256}), ("lstm", {"units": 512}),
       ("mlp", {"units": 64}), ("mlp", {"units": 1024}), ("mlp", {"units": 4096})]
X = np.random.randn(256 * 60, L, F).astype("float32"); Y = np.random.randint(0, 3, (256 * 60, 6))
for name, c in CFG:
    A.DEEP[name]["x"] = c
    m, opt = A.build(name, "x", F, L)
    m.compile(opt, keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    m.fit(X[:256 * 10], Y[:256 * 10], batch_size=256, epochs=1, verbose=0)   # 预热
    t = time.time(); m.fit(X, Y, batch_size=256, epochs=1, verbose=0); dt = (time.time() - t) / 60
    print(name, c, m.count_params(), f"{dt*1000:.1f} ms/step", flush=True)
