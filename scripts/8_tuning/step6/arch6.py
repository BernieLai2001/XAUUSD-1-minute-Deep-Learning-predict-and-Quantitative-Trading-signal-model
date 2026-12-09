# 第 6 步（防过拟合）：一次只改一个，其他全是表 1 默认（结构 = 第 3 步 arch.py 的默认）
#   深度模型：L2 强度（默认 0.001）、dropout（默认不用）、训练时给输入加高斯噪声（默认不加；特征已标准化，大多数标准差 ≈ 1）
#     dropout 放在每个隐藏层后面：Conv1D 每个卷积层后、LSTM 输出后、浅层神经网络每个全连接层后
#     噪声加在输入上（Keras GaussianNoise，只在训练时加，预测时不加；标签不变，不用到未来的信息）
#   LightGBM（默认 feature_fraction 0.7、bagging_fraction 0.5、lambda_l2 10）；逻辑回归（L1，默认 C = 0.01）
DEEP = {"l2_0": {"l2": 0.0}, "l2_1e-4": {"l2": 1e-4}, "l2_1e-2": {"l2": 1e-2},
        "do10": {"dropout": 0.1}, "do20": {"dropout": 0.2}, "do30": {"dropout": 0.3}, "do50": {"dropout": 0.5},
        "gn05": {"noise": 0.05}, "gn10": {"noise": 0.1}, "gn20": {"noise": 0.2}}
BASEC = {"l2": 1e-3, "dropout": 0.0, "noise": 0.0}
LGBM = {"ff05": {"feature_fraction": 0.5}, "ff09": {"feature_fraction": 0.9},
        "bf03": {"bagging_fraction": 0.3}, "bf08": {"bagging_fraction": 0.8},
        "l2_0": {"lambda_l2": 0.0}, "l2_100": {"lambda_l2": 100.0}}
LRC = {"full": 0.01, "c0003": 0.003, "c003": 0.03, "c01": 0.1}
LAGS7 = [0, 1, 2, 5, 15, 30, 59]


def build(name, var, F, L=60):
    import keras
    from keras import layers as K
    c = {**BASEC, **DEEP.get(var, {})}
    r = keras.regularizers.L2(c["l2"]) if c["l2"] > 0 else None
    rk = {"kernel_regularizer": r} if r is not None else {}
    drop = (lambda: [K.Dropout(c["dropout"])]) if c["dropout"] > 0 else (lambda: [])
    if name == "mlp":
        inp = keras.Input((L, F))
        x = K.GaussianNoise(c["noise"])(inp) if c["noise"] > 0 else inp
        idx = [L - 1 - k for k in LAGS7]
        x = K.Flatten()(K.Lambda(lambda z: keras.ops.take(z, idx, axis=1), name="lags7")(x))
        x = K.Dense(64, activation="relu", **rk)(x)
        for d in drop():
            x = d(x)
        out = K.Reshape((6, 3))(K.Dense(18, dtype="float32", **rk)(x))
        return keras.Model(inp, out, name="mlp"), keras.optimizers.Adam(1e-3)
    layers = [keras.Input((L, F))] + ([K.GaussianNoise(c["noise"])] if c["noise"] > 0 else [])
    if name == "lstm":
        layers += [K.LSTM(64, **rk, **({"recurrent_regularizer": r} if r is not None else {}))] + drop()
    else:
        for _ in range(2):
            layers += [K.Conv1D(64, 5, activation="relu", **rk)] + drop()
        layers.append(K.GlobalAveragePooling1D())
    layers += [K.Dense(18, dtype="float32", **rk), K.Reshape((6, 3))]
    return keras.Sequential(layers), keras.optimizers.Adam(1e-3)
