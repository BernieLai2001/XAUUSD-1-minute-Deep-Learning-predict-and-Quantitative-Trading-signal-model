# 第 3 步（模型本身的设置）共用：每个设置改什么（一次只改一个，其他都是表 1 的默认）
#   深度模型的结构和第 1 步完全相同（Conv1D = regularization_test.build；LSTM 同；浅层神经网络 = model_zoo 的 mlp），只把数字换掉
#   默认：Conv1D 64 个卷积核、宽 5、2 层；LSTM 64 个单元；浅层神经网络 1 层 64 个神经元；LightGBM 63 片叶子、最深 6 层、每片叶子至少 2,000 个样本
DEEP = {
    "conv1d": {"f16": {"filters": 16}, "f32": {"filters": 32}, "f128": {"filters": 128},
               "k3": {"kernel": 3}, "k9": {"kernel": 9}, "n1": {"layers": 1}, "n3": {"layers": 3}},
    "lstm": {"u8": {"units": 8}, "u16": {"units": 16}, "u32": {"units": 32}, "u128": {"units": 128}},
    "mlp": {"h16": {"units": 16}, "h32": {"units": 32}, "h128": {"units": 128}, "h256": {"units": 256}, "d2": {"layers": 2}},
}
DEFAULT = {"conv1d": {"filters": 64, "kernel": 5, "layers": 2}, "lstm": {"units": 64}, "mlp": {"units": 64, "layers": 1}}
LGBM = {"leaves15": {"num_leaves": 15}, "leaves31": {"num_leaves": 31}, "depth4": {"max_depth": 4}, "depth8": {"max_depth": 8},
        "depthnone": {"max_depth": -1}, "min500": {"min_data_in_leaf": 500}, "min8000": {"min_data_in_leaf": 8000}}
LAGS7 = [0, 1, 2, 5, 15, 30, 59]
L2 = 1e-3


def build(name, var, F, L=60):
    import keras
    from keras import layers as K
    c = {**DEFAULT[name], **(DEEP[name].get(var, {}) if var != "full" else {})}
    r = keras.regularizers.L2(L2)
    if name == "mlp":                                   # 和 model_zoo.py 的 mlp 相同（函数式写法）
        inp = keras.Input((L, F))
        idx = [L - 1 - k for k in LAGS7]
        x = K.Flatten()(K.Lambda(lambda z: keras.ops.take(z, idx, axis=1), name="lags7")(inp))
        for _ in range(c["layers"]):
            x = K.Dense(c["units"], activation="relu", kernel_regularizer=r)(x)
        out = K.Reshape((6, 3))(K.Dense(18, dtype="float32", kernel_regularizer=r)(x))
        return keras.Model(inp, out, name="mlp"), keras.optimizers.Adam(1e-3)
    layers = [keras.Input((L, F))]                      # 和 regularization_test.build(name, F, 60, {"l2": 1e-3}) 相同
    if name == "lstm":
        layers.append(K.LSTM(c["units"], kernel_regularizer=r, recurrent_regularizer=r))
    else:
        layers += [K.Conv1D(c["filters"], c["kernel"], activation="relu", kernel_regularizer=r) for _ in range(c["layers"])]
        layers.append(K.GlobalAveragePooling1D())
    layers += [K.Dense(18, dtype="float32", kernel_regularizer=r), K.Reshape((6, 3))]
    return keras.Sequential(layers), keras.optimizers.Adam(1e-3)
