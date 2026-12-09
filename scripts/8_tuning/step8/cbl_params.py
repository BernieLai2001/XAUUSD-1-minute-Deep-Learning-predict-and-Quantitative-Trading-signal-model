# CNN-BiLSTM（M2 §5.2 结构）参数量：33 个特征，6 个头 × 3 类
import itertools, keras
from keras import layers as K
def build(C, Kw, n, U, D, F=33, L=60):
    x = [keras.Input((L, F))]
    for _ in range(n): x += [K.Conv1D(C, Kw, padding="same"), K.BatchNormalization(), K.ReLU()]
    x += [K.Bidirectional(K.LSTM(U)), K.Dense(D, activation="relu"), K.Dropout(0.2), K.Dense(18), K.Reshape((6, 3))]
    m = keras.Sequential(x); return sum(int(w.numpy().size) for w in m.trainable_weights)
R = {k: build(*k) for k in itertools.product([16, 32, 64], [3, 5], [1, 2], [32, 64, 128], [32, 64])}
v = sorted(R.values()); print("72 个：", v[0], v[-1], v[36])
print("M2 默认 C32 K5 2层 U64 D64:", R[(32, 5, 2, 64, 64)])
for U in [32, 64, 128]:
    s = [p for k, p in R.items() if k[3] == U]; print("U", U, min(s), max(s))
for U in [256, 512]: print("大 U", U, build(64, 5, 2, U, 64), build(128, 5, 2, U, 128))
