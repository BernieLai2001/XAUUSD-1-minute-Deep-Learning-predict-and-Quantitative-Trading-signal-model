---
title: Gold 1-minute barrier predictor
emoji: 📈
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
---

Public demo of the final CNN-BiLSTM model (IE7615 project). Given the latest 1-minute COMEX gold futures bars
(fetched from Yahoo Finance or uploaded as CSV), it predicts for long/short trades over 15/30/60 minutes whether the
take-profit or the stop-loss is hit first. `live/features_live.py` and `live/cbl_numpy.py` are byte-for-byte copies
of the code used in the test-set evaluation (see `CODE_VERSION.txt`). Research demo, not trading advice.
