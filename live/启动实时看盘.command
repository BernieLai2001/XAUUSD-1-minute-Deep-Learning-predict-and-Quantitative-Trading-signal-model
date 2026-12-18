#!/bin/zsh
# 双击启动：黄金模型实时看盘（只显示，不下单）
# 用之前先打开 IB Gateway 并登录模拟账户（端口 4002）
cd ~/Desktop/project/live || exit 1
if lsof -iTCP:8777 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "看盘程序已经在运行，直接打开网页。"
  open http://127.0.0.1:8777
  exit 0
fi
(sleep 8; open http://127.0.0.1:8777) &
echo "正在启动……网页几秒后会自动打开。要停止：关掉这个窗口，或按 Control+C。"
/opt/anaconda3/bin/python3 -I run_live.py --delayed
echo ""
echo "程序已停止。按回车关闭窗口。"
read
