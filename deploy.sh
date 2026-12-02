#!/usr/bin/env bash
# 一键部署 ticket_assistant 到鸭子本机（Radxa ZERO 3W）
# 用法：
#   ./deploy.sh radxa@192.168.50.154
#   ./deploy.sh radxa@192.168.50.154 --install-service
set -euo pipefail

TARGET="${1:-radxa@192.168.50.154}"
INSTALL_SERVICE="${2:-}"
SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
REMOTE_DIR="/home/radxa/ticket_assistant"

echo "[1/3] 同步代码到 ${TARGET}:${REMOTE_DIR} ..."
ssh -o StrictHostKeyChecking=accept-new "${TARGET}" "mkdir -p '${REMOTE_DIR}'"
COPYFILE_DISABLE=1 tar -C "${SCRIPT_DIR}" \
  --exclude='.venv' \
  --exclude='.env' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache' \
  --exclude='boarding-pass-test.pdf' \
  --exclude='.DS_Store' \
  -cf - . | ssh "${TARGET}" "tar -C '${REMOTE_DIR}' -xf -"

echo "[2/3] 初始化鸭子本机 Python 虚拟环境与依赖（无需 apt-get）..."
ssh "${TARGET}" bash -s <<'REMOTE'
set -euo pipefail
cd /home/radxa/ticket_assistant
rm -f ._* ticket_assistant/._* ticket_assistant/*/._* tests/._* 2>/dev/null || true
if [ ! -f config.json ]; then
  cp config.example.json config.json
fi
if [ ! -f .env ]; then
  cp .env.example .env
  chmod 600 .env
fi
if [ ! -x .venv/bin/python ]; then
  rm -rf .venv
  python3 -m venv --without-pip .venv
fi
if [ ! -x .venv/bin/pip ]; then
  echo "从阿里云 PyPI 引导安装 pip 到 .venv ..."
  .venv/bin/python - <<'PY'
import json, urllib.request, zipfile, io, sysconfig
url = "https://mirrors.aliyun.com/pypi/simple/pip/"
req = urllib.request.Request(url, headers={"Accept": "application/vnd.pypi.simple.v1+json"})
data = json.loads(urllib.request.urlopen(req, timeout=20).read())
wheels = [f for f in data["files"] if f["filename"].endswith(".whl") and not f.get("yanked")]
wheel_url = wheels[-1]["url"]
if wheel_url.startswith("/"):
    wheel_url = "https://mirrors.aliyun.com" + wheel_url
whl_bytes = urllib.request.urlopen(wheel_url, timeout=60).read()
purelib = sysconfig.get_path("purelib")
with zipfile.ZipFile(io.BytesIO(whl_bytes)) as zf:
    zf.extractall(purelib)
PY
  .venv/bin/python -m pip install --quiet --upgrade -i https://mirrors.aliyun.com/pypi/simple/ pip
fi
.venv/bin/python -m pip install --quiet --upgrade -i https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt
echo "依赖就绪: $(.venv/bin/python -c 'import edge_tts; print("edge-tts", edge_tts.__version__)')"
REMOTE

if [ "${INSTALL_SERVICE}" = "--install-service" ]; then
  echo "[3/3] 安装并启动 systemd 开机自启服务 ..."
  ssh "${TARGET}" "sudo cp '${REMOTE_DIR}/ticket-assistant.service' /etc/systemd/system/ticket-assistant.service && sudo systemctl daemon-reload && sudo systemctl enable --now ticket-assistant.service && sudo systemctl --no-pager status ticket-assistant.service | head -n 15"
else
  echo "[3/3] 部署完成！"
  echo "  测试扬声器播报: ssh ${TARGET} '/home/radxa/ticket_assistant/.venv/bin/python -m ticket_assistant speak \"你好，鸭子扬声器测试成功\"'"
  echo "  单次扫描测试:   ssh ${TARGET} '/home/radxa/ticket_assistant/.venv/bin/python -m ticket_assistant scan --demo'"
  echo "  前台常驻运行:   ssh ${TARGET} '/home/radxa/ticket_assistant/.venv/bin/python -m ticket_assistant run -c /home/radxa/ticket_assistant/config.json'"
  echo "  安装开机自启:   ./deploy.sh ${TARGET} --install-service"
fi
