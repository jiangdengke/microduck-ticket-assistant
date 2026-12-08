#!/usr/bin/env bash
# 一键交叉编译 Rust 单二进制并部署到鸭子本机（Radxa ZERO 3W / ARM64）
# 用法：
#   ./deploy.sh radxa@192.168.0.103
#   ./deploy.sh radxa@192.168.0.103 --install-service
set -euo pipefail

TARGET="${1:-radxa@192.168.0.103}"
INSTALL_SERVICE="${2:-}"
SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
REMOTE_DIR="/home/radxa/ticket_assistant"
BIN_PATH="${SCRIPT_DIR}/target/aarch64-unknown-linux-gnu/release/ticket-assistant"

cd "${SCRIPT_DIR}"

echo "[1/3] 交叉编译 ARM64 单二进制 (aarch64-unknown-linux-gnu.2.31) ..."
if ! command -v cargo-zigbuild >/dev/null 2>&1 || ! command -v zig >/dev/null 2>&1; then
  echo "错误：缺少 zig 或 cargo-zigbuild，请先安装：" >&2
  echo "  rustup target add aarch64-unknown-linux-gnu" >&2
  echo "  brew install zig cargo-zigbuild" >&2
  exit 1
fi
cargo board

if [ ! -x "${BIN_PATH}" ]; then
  echo "错误：未找到编译产物 ${BIN_PATH}" >&2
  exit 1
fi

echo "[2/3] 同步单二进制与配置模板到 ${TARGET}:${REMOTE_DIR} ..."
ssh -o StrictHostKeyChecking=accept-new "${TARGET}" "mkdir -p '${REMOTE_DIR}'"
scp "${BIN_PATH}" "${TARGET}:${REMOTE_DIR}/ticket-assistant.new"
scp \
  "${SCRIPT_DIR}/config.example.json" \
  "${SCRIPT_DIR}/.env.example" \
  "${SCRIPT_DIR}/ticket-assistant.service" \
  "${TARGET}:${REMOTE_DIR}/"

ssh "${TARGET}" bash -s <<'REMOTE'
set -euo pipefail
cd /home/radxa/ticket_assistant
chmod +x ticket-assistant.new
mv -f ticket-assistant.new ticket-assistant
if [ ! -f config.json ]; then
  cp config.example.json config.json
fi
if [ ! -f .env ]; then
  cp .env.example .env
  chmod 600 .env
fi
echo "二进制就绪: $(ls -lh ticket-assistant | awk '{print $5, $9}')"
./ticket-assistant --help | head -n 3
REMOTE

if [ "${INSTALL_SERVICE}" = "--install-service" ]; then
  echo "[3/3] 安装并重启 systemd 开机自启服务 ..."
  ssh "${TARGET}" "sudo cp '${REMOTE_DIR}/ticket-assistant.service' /etc/systemd/system/ticket-assistant.service && sudo systemctl daemon-reload && sudo systemctl enable ticket-assistant.service && sudo systemctl restart ticket-assistant.service && sudo systemctl --no-pager status ticket-assistant.service | head -n 15"
else
  echo "[3/3] 部署完成！"
  echo "  测试扬声器播报: ssh ${TARGET} '/home/radxa/ticket_assistant/ticket-assistant speak \"你好，鸭子扬声器测试成功\"'"
  echo "  单次扫描测试:   ssh ${TARGET} '/home/radxa/ticket_assistant/ticket-assistant scan --demo'"
  echo "  前台常驻运行:   ssh ${TARGET} '/home/radxa/ticket_assistant/ticket-assistant run -c /home/radxa/ticket_assistant/config.json'"
  echo "  安装开机自启:   ./deploy.sh ${TARGET} --install-service"
fi
