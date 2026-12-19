#!/bin/bash
# Arduino Mega에 firmware/NOVA_main 을 USB로 올린다.
# 올리기 전에 지금 Mega에 들어 있는 프로그램을 firmware/backup/ 에 먼저 저장한다.
#   사용:  bash firmware/upload_mega.sh            (포트 자동 찾기)
#          bash firmware/upload_mega.sh /dev/cu.usbmodem1101
#   되돌리기: bash firmware/upload_mega.sh --restore firmware/backup/mega_flash_YYYYmmdd-HHMMSS.hex
set -euo pipefail
CLI="/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources/arduino-cli"
AVR="$HOME/Library/Arduino15/packages/arduino/tools/avrdude/8.0.0-arduino1"
HERE="$(cd "$(dirname "$0")" && pwd)"
RESTORE=""
if [ "${1:-}" = "--restore" ]; then RESTORE="$2"; shift 2; fi
PORT="${1:-$(ls /dev/cu.usbmodem* /dev/cu.usbserial* /dev/cu.wchusbserial* 2>/dev/null | head -1 || true)}"
if [ -z "$PORT" ]; then
  echo "Mega USB 포트를 못 찾았어요. Mega의 USB 케이블을 Mac에 꽂아 주세요."
  exit 1
fi
avrdude() { "$AVR/bin/avrdude" -C "$AVR/etc/avrdude.conf" -p atmega2560 -c wiring -P "$PORT" -b 115200 -D "$@"; }
if [ -n "$RESTORE" ]; then
  echo "되돌리는 중: $RESTORE -> $PORT"
  avrdude -U "flash:w:$RESTORE:i"
  echo "완료"
  exit 0
fi
mkdir -p "$HERE/backup"
BACKUP="$HERE/backup/mega_flash_$(date +%Y%m%d-%H%M%S).hex"
echo "1/3 지금 Mega 프로그램 백업: $BACKUP"
avrdude -U "flash:r:$BACKUP:i"
echo "2/3 컴파일"
"$CLI" compile --fqbn arduino:avr:mega --libraries "$HOME/Library/Arduino15/libraries" "$HERE/NOVA_main"
echo "3/3 올리기: $PORT"
"$CLI" upload --fqbn arduino:avr:mega -p "$PORT" "$HERE/NOVA_main"
echo "완료. 되돌리려면: bash firmware/upload_mega.sh --restore $BACKUP"
