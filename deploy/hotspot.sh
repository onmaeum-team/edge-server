#!/bin/bash
set -e
IFACE=${IFACE:-wlan0}
SSID=${SSID:-ONMAEUM}
PASS=${PASS:?PASS 에 8자 이상 비밀번호를 넣어 실행하세요}
nmcli dev wifi hotspot ifname "$IFACE" ssid "$SSID" password "$PASS"
nmcli connection modify Hotspot connection.autoconnect yes
IP=$(ip -4 addr show "$IFACE" | awk '/inet /{print $2}' | cut -d/ -f1)
echo "핫스팟: $SSID"
echo "앱 주소: http://$IP:8080"
