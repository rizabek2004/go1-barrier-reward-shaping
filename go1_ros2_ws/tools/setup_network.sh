#!/usr/bin/env bash
# Put the PC's wired port on the Go1's network (192.168.123.0/24) with a NetworkManager profile "go1":
# static 192.168.123.162/24, no gateway and never the default route (Wi-Fi keeps the internet), reconnects on boot.
# The robot's motion controller (low level) is 192.168.123.10; its Raspberry Pi 192.168.123.161.
#   tools/setup_network.sh [interface]        create / update and bring up the profile (default: eno1)
#   tools/setup_network.sh --remove           delete the profile
#   tools/setup_network.sh --check            ping the robot's computers
set -u
NAME=go1
IP=${GO1_PC_IP:-192.168.123.162/24}
case "${1:-}" in
  --remove) nmcli connection delete "$NAME"; exit $? ;;
  --check)
    for h in 192.168.123.10 192.168.123.161 192.168.123.13 192.168.123.14 192.168.123.15; do
      if ping -c 1 -W 1 "$h" >/dev/null 2>&1; then echo "$h  reachable"; else echo "$h  no reply"; fi
    done
    echo "(192.168.123.10 = motion controller, the bridge's target; .161 = Raspberry Pi; .13-.15 = Jetson boards)"
    exit 0 ;;
esac
IFACE=${1:-eno1}
if nmcli -t -f NAME connection show | grep -qx "$NAME"; then
  nmcli connection modify "$NAME" connection.interface-name "$IFACE" ipv4.method manual ipv4.addresses "$IP" \
    ipv4.gateway "" ipv4.never-default yes ipv6.method disabled connection.autoconnect yes connection.autoconnect-priority 10
else
  nmcli connection add type ethernet con-name "$NAME" ifname "$IFACE" ipv4.method manual ipv4.addresses "$IP" \
    ipv4.never-default yes ipv6.method disabled connection.autoconnect yes connection.autoconnect-priority 10
fi
nmcli connection up "$NAME"
ip -br addr show "$IFACE"
