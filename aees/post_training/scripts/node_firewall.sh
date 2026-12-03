#!/bin/bash
# On a GPU node: inbound only ssh, loopback, Docker's own networks and replies to our outbound connections. Ray's job
# API (dashboard agent, port 52365) has no authentication; on 2026-11-18 it was used from outside to run reverse shells
# and a hidden GPU workload on two nodes. Run before anything listens (scripts/grpo_launch.sh, after every restart).
# Rules live in their own chains, so removing them is:
#   sudo iptables -D INPUT -j AEES_IN; sudo iptables -D OUTPUT -j AEES_OUT; sudo iptables -D DOCKER-USER -j AEES_FWD
#   sudo ip6tables -D INPUT -j AEES_IN
set -eu
ATTACKER=121.160.102.68
for ipt in iptables ip6tables; do
  sudo $ipt -N AEES_IN 2>/dev/null || sudo $ipt -F AEES_IN
  sudo $ipt -A AEES_IN -i lo -j ACCEPT
  sudo $ipt -A AEES_IN -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT
  sudo $ipt -A AEES_IN -p tcp --dport 22 -j ACCEPT
  sudo $ipt -A AEES_IN -i docker0 -j ACCEPT
  sudo $ipt -A AEES_IN -i br+ -j ACCEPT
  sudo $ipt -A AEES_IN -i veth+ -j ACCEPT
  [ $ipt = iptables ] && sudo $ipt -A AEES_IN -p icmp -j ACCEPT || sudo $ipt -A AEES_IN -p ipv6-icmp -j ACCEPT
  sudo $ipt -A AEES_IN -j DROP
  sudo $ipt -C INPUT -j AEES_IN 2>/dev/null || sudo $ipt -I INPUT 1 -j AEES_IN
done
# containers reached from outside go through FORWARD: the same policy in Docker's user hook, for the public interface
PUB=$(ip route show default | awk '{print $5; exit}')
sudo iptables -N AEES_FWD 2>/dev/null || sudo iptables -F AEES_FWD
sudo iptables -A AEES_FWD -i "$PUB" -m conntrack --ctstate ESTABLISHED,RELATED -j RETURN
sudo iptables -A AEES_FWD -i "$PUB" -j DROP
sudo iptables -C DOCKER-USER -j AEES_FWD 2>/dev/null || sudo iptables -I DOCKER-USER 1 -j AEES_FWD
# the attacker, both directions (cuts the live reverse shell: its packets now drop)
sudo iptables -N AEES_OUT 2>/dev/null || sudo iptables -F AEES_OUT
sudo iptables -A AEES_OUT -d $ATTACKER -j DROP
sudo iptables -C OUTPUT -j AEES_OUT 2>/dev/null || sudo iptables -I OUTPUT 1 -j AEES_OUT
sudo iptables -I AEES_IN 1 -s $ATTACKER -j DROP
echo "FIREWALL $(hostname): public interface $PUB"
sudo iptables -S AEES_IN | head -12
