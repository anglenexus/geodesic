"""scripts/node_firewall.sh and its place in scripts/grpo_launch.sh: inbound only ssh, loopback, Docker's networks and
replies; the attacker of 2026-11-18 dropped both ways; applied after Docker starts and before any service listens."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FW = (ROOT / "scripts" / "node_firewall.sh").read_text()
LAUNCH = (ROOT / "scripts" / "grpo_launch.sh").read_text()


def test_inbound_policy_ends_in_drop_and_allows_only_what_the_runs_need():
    rules = [l.split("-A AEES_IN ", 1)[1] for l in FW.splitlines() if "-A AEES_IN " in l]
    assert rules[-1] == "-j DROP"
    assert "-p tcp --dport 22 -j ACCEPT" in rules and "-i lo -j ACCEPT" in rules
    assert "-m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT" in rules
    assert {"-i docker0 -j ACCEPT", "-i br+ -j ACCEPT", "-i veth+ -j ACCEPT"} <= set(rules)
    assert not any("--dport" in r and "22" not in r for r in rules)        # no other port opened


def test_attacker_is_dropped_both_ways_and_ahead_of_established():
    assert "ATTACKER=121.160.102.68" in FW
    assert "-A AEES_OUT -d $ATTACKER -j DROP" in FW and "-I AEES_IN 1 -s $ATTACKER -j DROP" in FW


def test_containers_reached_from_outside_are_dropped_in_dockers_hook():
    assert '-A AEES_FWD -i "$PUB" -j DROP' in FW and "DOCKER-USER 1 -j AEES_FWD" in FW


def test_launch_applies_it_after_docker_and_before_services_and_training():
    fw = LAUNCH.index('bash "$HERE/scripts/node_firewall.sh"')
    assert LAUNCH.index("sudo systemctl start docker") < fw < LAUNCH.index("tmux new -d -s services")
    assert fw < LAUNCH.index("tmux new -d -s train")


def test_scripts_parse():
    for s in ("node_firewall.sh", "grpo_launch.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / s)]).returncode == 0
