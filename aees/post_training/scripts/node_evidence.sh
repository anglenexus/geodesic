#!/bin/bash
# On a GPU node, read-only: what an intrusion left running (Ray jobs and their logs, sockets, the process tree, GPU
# processes, suspicious processes' command line, environment, files and binary, recent files in the Miles container),
# into <dir> (default /data/incident_1118/<host>) on the data disk. Run by scripts/node_guard.py before it stops or
# kills anything.   bash scripts/node_evidence.sh [dir]
set -u
E=${1:-/data/incident_1118/$(hostname)}; sudo mkdir -p $E; sudo chown "${SUDO_USER:-$USER}" $E
C=$(sudo docker ps --format "{{.Names}} {{.Image}}" | awk '/miles/ {print $1}' | head -1)
date -u > $E/collected_at_utc.txt
sudo docker exec $C bash -c "ray job list --address http://127.0.0.1:8265 2>/dev/null" > $E/ray_jobs.txt 2>&1
for j in $(grep -o -E "raysubmit_[A-Za-z0-9]+" $E/ray_jobs.txt | sort -u); do
  if ! grep -A0 "$j" $E/ray_jobs.txt | grep -q "miles/train.py"; then
    sudo docker exec $C bash -c "ray job logs $j --address http://127.0.0.1:8265 2>&1 | tail -c 200000" > $E/job_${j}.log 2>&1
  fi
done
sudo ss -tnpa > $E/ss_all.txt 2>&1
grep -E "121\.160\.102\.68" $E/ss_all.txt > $E/ss_attacker.txt
ps -eo pid,ppid,user,lstart,etime,pcpu,pmem,cmd --forest > $E/ps_forest.txt
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > $E/gpu_apps.csv 2>&1
for p in $(ps -eo pid,cmd | awk '$2 == "sglang::scheduler" && NF == 2 {print $1}') \
         $(grep -o -E "pid=[0-9]+" $E/ss_attacker.txt | cut -d= -f2 | sort -u); do
  d=$E/proc_$p; mkdir -p $d
  sudo cat /proc/$p/cmdline | tr '\0' ' ' > $d/cmdline 2>/dev/null
  sudo cat /proc/$p/environ | tr '\0' '\n' > $d/environ 2>/dev/null
  sudo ls -l /proc/$p/cwd /proc/$p/exe > $d/links 2>&1
  sudo ls -la /proc/$p/fd > $d/fds 2>&1
  sudo cp /proc/$p/exe $d/exe.bin 2>/dev/null && sha256sum $d/exe.bin > $d/exe.sha256
  sudo cat /proc/$p/status > $d/status 2>/dev/null
done
sudo docker exec $C bash -c "ls -la /tmp /root /root/.ssh 2>&1; crontab -l 2>&1; ls -la /etc/cron* 2>&1" > $E/container_files.txt 2>&1
sudo docker exec $C bash -c "find / -xdev -newer /root/post_training/configs/pins.sh -type f \
  \( -path /proc -o -path /sys -o -path /root/ckpt -o -path /root/models -o -path /tmp/ray \) -prune -o -type f -mmin -180 -print 2>/dev/null | head -500" > $E/container_recent_files.txt 2>&1
sudo cp ~/.ssh/authorized_keys $E/host_authorized_keys 2>/dev/null; sudo crontab -l > $E/host_root_crontab.txt 2>&1
sudo chown -R "${SUDO_USER:-$USER}" $E
echo "EVIDENCE $(hostname): $(ls $E | wc -l) items; attacker connections: $(wc -l < $E/ss_attacker.txt)"
