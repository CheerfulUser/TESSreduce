#!/bin/bash
# Wait for Vizier, then run all outstanding reductions sequentially.
V1PY=/Users/rridden/Documents/work/code/tess/tessreduce_v1_env/bin/python
V1PATH=/Users/rridden/Documents/work/code/tess/tessreduce_v1_a6f3c39
until curl -s -m 30 -o /dev/null -w '%{http_code}' "https://vizier.cds.unistra.fr/viz-bin/asu-tsv?-source=I/355/gaiadr3&-c=30.27%2B24.51&-c.rs=60&-out=Source" | grep -q 200; do
    echo "$(date +%H:%M) vizier unreachable"; sleep 300
done
echo "$(date +%H:%M) vizier back"
for n in sn2020yzo sn2020adw grb191016a; do
    python3 -u reduce_target.py $n > logs/$n.log 2>&1; tail -1 logs/$n.log
done
for s in 61 7; do
    python3 -u exoplanet_toi519.py $s > logs/toi519_s$s.log 2>&1; tail -1 logs/toi519_s$s.log
done
for n in sn2020cdj sn2020adw sn2020yzo sn2020fqv grb191016a dn_sdssj1227; do
    PYTHONPATH=$V1PATH $V1PY -u run_v1.py $n > logs/v1_$n.log 2>&1; tail -1 logs/v1_$n.log
done
