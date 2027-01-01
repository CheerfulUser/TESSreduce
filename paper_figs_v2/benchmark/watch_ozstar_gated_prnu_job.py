"""Background daemon watcher for OzSTAR Slurm job `27116400` (`tessreduce-gated-prnu-flats`).
Polls every 60 s via existing ControlMaster (`ssh -O check ozstar.swin.edu.au`), logs forward
progress + `sstat`/`sacct` MaxRSS & CPU time, and pulls `gated_multisector_prnu_results.json`
and `gated_multisector_prnu_maps.npz` locally on `COMPLETED`.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
LOCAL_OUT = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review', 'ozstar_prnu_gated')
REMOTE_OUT = '/fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_gated'
REMOTE_LOG_DIR = '/fred/oz335/rridden/tessreduce_bkg_bench/logs'


def _ssh(cmd):
	chk = subprocess.run(['ssh', '-O', 'check', 'ozstar.swin.edu.au'], capture_output=True, text=True)
	if chk.returncode != 0:
		raise RuntimeError(f'OzSTAR ControlMaster not active: {chk.stderr.strip()}')
	return subprocess.run(['ssh', 'ozstar.swin.edu.au', cmd], capture_output=True, text=True)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--job', required=True)
	ap.add_argument('--interval', type=int, default=60)
	args = ap.parse_args()
	jid = str(args.job).strip()
	os.makedirs(LOCAL_OUT, exist_ok=True)

	last_lines = 0
	while True:
		ts = time.strftime('%Y-%m-%dT%H:%M:%S')
		cmd = (
			f"squeue -j {jid} -h -o '%T|%M|%R'; "
			f"echo '---SACCT---'; "
			f"sacct -j {jid} --format=JobID,State,Elapsed,MaxRSS,TotalCPU -n -P; "
			f"echo '---SSTAT---'; "
			f"sstat -j {jid}.batch --format=MaxRSS,AveCPU -n -P 2>/dev/null || true; "
			f"echo '---LOG---'; "
			f"wc -l {REMOTE_LOG_DIR}/gated_prnu_flats_{jid}.out 2>/dev/null || echo '0'; "
			f"tail -n 12 {REMOTE_LOG_DIR}/gated_prnu_flats_{jid}.out 2>/dev/null || true; "
			f"echo '---ERR---'; "
			f"tail -n 8 {REMOTE_LOG_DIR}/gated_prnu_flats_{jid}.err 2>/dev/null || true"
		)
		res = _ssh(cmd)
		txt = res.stdout
		parts = txt.split('---SACCT---')
		sq_line = parts[0].strip()
		rest = parts[1] if len(parts) > 1 else ''
		sacct_part, rest2 = (rest.split('---SSTAT---') + [''])[:2]
		sstat_part, rest3 = (rest2.split('---LOG---') + [''])[:2]
		log_part, err_part = (rest3.split('---ERR---') + [''])[:2]

		log_lines = [ln for ln in log_part.strip().splitlines() if ln.strip()]
		n_lines = 0
		if log_lines:
			try:
				n_lines = int(log_lines[0].strip().split()[0])
				log_tail = '\n  '.join(log_lines[1:])
			except ValueError:
				log_tail = '\n  '.join(log_lines)
		else:
			log_tail = ''

		print(
			f"[{ts}] job={jid} squeue={sq_line or 'NONE'} sstat={sstat_part.strip() or 'n/a'} "
			f"log_lines={n_lines} (+{n_lines - last_lines})",
			flush=True,
		)
		if log_tail and n_lines != last_lines:
			print(f"  {log_tail}", flush=True)
		if err_part.strip():
			print(f"  [STDERR] {err_part.strip()}", flush=True)
		last_lines = n_lines

		if not sq_line:
			# Job left squeue: check terminal state in sacct
			states = []
			for ln in sacct_part.strip().splitlines():
				cols = ln.split('|')
				if len(cols) >= 2 and cols[0] == jid:
					states.append(cols[1].split()[0])
			term = states[0] if states else 'UNKNOWN'
			print(f"[{ts}] job={jid} TERMINAL_STATE={term}\n{sacct_part.strip()}", flush=True)
			if term == 'COMPLETED':
				for fn in ('gated_multisector_prnu_results.json', 'gated_multisector_prnu_maps.npz'):
					scp_res = subprocess.run(
						['scp', f'ozstar.swin.edu.au:{REMOTE_OUT}/{fn}', os.path.join(LOCAL_OUT, fn)],
						capture_output=True, text=True,
					)
					if scp_res.returncode != 0:
						raise RuntimeError(f'Failed to pull {fn}: {scp_res.stderr}')
					print(f"[{ts}] pulled {fn} -> {os.path.join(LOCAL_OUT, fn)}", flush=True)
				print(f"[{ts}] WATCHER_DONE_SUCCESS", flush=True)
				return
			if term in ('FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL'):
				sys.exit(2)
		time.sleep(max(15, int(args.interval)))


if __name__ == '__main__':
	main()
