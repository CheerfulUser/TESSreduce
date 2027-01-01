"""ControlMaster-safe OzSTAR Slurm job watcher & product fetcher for `multisector-prnu-pilot`.

Strictly enforces `ssh -O check ozstar.swin.edu.au` before every SSH/SCP invocation so it
never opens fresh 2FA connections if the ControlMaster expires, polls forward progress every
45 s, exits on any terminal Slurm state, and pulls `multisector_prnu_pilot_results.json`,
`multisector_prnu_pilot_maps.npz`, and the Slurm `.out` log into:
  `paper_figs_v2/data/benchmark/bkg_review/ozstar_prnu_pilot/`
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_OUT = os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review', 'ozstar_prnu_pilot'))
HOST = 'ozstar.swin.edu.au'
REMOTE_BENCH = '/fred/oz335/rridden/tessreduce_bkg_bench'


def _cm_alive():
	res = subprocess.run(['ssh', '-O', 'check', HOST], capture_output=True, text=True)
	return res.returncode == 0


def _ssh(cmd):
	if not _cm_alive():
		print('status=controlmaster_closed; stopping without attempting fresh login', flush=True)
		sys.exit(2)
	res = subprocess.run(['ssh', '-o', 'BatchMode=yes', HOST, cmd], capture_output=True, text=True)
	return res.returncode, res.stdout.strip(), res.stderr.strip()


def _scp_pull(remote_path, local_dir):
	if not _cm_alive():
		print('status=controlmaster_closed_before_scp', flush=True)
		sys.exit(2)
	os.makedirs(local_dir, exist_ok=True)
	res = subprocess.run(
		['scp', '-o', 'BatchMode=yes', f'{HOST}:{remote_path}', local_dir + '/'],
		capture_output=True, text=True,
	)
	if res.returncode != 0:
		raise RuntimeError(f'scp failed for {remote_path}: {res.stderr}')


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--job-id', required=True)
	ap.add_argument('--poll-s', type=int, default=45)
	args = ap.parse_args()
	jid = str(args.job_id).strip()

	remote_log = f'{REMOTE_BENCH}/logs/multisector-prnu-pilot-{jid}.out'
	remote_err = f'{REMOTE_BENCH}/logs/multisector-prnu-pilot-{jid}.err'
	remote_res = f'{REMOTE_BENCH}/results_prnu_pilot'

	while True:
		cmd = (
			f"st=$(squeue -j {jid} -h -o '%T|%M|%N' 2>/dev/null || true); "
			f"if [ -z \"$st\" ]; then "
			f"  ac=$(sacct -j {jid} --format=JobID,State,Elapsed,MaxRSS,TotalCPU -n -P 2>/dev/null | tr '\\n' ';'); "
			f"  echo \"DONE|$ac\"; "
			f"else "
			f"  ss=$(sstat -j {jid}.batch --format=AveCPU,MaxRSS -n -P 2>/dev/null | head -n 1 || true); "
			f"  nlines=$(wc -l < {remote_log} 2>/dev/null || echo 0); "
			f"  last=$(tail -n 2 {remote_log} 2>/dev/null | tr '\\n' ' ' || true); "
			f"  echo \"LIVE|$st|sstat=$ss|lines=$nlines|$last\"; "
			f"fi"
		)
		rc, out, err = _ssh(cmd)
		if rc != 0:
			print(f'ssh_error rc={rc} err={err}', flush=True)
			sys.exit(1)
		print(f'[{time.strftime("%H:%M:%S")}] {out}', flush=True)
		if out.startswith('DONE|'):
			break
		time.sleep(args.poll_s)

	# Print full job log summary and pull results if present
	rc, tail_out, _ = _ssh(f"tail -n 45 {remote_log} 2>/dev/null || true; echo '=== ERR ==='; tail -n 25 {remote_err} 2>/dev/null || true")
	print(tail_out, flush=True)

	rc_f, has_files, _ = _ssh(f"test -f {remote_res}/multisector_prnu_pilot_results.json && echo YES || echo NO")
	if has_files.strip() == 'YES':
		_scp_pull(f'{remote_res}/multisector_prnu_pilot_results.json', LOCAL_OUT)
		_scp_pull(f'{remote_res}/multisector_prnu_pilot_maps.npz', LOCAL_OUT)
		_scp_pull(remote_log, LOCAL_OUT)
		print(f'pulled_to={LOCAL_OUT}', flush=True)
	else:
		print('status=no_result_json_written', flush=True)
		sys.exit(1)


if __name__ == '__main__':
	main()
