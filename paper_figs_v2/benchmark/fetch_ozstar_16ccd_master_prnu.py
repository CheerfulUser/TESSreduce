r"""ControlMaster-safe fetcher for OzSTAR 16-CCD master PRNU maps and benchmark outputs.

Enforces `ssh -O check ozstar.swin.edu.au` before every remote transfer so no fresh 2FA
connection is ever attempted, pulls `master_16ccd_prnu_results.json` and
`master_16ccd_9fields_slices.npz` into `../data/benchmark/bkg_review/ozstar_master_16ccd/`,
and syncs all 16 `master_prnu_cam{1..4}_ccd{1..4}.npz` maps plus the leave-pointing-cluster-out
`master_prnu_cam*_ccd*_excl_cluster*.npz` files required by local benchmark cutouts into
`~/.tessreduce/prnu/` (`--all-lco` optionally mirrors all ~210 LCO `.npz` variants).
"""
import argparse
import os
import subprocess
import sys

from astropy.io import fits
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

from multisector_prnu_fixtures import TARGET_FIELDS
from rereduce_transients_github_vs_new import TARGETS
from tessreduce.catalog_tools import cache_dir
from tessreduce.spline_background import _ang_sep_deg_prnu

HOST = 'ozstar.swin.edu.au'
REMOTE_RES = '/fred/oz335/rridden/tessreduce_bkg_bench/results_master_16ccd'
REMOTE_MASTER = '/fred/oz335/rridden/tessreduce_master_prnu'
LOCAL_OUT = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review', 'ozstar_master_16ccd')


def _require_cm():
	res = subprocess.run(['ssh', '-O', 'check', HOST], capture_output=True, text=True)
	if res.returncode != 0:
		print('status=controlmaster_closed; aborting without opening new connection', flush=True)
		sys.exit(2)


def _rsync(remote_src, local_dst, extra_args=None):
	_require_cm()
	os.makedirs(local_dst, exist_ok=True)
	cmd = [
		'rsync', '-az', '--chmod=u+rw,go+r',
		'-e', 'ssh -o BatchMode=yes',
	]
	if extra_args:
		cmd.extend(extra_args)
	cmd.extend([f'{HOST}:{remote_src}', local_dst + '/'])
	res = subprocess.run(cmd, capture_output=True, text=True)
	if res.returncode != 0:
		raise RuntimeError(f'rsync failed ({remote_src} -> {local_dst}): {res.stderr.strip()}')


def _find_needed_lco_files(prnu_dir):
	"""Inspect local benchmark TPFs + 9-field fixtures against the 16 base `.npz` manifests
	to list every `master_prnu_cam{C}_ccd{D}_excl_cluster{cid}.npz` needed for strict LCO."""
	specs = []
	for finfo in TARGET_FIELDS.values():
		specs.append((int(finfo['sector']), int(finfo['camera']), int(finfo['ccd']), None, None))
	for t_cfg in TARGETS:
		tpf_p = t_cfg['tpf']
		if not os.path.isfile(tpf_p):
			continue
		with fits.open(tpf_p, memmap=True) as hdul:
			h0 = hdul[0].header
			sec = int(h0.get('SECTOR', 0) or 0)
			cam = int(h0.get('CAMERA', 0) or 0)
			ccd = int(h0.get('CCD', 0) or 0)
			ra_t = h0.get('RA_OBJ', None)
			dec_t = h0.get('DEC_OBJ', None)
			if sec > 0 and cam in (1, 2, 3, 4) and ccd in (1, 2, 3, 4):
				specs.append((sec, cam, ccd, ra_t, dec_t))

	needed = set()
	for sec, cam, ccd, ra_t, dec_t in specs:
		base_p = os.path.join(prnu_dir, f'master_prnu_cam{cam}_ccd{ccd}.npz')
		if not os.path.isfile(base_p):
			continue
		with np.load(base_p, allow_pickle=False) as z:
			don_sec = np.asarray(z['donor_sectors'], dtype=np.int64) if 'donor_sectors' in z.files else np.empty(0, dtype=np.int64)
			don_cid = np.asarray(z['donor_cluster_ids'], dtype=np.int64) if 'donor_cluster_ids' in z.files else np.empty(0, dtype=np.int64)
			cl_ra = np.asarray(z['cluster_ra_deg'], dtype=np.float64) if 'cluster_ra_deg' in z.files else np.empty(0, dtype=np.float64)
			cl_dec = np.asarray(z['cluster_dec_deg'], dtype=np.float64) if 'cluster_dec_deg' in z.files else np.empty(0, dtype=np.float64)
		if np.any(don_sec == sec) and len(don_cid) == len(don_sec):
			cid = int(don_cid[int(np.flatnonzero(don_sec == sec)[0])])
			needed.add(f'master_prnu_cam{cam}_ccd{ccd}_excl_cluster{cid}.npz')
		elif len(cl_ra) > 0:
			try:
				import logging
				import tesswcs
				lvl = tesswcs.log.level
				tesswcs.log.setLevel(logging.ERROR)
				try:
					wf = tesswcs.WCS.from_sector(sec, cam, ccd)
					sc = wf.pixel_to_world(1067.5, 1023.5)
					rc, dc = float(sc.ra.deg), float(sc.dec.deg)
				finally:
					tesswcs.log.setLevel(lvl)
				seps = [_ang_sep_deg_prnu(rc, dc, cl_ra[k], cl_dec[k]) for k in range(len(cl_ra))]
				if seps and min(seps) <= 4.0:
					cid = int(np.argmin(seps))
					needed.add(f'master_prnu_cam{cam}_ccd{ccd}_excl_cluster{cid}.npz')
			except Exception:
				if ra_t is not None and dec_t is not None:
					seps = [_ang_sep_deg_prnu(float(ra_t), float(dec_t), cl_ra[k], cl_dec[k]) for k in range(len(cl_ra))]
					if seps and min(seps) <= 12.0:
						for k, sv in enumerate(seps):
							if sv <= 12.0:
								needed.add(f'master_prnu_cam{cam}_ccd{ccd}_excl_cluster{k}.npz')
	return sorted(needed)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--prnu-dir', default=None)
	ap.add_argument('--all-lco', action='store_true', help='Mirror all ~210 excl_cluster .npz variants (~1.7 GB)')
	ap.add_argument('--allow-pre-b3', action='store_true', help='Pull .pre_b3.json while B3 10k-frame timing finishes')
	args = ap.parse_args()

	prnu_dir = os.path.abspath(args.prnu_dir or cache_dir('prnu'))
	_require_cm()

	chk = subprocess.run(
		[
			'ssh', '-o', 'BatchMode=yes', HOST,
			f'if [ -f {REMOTE_RES}/master_16ccd_prnu_results.json ]; then echo FINAL; '
			f'elif [ -f {REMOTE_RES}/master_16ccd_prnu_results.json.pre_b3.json ]; then echo PRE_B3; '
			f'else echo NONE; fi; du -sh {REMOTE_MASTER}',
		],
		capture_output=True, text=True,
	)
	lines = [ln.strip() for ln in chk.stdout.splitlines() if ln.strip()]
	state = lines[0] if lines else 'NONE'
	if state == 'NONE' or (state == 'PRE_B3' and not args.allow_pre_b3):
		raise RuntimeError(f'Remote collector final JSON not ready yet (state={state})')
	print(f'remote_state={state} remote_master_size={lines[-1] if len(lines) > 1 else "?"}', flush=True)

	if state == 'FINAL':
		_rsync(f'{REMOTE_RES}/master_16ccd_prnu_results.json', LOCAL_OUT)
	else:
		_rsync(f'{REMOTE_RES}/master_16ccd_prnu_results.json.pre_b3.json', LOCAL_OUT)
		os.replace(
			os.path.join(LOCAL_OUT, 'master_16ccd_prnu_results.json.pre_b3.json'),
			os.path.join(LOCAL_OUT, 'master_16ccd_prnu_results.json'),
		)
	_rsync(f'{REMOTE_RES}/master_16ccd_9fields_slices.npz', LOCAL_OUT)
	print(f'pulled_results={LOCAL_OUT} ({state})', flush=True)

	if args.all_lco:
		_rsync(
			f'{REMOTE_MASTER}/',
			prnu_dir,
			extra_args=['--include=master_prnu_cam*.npz', '--exclude=*'],
		)
	else:
		_rsync(
			f'{REMOTE_MASTER}/',
			prnu_dir,
			extra_args=['--include=master_prnu_cam?_ccd?.npz', '--exclude=*'],
		)
		lco_files = _find_needed_lco_files(prnu_dir)
		if lco_files:
			inc_args = [f'--include={fn}' for fn in lco_files] + ['--exclude=*']
			_rsync(f'{REMOTE_MASTER}/', prnu_dir, extra_args=inc_args)
		print(f'pulled_needed_lco={lco_files}', flush=True)

	n_npz = len([f for f in os.listdir(prnu_dir) if f.startswith('master_prnu_cam') and f.endswith('.npz')])
	print(f'pulled_prnu_dir={prnu_dir} n_npz={n_npz}', flush=True)


if __name__ == '__main__':
	main()
