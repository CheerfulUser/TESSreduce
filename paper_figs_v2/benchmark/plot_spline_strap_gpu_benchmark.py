"""Generate B-spline + physical additive strap GPU/CPU speedup and photometric quality
comparison figures from the saved `bench_spline_strap_gpu.py` and `bench_gpu_vs_cpu.py`
JSON and CSV outputs on disk.

Outputs (under /Users/rridden/Documents/work/code/tess/tessellate_test/gpu_feasibility/results/figures/):
  - gpu_spline_strap_speedup_stages.pdf / .png
  - gpu_spline_strap_quality_improvement.pdf / .png
  - gpu_spline_strap_summary_metrics.json
"""
import argparse
import json
import os
import subprocess

import matplotlib
matplotlib.use('pgf')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd


plt.rcParams.update({
	'pgf.texsystem': 'pdflatex',
	'pgf.rcfonts': False,
	'text.usetex': True,
	'font.family': 'serif',
	'font.size': 9,
	'axes.labelsize': 12,
	'axes.titlesize': 9.2,
	'xtick.labelsize': 9,
	'ytick.labelsize': 9,
	'legend.fontsize': 8.5,
	'axes.unicode_minus': False,
	'pdf.fonttype': 42,
	'ps.fonttype': 42,
	'savefig.dpi': 300,
})

fig_width_pt = 240.0
inches_per_pt = 1.0 / 72.27
fig_width = fig_width_pt * inches_per_pt

DEFAULT_RESULTS = '/Users/rridden/Documents/work/code/tess/tessellate_test/gpu_feasibility/results'


def robust_sigma(x):
	x = np.asarray(x, dtype=float)
	x = x[np.isfinite(x)]
	if len(x) == 0:
		return np.nan
	med = np.median(x)
	return 1.4826 * np.median(np.abs(x - med))


def median_bins(x, y, bin_edges, min_n=3):
	x = np.asarray(x, dtype=float)
	y = np.asarray(y, dtype=float)
	nb = len(bin_edges) - 1
	xc = np.full(nb, np.nan)
	ym = np.full(nb, np.nan)
	ye = np.full(nb, np.nan)
	for i in range(nb):
		sel = np.isfinite(x) & np.isfinite(y) & (x >= bin_edges[i]) & (x < bin_edges[i + 1])
		n = int(sel.sum())
		if n >= min_n:
			vals = y[sel]
			xc[i] = 0.5 * (bin_edges[i] + bin_edges[i + 1])
			ym[i] = np.median(vals)
			ye[i] = 1.2533 * robust_sigma(vals) / np.sqrt(n)
	return xc, ym, ye


def save_pdf_and_png(fig, pdf_path):
	os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
	fig.savefig(pdf_path, bbox_inches='tight', dpi=300)
	png_path = os.path.splitext(pdf_path)[0] + '.png'
	try:
		fig.savefig(png_path, bbox_inches='tight', dpi=300)
	except Exception:
		subprocess.run(['sips', '-s', 'format', 'png', pdf_path, '--out', png_path],
					   check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
	plt.close(fig)
	print('Saved:', pdf_path)


def load_json(results_dir, name):
	with open(os.path.join(results_dir, name)) as f:
		return json.load(f)


def sum_stage(stages, key):
	if not stages:
		return 0.0
	vals = stages.get(key, [])
	return float(np.sum(vals)) if vals else 0.0


def make_speedup_figure(yzo_sp, toi_sp, s27_sp, yzo_leg, toi_leg, s27_leg, out_dir):
	fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.05 * fig_width, 1.32 * fig_width))
	plt.subplots_adjust(wspace=0.42)

	labels = [
		r'SN 2020yzo' + '\n' + r'($90^2 \times 3{,}445$)',
		r'TOI-519' + '\n' + r'($90^2 \times 10{,}654$)',
		r'S27 Cut 50' + '\n' + r'($266^2 \times 3{,}351$)',
	]
	sp_runs = [yzo_sp, toi_sp, s27_sp]
	leg_runs = [yzo_leg, toi_leg, s27_leg]
	y = np.arange(len(sp_runs))
	h = 0.20

	dev_cpu_t = np.array([r['timing']['reduce_dev_cpu_estimated_s'] for r in leg_runs])
	def_gpu_t = np.array([r['timing']['default_gpu_s'] for r in sp_runs])
	spl_cpu_t = np.array([r['timing']['spline_cpu_s'] for r in sp_runs])
	spl_gpu_t = np.array([r['timing']['spline_gpu_s'] for r in sp_runs])

	ax1.barh(y + 1.5 * h, dev_cpu_t, height=h, color='0.55', edgecolor='none', label='Legacy CPU (8c)')
	ax1.barh(y + 0.5 * h, def_gpu_t, height=h, color='k', edgecolor='none', label='Legacy GPU (A100)')
	ax1.barh(y - 0.5 * h, spl_cpu_t, height=h, color='#009E73', edgecolor='none', label='Spline+Strap CPU (4c)')
	ax1.barh(y - 1.5 * h, spl_gpu_t, height=h, color='royalblue', edgecolor='none', label='Spline+Strap GPU (A100)')

	for i in range(len(sp_runs)):
		sp_tot = dev_cpu_t[i] / spl_gpu_t[i]
		sp_gpu = def_gpu_t[i] / spl_gpu_t[i]
		ax1.text(spl_gpu_t[i] * 1.12, y[i] - 1.5 * h,
				 rf'${spl_gpu_t[i]:.1f}\,\mathrm{{s}}\;({sp_tot:.0f}\times\,\mathrm{{CPU}},\;{sp_gpu:.1f}\times\,\mathrm{{GPU}})$',
				 va='center', ha='left', fontsize=7.6, color='royalblue')

	ax1.set_xscale('log')
	ax1.set_yticks(y)
	ax1.set_yticklabels(labels)
	ax1.invert_yaxis()
	ax1.set_xlim(1.5, max(def_gpu_t.max(), dev_cpu_t.max()) * 2.8)
	ax1.set_ylim(len(sp_runs) - 0.52, -0.82)
	ax1.set_xlabel('End-to-End Reduction Runtime (s)')
	ax1.set_title('Full-Sector Runtime Across Background Models')
	ax1.legend(loc='upper center', ncol=2, frameon=False, fontsize=7.3, columnspacing=1.0, handletextpad=0.4)

	# Panel 2: S27 Cut 50 (266x266 TESSELLATE production cut) apples-to-apples stage breakdown
	sd = s27_sp['timing']['stages_default_gpu'] or {}
	ss = s27_sp['timing']['stages_spline_gpu'] or {}

	def_bkg_only = sum_stage(sd, 'background (pass 1)') + sum_stage(sd, 'background (pass 2)')
	spl_bkg_only = sum_stage(ss, 'background (spline + strap)')

	def_align_tot = sum_stage(sd, 'alignment') + sum_stage(sd, 'difference imaging setup')
	spl_align_tot = sum_stage(ss, 'alignment') + sum_stage(ss, 'difference imaging setup')

	stage_rows = [
		('Background Solver', def_bkg_only, spl_bkg_only),
		('Align + Shift Refine', def_align_tot, spl_align_tot),
		('Ref. + Source Mask', sum_stage(sd, 'reference frame') + sum_stage(sd, 'source mask'),
		 sum_stage(ss, 'reference frame') + sum_stage(ss, 'source mask')),
		('Correlation Corr.', sum_stage(sd, 'correlation correction'), sum_stage(ss, 'correlation correction')),
		('Kernel Matching', sum_stage(sd, 'kernel matching'), sum_stage(ss, 'kernel matching')),
		('Field Calibration', sum_stage(sd, 'field calibration'), sum_stage(ss, 'field calibration')),
	]

	ys = np.arange(len(stage_rows))
	hs = 0.34
	d_vals = np.array([max(v[1], 0.02) for v in stage_rows])
	s_vals = np.array([max(v[2], 0.02) for v in stage_rows])

	ax2.barh(ys + hs / 2, d_vals, height=hs, color='k', edgecolor='none')
	ax2.barh(ys - hs / 2, s_vals, height=hs, color='royalblue', edgecolor='none')
	for i, (_, td, ts) in enumerate(stage_rows):
		if ts > 0 and td / max(ts, 1e-3) >= 1.5:
			ax2.text(max(ts, 0.02) * 1.15, ys[i] - hs / 2, rf'${td / ts:.1f}\times$',
					 va='center', ha='left', fontsize=8.0, color='royalblue')

	ax2.set_xscale('log')
	ax2.set_yticks(ys)
	ax2.set_yticklabels([v[0] for v in stage_rows])
	ax2.invert_yaxis()
	ax2.set_xlim(0.02, max(d_vals) * 2.8)
	ax2.set_xlabel('A100 Stage Runtime on $266^2$ Cut (s)')
	ax2.set_title('S27 Cut 50 A100 Stages (black: legacy, blue: spline)')

	pdf_path = os.path.join(out_dir, 'gpu_spline_strap_speedup_stages.pdf')
	save_pdf_and_png(fig, pdf_path)
	return pdf_path


def make_quality_figure(yzo_sp, toi_sp, s27_sp, yzo_leg_q5, results_dir, out_dir):
	fig = plt.figure(figsize=(3.05 * fig_width, 2.02 * fig_width))
	gs = GridSpec(2, 2, figure=fig, height_ratios=[1.65, 1.18], hspace=0.48, wspace=0.30)

	# Top-left: TOI-519 day-scale 12-h slow RMS vs TESS Magnitude (highlighting strap stars!)
	ax_sl = fig.add_subplot(gs[0, 0])
	ax_par = fig.add_subplot(gs[1, 0])

	toi_lbl = toi_sp['label']
	df_def = pd.read_csv(os.path.join(results_dir, f'{toi_lbl}_default_gpu_stars.csv'))
	df_spc = pd.read_csv(os.path.join(results_dir, f'{toi_lbl}_spline_cpu_stars.csv'))
	df_spg = pd.read_csv(os.path.join(results_dir, f'{toi_lbl}_spline_gpu_stars.csv'))

	strap_cols = np.asarray(toi_sp['spline_diagnostics_gpu'].get('strap_cols', []), dtype=float)
	if len(strap_cols) > 0:
		is_strap = np.min(np.abs(df_def['x'].to_numpy(dtype=float)[:, None] - strap_cols[None, :]), axis=1) <= 1.5
	else:
		is_strap = np.zeros(len(df_def), dtype=bool)

	ok_d = np.isfinite(df_def['mag']) & np.isfinite(df_def['slow_ppm']) & (df_def['slow_ppm'] > 0)
	ok_s = np.isfinite(df_spg['mag']) & np.isfinite(df_spg['slow_ppm']) & (df_spg['slow_ppm'] > 0)

	ax_sl.plot(df_def.loc[ok_d & (~is_strap), 'mag'], df_def.loc[ok_d & (~is_strap), 'slow_ppm'],
			   'o', color='k', ms=2.2, mew=0, alpha=0.45)
	ax_sl.plot(df_spg.loc[ok_s & (~is_strap), 'mag'], df_spg.loc[ok_s & (~is_strap), 'slow_ppm'],
			   'o', color='royalblue', ms=2.2, mew=0, alpha=0.60)

	# Highlight strap-centered stars and draw vertical improvement connectors
	st_both = ok_d & ok_s & is_strap
	for idx in np.flatnonzero(st_both):
		m_i = float(df_def.loc[idx, 'mag'])
		y_d = float(df_def.loc[idx, 'slow_ppm'])
		y_s = float(df_spg.loc[idx, 'slow_ppm'])
		ax_sl.plot([m_i, m_i], [y_d, y_s], '-', color='#D55E00', lw=0.85, alpha=0.80)
	if st_both.any():
		ax_sl.plot(df_def.loc[st_both, 'mag'], df_def.loc[st_both, 'slow_ppm'],
				   's', color='k', ms=3.4, label='Strap Stars (Legacy $1/\\mathrm{QE}$)')
		ax_sl.plot(df_spg.loc[st_both, 'mag'], df_spg.loc[st_both, 'slow_ppm'],
				   's', color='#D55E00', ms=3.4, label='Strap Stars (Spline+Strap)')

	edges = np.arange(9.5, 15.51, 1.0)
	xcd, ymd, yed = median_bins(df_def['mag'], df_def['slow_ppm'], edges, min_n=3)
	xcs, yms, yes = median_bins(df_spg['mag'], df_spg['slow_ppm'], edges, min_n=3)
	ax_sl.errorbar(xcd[np.isfinite(ymd)], ymd[np.isfinite(ymd)], yerr=yed[np.isfinite(ymd)],
				   fmt='o-', color='k', ms=2.8, lw=0.95, capsize=0)
	ax_sl.errorbar(xcs[np.isfinite(yms)], yms[np.isfinite(yms)], yerr=yes[np.isfinite(yms)],
				   fmt='o--', color='royalblue', ms=2.8, lw=0.95, capsize=0)
	ax_sl.set_yscale('log')
	ax_sl.set_xlabel('TESS Magnitude')
	ax_sl.set_ylabel('12-h Slow Scatter (ppm)')
	ax_sl.set_title('TOI-519 Slow Stability (black: legacy, blue: spline)')
	if st_both.any():
		ax_sl.legend(loc='upper left', frameon=False, fontsize=7.3)

	# Bottom-left: Spline GPU vs CPU 1-h precision fractional parity
	ok_pc = np.isfinite(df_spc['precision_ppm']) & (df_spc['precision_ppm'] > 0)
	ok_pg = np.isfinite(df_spg['precision_ppm']) & (df_spg['precision_ppm'] > 0)
	ok_pb = ok_pc & ok_pg
	frac_ppt = 1e3 * (df_spg.loc[ok_pb, 'precision_ppm'].values / df_spc.loc[ok_pb, 'precision_ppm'].values - 1.0)
	ax_par.axhline(0.0, color='k', lw=0.7, ls='--')
	ax_par.plot(df_spc.loc[ok_pb, 'mag'], frac_ppt, 'o', color='royalblue', ms=2.3, mew=0, alpha=0.75)
	lim = max(1.0, float(np.nanpercentile(np.abs(frac_ppt), 98.0)) * 1.4) if len(frac_ppt) else 1.5
	ax_par.set_ylim(-lim, lim)
	ax_par.set_xlabel('TESS Magnitude')
	ax_par.set_ylabel(r'$\Delta\sigma_{1\mathrm{h}} / \sigma_{1\mathrm{h}}$ ($10^{-3}$)')
	ax_par.set_title('Spline+Strap GPU $-$ CPU Precision Parity')

	# Top-right: Q5 blind uncatalogued source recovery (Legacy GPU vs Spline CPU vs Spline GPU)
	ax_q5 = fig.add_subplot(gs[0, 1])
	q5_leg = pd.DataFrame(yzo_leg_q5['quality']['q5']['gpu']['sources'])
	q5_spc = pd.DataFrame(yzo_sp['quality']['q5_spline']['cpu']['sources'])
	q5_spg = pd.DataFrame(yzo_sp['quality']['q5_spline']['gpu']['sources'])

	cats = [
		('20', lambda d: d[(d['kind'] == 'static') & (d['peak'] == 20.0)]['recovered_median']),
		('80', lambda d: d[(d['kind'] == 'static') & (d['peak'] == 80.0)]['recovered_median']),
		('300', lambda d: d[(d['kind'] == 'static') & (d['peak'] == 300.0)]['recovered_median']),
		('1200', lambda d: d[(d['kind'] == 'static') & (d['peak'] == 1200.0)]['recovered_median']),
		('Strap\n150', lambda d: d[d['kind'] == 'static_on_strap']['recovered_median']),
		('Move\n0.05', lambda d: d[(d['kind'] == 'moving') & (np.isclose(d['rate'], 0.05))]['recovered_median']),
		('Move\n0.30', lambda d: d[(d['kind'] == 'moving') & (np.isclose(d['rate'], 0.30))]['recovered_median']),
	]
	x_idx = np.arange(len(cats))
	leg_v, spc_v, spg_v = [], [], []
	for _, fn in cats:
		vl = fn(q5_leg)
		leg_v.append(float(np.median(vl)) if len(vl) else np.nan)
		vc = fn(q5_spc)
		spc_v.append(float(np.median(vc)) if len(vc) else np.nan)
		vg = fn(q5_spg)
		spg_v.append(float(np.median(vg)) if len(vg) else np.nan)

	w = 0.25
	valid_l = np.isfinite(leg_v)
	ax_q5.bar(x_idx[valid_l] - w, np.asarray(leg_v)[valid_l], width=w, color='0.55', label='Legacy GPU')
	ax_q5.bar(x_idx, spc_v, width=w, color='k', label='Spline CPU')
	ax_q5.bar(x_idx + w, spg_v, width=w, color='royalblue', label='Spline GPU')
	ax_q5.axhline(1.0, color='0.4', lw=0.7, ls='--')
	ax_q5.set_xticks(x_idx)
	ax_q5.set_xticklabels([c[0] for c in cats], fontsize=7.8)
	ax_q5.set_ylim(0.88, 1.048)
	ax_q5.set_xlabel(r'Peak ($\mathrm{counts\,s^{-1}}$) or Rate ($\mathrm{px\,frame^{-1}}$)')
	ax_q5.set_ylabel('Recovered Flux Fraction')
	ax_q5.set_title('Blind Uncatalogued Source Recovery (SN 2020yzo)')
	ax_q5.legend(loc='upper center', ncol=3, frameon=False, fontsize=7.2, columnspacing=0.9, handletextpad=0.4)

	# Bottom-right: Q2 empty-sky fast & slow false flux across S31, TOI-519, S27 Cut 50
	ax_q2 = fig.add_subplot(gs[1, 1])
	q2_runs = [('S31', yzo_sp), ('TOI-519', toi_sp), ('S27 Cut', s27_sp)]
	xq = np.arange(len(q2_runs) * 2)
	d_q2, c_q2, g_q2, q_ticks = [], [], [], []
	for name, r in q2_runs:
		dq = r['quality']['default_gpu']['q2']
		cq = r['quality']['spline_cpu']['q2']
		gq = r['quality']['spline_gpu']['q2']
		d_q2.extend([dq['fast_counts'], dq['slow_counts']])
		c_q2.extend([cq['fast_counts'], cq['slow_counts']])
		g_q2.extend([gq['fast_counts'], gq['slow_counts']])
		q_ticks.extend([f'{name}\nFast', f'{name}\nSlow'])

	ax_q2.bar(xq - w, d_q2, width=w, color='0.55', label='Legacy GPU')
	ax_q2.bar(xq, c_q2, width=w, color='k', label='Spline CPU')
	ax_q2.bar(xq + w, g_q2, width=w, color='royalblue', label='Spline GPU')
	ax_q2.set_xticks(xq)
	ax_q2.set_xticklabels(q_ticks, fontsize=7.8)
	ax_q2.set_ylim(0.0, max(d_q2) * 1.24)
	ax_q2.set_ylabel(r'Empty Sky ($\mathrm{counts\,s^{-1}}$)')
	ax_q2.set_title('Empty-Position False Flux Across Cutout Sizes')
	ax_q2.legend(loc='upper left', ncol=3, frameon=False, fontsize=7.0, columnspacing=0.8, handletextpad=0.35)

	pdf_path = os.path.join(out_dir, 'gpu_spline_strap_quality_improvement.pdf')
	save_pdf_and_png(fig, pdf_path)
	return pdf_path


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--results-dir', default=DEFAULT_RESULTS)
	args = ap.parse_args()

	yzo_sp = load_json(args.results_dir, 'yzo_90x90_s31_spline_strap_gpu_vs_cpu.json')
	toi_sp = load_json(args.results_dir, 'toi519_90x90_s61_200s_spline_strap_gpu_vs_cpu.json')
	s27_sp = load_json(args.results_dir, 's27_cut50_266x266_tessellate_spline_strap_gpu_vs_cpu.json')

	yzo_leg = load_json(args.results_dir, 'yzo_90x90_s31_v5_gpu_vs_cpu.json')
	yzo_leg_q5 = load_json(args.results_dir, 'yzo_90x90_s31_gpu_vs_cpu.json')
	toi_leg = load_json(args.results_dir, 'toi519_90x90_s61_200s_gpu_vs_cpu.json')
	s27_leg = load_json(args.results_dir, 's27_cut50_266x266_tessellate_gpu_vs_cpu.json')

	out_dir = os.path.join(args.results_dir, 'figures')
	make_speedup_figure(yzo_sp, toi_sp, s27_sp, yzo_leg, toi_leg, s27_leg, out_dir)
	make_quality_figure(yzo_sp, toi_sp, s27_sp, yzo_leg_q5, args.results_dir, out_dir)

	digest = {}
	for key, sp_r, leg_r in [
		('yzo_90x90_s31', yzo_sp, yzo_leg),
		('toi519_90x90_s61_200s', toi_sp, toi_leg),
		('s27_cut50_266x266_tessellate', s27_sp, s27_leg),
	]:
		digest[key] = dict(
			gpu_device=sp_r['gpu_device'],
			dev_8c_cpu_s=leg_r['timing']['reduce_dev_cpu_estimated_s'],
			rtx4070_default_gpu_s=leg_r['timing']['reduce_gpu_steady_s'],
			a100_default_gpu_s=sp_r['timing']['default_gpu_s'],
			spline_4c_cpu_s=sp_r['timing']['spline_cpu_s'],
			a100_spline_gpu_s=sp_r['timing']['spline_gpu_s'],
			speedup_a100_spline_vs_dev_8c_cpu=float(leg_r['timing']['reduce_dev_cpu_estimated_s'] / sp_r['timing']['spline_gpu_s']),
			speedup_a100_spline_vs_a100_default=sp_r['timing']['speedup_spline_gpu_vs_default_gpu'],
			speedup_a100_spline_vs_spline_4c_cpu=sp_r['timing']['speedup_spline_gpu_vs_spline_cpu'],
			spline_gpu_peak_mempool_mb=sp_r['timing']['spline_gpu_peak_mempool_mb'],
			flux_mad_pixel_sigma=sp_r['parity_spline_gpu_vs_cpu']['flux_mad_in_pixel_sigma'],
			strap_eps_max_ppt=sp_r['spline_diagnostics_gpu'].get('strap_eps_max_ppt'),
			strap_eps_gpu_cpu_diff_ppt=sp_r['parity_spline_gpu_vs_cpu'].get('strap_eps_max_diff_ppt'),
			q1_default_gpu=sp_r['quality']['default_gpu']['q1'],
			q1_spline_gpu=sp_r['quality']['spline_gpu']['q1'],
			q2_default_gpu=sp_r['quality']['default_gpu']['q2'],
			q2_spline_gpu=sp_r['quality']['spline_gpu']['q2'],
			q1_spline_gpu_over_cpu_ratio=sp_r['quality']['q1_spline_gpu_over_cpu_median_ratio'],
			q2_fast_spline_gpu_over_cpu_ratio=sp_r['quality']['q2_fast_spline_gpu_over_cpu_median_ratio'],
			q2_slow_spline_gpu_over_cpu_ratio=sp_r['quality']['q2_slow_spline_gpu_over_cpu_median_ratio'],
			q5_spline=sp_r['quality']['q5_spline'],
		)

	digest_path = os.path.join(args.results_dir, 'gpu_spline_strap_summary_metrics.json')
	with open(digest_path, 'w') as f:
		json.dump(digest, f, indent=2)
	print('Saved:', digest_path)


if __name__ == '__main__':
	main()
