"""Generate GPU vs CPU runtime speedup and photometric quality parity figures
from the saved bench_gpu_vs_cpu.py JSON and per-star CSV outputs on disk.

Outputs (under /Users/rridden/Documents/work/code/tess/tessellate_test/gpu_feasibility/results/figures/):
  - gpu_benchmark_speedup_stages.pdf / .png
  - gpu_benchmark_quality_parity.pdf / .png
  - gpu_benchmark_summary_metrics.json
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
	'axes.titlesize': 9.5,
	'xtick.labelsize': 9,
	'ytick.labelsize': 9,
	'legend.fontsize': 9,
	'axes.unicode_minus': False,
	'pdf.fonttype': 42,
	'ps.fonttype': 42,
	'savefig.dpi': 300,
})

fig_width_pt = 240.0
inches_per_pt = 1.0 / 72.27
golden_mean = (np.sqrt(5.0) - 1.0) / 2.0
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
	vals = stages.get(key, [])
	return float(np.sum(vals)) if vals else 0.0


def make_speedup_figure(yzo, toi, s27, out_dir):
	fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.0 * fig_width, 1.28 * fig_width))
	plt.subplots_adjust(wspace=0.40)

	# Panel 1: End-to-end reduction runtime across the 3 fields
	labels = [
		r'SN 2020yzo' + '\n' + r'($90^2 \times 3{,}445$)',
		r'TOI-519' + '\n' + r'($90^2 \times 10{,}654$)',
		r'S27 Cut 50' + '\n' + r'($266^2 \times 3{,}435$)',
	]
	runs = [yzo, toi, s27]
	y = np.arange(len(runs))
	h = 0.25

	dev_t = np.array([r['timing']['reduce_dev_cpu_estimated_s'] for r in runs])
	vec_t = np.array([r['timing']['reduce_vectorized_cpu_s'] for r in runs])
	gpu_t = np.array([r['timing']['reduce_gpu_steady_s'] for r in runs])

	ax1.barh(y + h, dev_t, height=h, color='0.45', edgecolor='none')
	ax1.barh(y, vec_t, height=h, color='k', edgecolor='none')
	ax1.barh(y - h, gpu_t, height=h, color='royalblue', edgecolor='none')

	for i in range(len(runs)):
		sp_dev = dev_t[i] / gpu_t[i]
		ax1.text(gpu_t[i] * 1.12, y[i] - h, rf'${sp_dev:.1f}\times$',
				 va='center', ha='left', fontsize=8.5, color='royalblue')

	ax1.set_xscale('log')
	ax1.set_yticks(y)
	ax1.set_yticklabels(labels)
	ax1.invert_yaxis()
	ax1.set_xlim(4.0, max(dev_t) * 2.4)
	ax1.set_xlabel('Reduction Runtime (s)')
	ax1.set_title('End-to-End Runtime (grey: dev CPU, black: opt CPU, blue: GPU)')

	# Panel 2: Per-stage breakdown on S27 Cut 50 (266x266 TESSELLATE production cut)
	sc = s27['timing']['stages_cpu']
	sg = s27['timing']['stages_gpu']
	cb = s27['timing']['correlation_corrector_benchmark']

	stage_defs = [
		('Correlation Corr.', cb['legacy_joblib_cpu_s'], cb['vectorized_gpu_s']),
		('Anomaly Fixing', sum_stage(sc, 'anomaly fixing'), sum_stage(sg, 'anomaly fixing')),
		('PRF Source Hunt', sum_stage(sc, 'mask creation'), sum_stage(sg, 'mask creation')),
		('SEP Alignment', sum_stage(sc, 'alignment'), sum_stage(sg, 'alignment')),
		('Biharmonic Inpaint', sum_stage(sc, 'initial smooth background') + sum_stage(sc, 'residual surface rerun'),
		 sum_stage(sg, 'initial smooth background') + sum_stage(sg, 'residual surface rerun')),
		('SavGol Smoothing', sum_stage(sc, 'adaptive temporal smoothing'), sum_stage(sg, 'adaptive temporal smoothing')),
		('Diff. Image Setup', sum_stage(sc, 'difference imaging setup'), sum_stage(sg, 'difference imaging setup')),
		('Kernel Matching', sum_stage(sc, 'kernel matching'), sum_stage(sg, 'kernel matching')),
	]

	ys = np.arange(len(stage_defs))
	hs = 0.34
	cpu_s = np.array([max(v[1], 0.02) for v in stage_defs])
	gpu_s = np.array([max(v[2], 0.02) for v in stage_defs])

	ax2.barh(ys + hs / 2, cpu_s, height=hs, color='k', edgecolor='none')
	ax2.barh(ys - hs / 2, gpu_s, height=hs, color='royalblue', edgecolor='none')
	for i, (_, tc, tg) in enumerate(stage_defs):
		if tg > 0:
			ax2.text(max(tg, 0.02) * 1.15, ys[i] - hs / 2, rf'${tc / tg:.0f}\times$',
					 va='center', ha='left', fontsize=8.0, color='royalblue')

	ax2.set_xscale('log')
	ax2.set_yticks(ys)
	ax2.set_yticklabels([v[0] for v in stage_defs])
	ax2.invert_yaxis()
	ax2.set_xlim(0.03, max(cpu_s) * 2.8)
	ax2.set_xlabel('Stage Runtime on $266^2$ Survey Cut (s)')
	ax2.set_title('S27 Cut 50 Stages (black: 8-core CPU, blue: RTX 4070)')

	pdf_path = os.path.join(out_dir, 'gpu_benchmark_speedup_stages.pdf')
	save_pdf_and_png(fig, pdf_path)
	return pdf_path


def make_quality_figure(yzo_q5, toi, s27, results_dir, out_dir):
	fig = plt.figure(figsize=(3.0 * fig_width, 1.85 * fig_width))
	gs = GridSpec(2, 2, figure=fig, height_ratios=[1.8, 1.15], hspace=0.34, wspace=0.28)

	# Left column (top + bottom): TOI-519 200-s Q1 stellar precision vs Magnitude and fractional GPU/CPU delta
	ax_q1 = fig.add_subplot(gs[0, 0])
	ax_dq1 = fig.add_subplot(gs[1, 0])

	toi_label = toi['label']
	df_c = pd.read_csv(os.path.join(results_dir, f'{toi_label}_stars_cpu.csv'))
	df_g = pd.read_csv(os.path.join(results_dir, f'{toi_label}_stars_gpu.csv'))

	okc = np.isfinite(df_c['mag']) & np.isfinite(df_c['precision_ppm']) & (df_c['precision_ppm'] > 0)
	okg = np.isfinite(df_g['mag']) & np.isfinite(df_g['precision_ppm']) & (df_g['precision_ppm'] > 0)
	ax_q1.plot(df_c.loc[okc, 'mag'], df_c.loc[okc, 'precision_ppm'], 'o', color='k', ms=2.2, mew=0, alpha=0.50)
	ax_q1.plot(df_g.loc[okg, 'mag'], df_g.loc[okg, 'precision_ppm'], 'o', color='royalblue', ms=1.9, mew=0, alpha=0.60)

	edges = np.arange(9.0, 16.01, 1.0)
	xcc, ymc, yec = median_bins(df_c['mag'], df_c['precision_ppm'], edges, min_n=3)
	xcg, ymg, yeg = median_bins(df_g['mag'], df_g['precision_ppm'], edges, min_n=3)
	ax_q1.errorbar(xcc[np.isfinite(ymc)], ymc[np.isfinite(ymc)], yerr=yec[np.isfinite(ymc)],
				   fmt='o-', color='k', ms=3.2, lw=1.0, capsize=0)
	ax_q1.errorbar(xcg[np.isfinite(ymg)], ymg[np.isfinite(ymg)], yerr=yeg[np.isfinite(ymg)],
				   fmt='o--', color='royalblue', ms=2.8, lw=1.0, capsize=0)
	ax_q1.set_yscale('log')
	ax_q1.set_xlabel('Magnitude (AB)')
	ax_q1.set_ylabel('1-h Precision (ppm)')
	ax_q1.set_title(f'TOI-519 Stellar Precision ({int(okc.sum())} stars; black: CPU, blue: GPU)')

	ok_both = okc & okg
	frac_ppt = 1e3 * (df_g.loc[ok_both, 'precision_ppm'].values / df_c.loc[ok_both, 'precision_ppm'].values - 1.0)
	ax_dq1.axhline(0.0, color='k', lw=0.7, ls='--')
	ax_dq1.plot(df_c.loc[ok_both, 'mag'], frac_ppt, 'o', color='royalblue', ms=2.2, mew=0, alpha=0.65)
	ax_dq1.set_xlabel('Magnitude (AB)')
	ax_dq1.set_ylabel(r'$\Delta\sigma_{1\mathrm{h}} / \sigma_{1\mathrm{h}}$ ($10^{-3}$)')
	lim = max(1.5, float(np.nanpercentile(np.abs(frac_ppt), 98.0)) * 1.35) if len(frac_ppt) else 2.0
	ax_dq1.set_ylim(-lim, lim)
	ax_dq1.set_title('Fractional GPU $-$ CPU Precision Difference')

	# Top-right: Q5 injected transient & moving asteroid recovery (SN 2020yzo)
	ax_q5 = fig.add_subplot(gs[0, 1])
	q5_c = pd.DataFrame(yzo_q5['quality']['q5']['cpu']['sources'])
	q5_g = pd.DataFrame(yzo_q5['quality']['q5']['gpu']['sources'])

	peaks = [20.0, 80.0, 300.0, 1200.0]
	x_idx = np.arange(len(peaks) + 2)
	c_med, g_med = [], []
	for p in peaks:
		c_med.append(np.median(q5_c[(q5_c['kind'] == 'static') & (q5_c['peak'] == p)]['recovered_median']))
		g_med.append(np.median(q5_g[(q5_g['kind'] == 'static') & (q5_g['peak'] == p)]['recovered_median']))
	for r in [0.05, 0.3]:
		c_med.append(np.median(q5_c[(q5_c['kind'] == 'moving') & (np.isclose(q5_c['rate'], r))]['recovered_median']))
		g_med.append(np.median(q5_g[(q5_g['kind'] == 'moving') & (np.isclose(q5_g['rate'], r))]['recovered_median']))

	w = 0.34
	ax_q5.bar(x_idx - w / 2, c_med, width=w, color='k')
	ax_q5.bar(x_idx + w / 2, g_med, width=w, color='royalblue')
	ax_q5.axhline(1.0, color='0.5', lw=0.7, ls='--')
	ax_q5.set_xticks(x_idx)
	ax_q5.set_xticklabels(['20', '80', '300', '1200', 'Move\n0.05', 'Move\n0.30'])
	ax_q5.set_ylim(0.85, 1.03)
	ax_q5.set_xlabel(r'Injected Peak Flux ($\mathrm{counts\,s^{-1}}$) or Motion ($\mathrm{px\,frame^{-1}}$)')
	ax_q5.set_ylabel('Recovered Flux Fraction')
	ax_q5.set_title('Uncatalogued Source Recovery (black: CPU, blue: GPU)')

	# Bottom-right: Q2 empty-sky fast & slow false flux across all 3 fields
	ax_q2 = fig.add_subplot(gs[1, 1])
	q2_runs = [('yzo', yzo_q5), ('TOI-519', toi), ('S27 Cut 50', s27)]
	xq = np.arange(len(q2_runs) * 2)
	c_q2, g_q2, q_ticks = [], [], []
	for name, r in q2_runs:
		c_q2.extend([r['quality']['q2_cpu']['fast_counts'], r['quality']['q2_cpu']['slow_counts']])
		g_q2.extend([r['quality']['q2_gpu']['fast_counts'], r['quality']['q2_gpu']['slow_counts']])
		q_ticks.extend([f'{name}\nFast', f'{name}\nSlow'])

	ax_q2.bar(xq - w / 2, c_q2, width=w, color='k')
	ax_q2.bar(xq + w / 2, g_q2, width=w, color='royalblue')
	ax_q2.set_xticks(xq)
	ax_q2.set_xticklabels(q_ticks, fontsize=7.8)
	ax_q2.set_ylabel(r'Empty Sky ($\mathrm{counts\,s^{-1}}$)')
	ax_q2.set_title('Empty-Position False Flux (black: CPU, blue: GPU)')

	pdf_path = os.path.join(out_dir, 'gpu_benchmark_quality_parity.pdf')
	save_pdf_and_png(fig, pdf_path)
	return pdf_path


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--results-dir', default=DEFAULT_RESULTS)
	ap.add_argument('--yzo-timing', default='yzo_90x90_s31_v5_gpu_vs_cpu.json')
	ap.add_argument('--yzo-q5', default='yzo_90x90_s31_gpu_vs_cpu.json')
	ap.add_argument('--toi', default='toi519_90x90_s61_200s_gpu_vs_cpu.json')
	ap.add_argument('--s27', default='s27_cut50_266x266_tessellate_gpu_vs_cpu.json')
	args = ap.parse_args()

	yzo_t = load_json(args.results_dir, args.yzo_timing)
	yzo_q5 = load_json(args.results_dir, args.yzo_q5)
	toi = load_json(args.results_dir, args.toi)
	s27 = load_json(args.results_dir, args.s27)

	out_dir = os.path.join(args.results_dir, 'figures')
	make_speedup_figure(yzo_t, toi, s27, out_dir)
	make_quality_figure(yzo_q5, toi, s27, args.results_dir, out_dir)

	digest = {
		'yzo_90x90_s31': {
			'dev_cpu_s': yzo_t['timing']['reduce_dev_cpu_estimated_s'],
			'opt_cpu_s': yzo_t['timing']['reduce_vectorized_cpu_s'],
			'gpu_s': yzo_t['timing']['reduce_gpu_steady_s'],
			'speedup_vs_dev_cpu': yzo_t['timing']['speedup_gpu_vs_dev_cpu'],
			'flux_mad_pixel_sigma': yzo_t['parity']['flux_mad_in_pixel_sigma'],
			'q1_ratio': yzo_t['quality']['q1_gpu_over_cpu_median_ratio'],
			'q2_fast_ratio': yzo_t['quality']['q2_fast_gpu_over_cpu_median_ratio'],
			'q2_slow_ratio': yzo_t['quality']['q2_slow_gpu_over_cpu_median_ratio'],
			'q5_static_rec_cpu': yzo_q5['quality']['q5']['cpu']['static_recovered_median'],
			'q5_static_rec_gpu': yzo_q5['quality']['q5']['gpu']['static_recovered_median'],
			'q5_moving_rec_cpu': yzo_q5['quality']['q5']['cpu']['moving_recovered_median'],
			'q5_moving_rec_gpu': yzo_q5['quality']['q5']['gpu']['moving_recovered_median'],
		},
		'toi519_90x90_s61_200s': {
			'dev_cpu_s': toi['timing']['reduce_dev_cpu_estimated_s'],
			'opt_cpu_s': toi['timing']['reduce_vectorized_cpu_s'],
			'gpu_s': toi['timing']['reduce_gpu_steady_s'],
			'speedup_vs_dev_cpu': toi['timing']['speedup_gpu_vs_dev_cpu'],
			'flux_mad_pixel_sigma': toi['parity']['flux_mad_in_pixel_sigma'],
			'q1_ratio': toi['quality']['q1_gpu_over_cpu_median_ratio'],
			'q1_spoc_cpu': toi['quality']['q1_cpu']['ratio_spoc'],
			'q1_spoc_gpu': toi['quality']['q1_gpu']['ratio_spoc'],
			'q1_qlp_cpu': toi['quality']['q1_cpu']['ratio_qlp'],
			'q1_qlp_gpu': toi['quality']['q1_gpu']['ratio_qlp'],
			'q2_fast_ratio': toi['quality']['q2_fast_gpu_over_cpu_median_ratio'],
			'q2_slow_ratio': toi['quality']['q2_slow_gpu_over_cpu_median_ratio'],
		},
		's27_cut50_266x266_tessellate': {
			'dev_cpu_s': s27['timing']['reduce_dev_cpu_estimated_s'],
			'opt_cpu_s': s27['timing']['reduce_vectorized_cpu_s'],
			'gpu_s': s27['timing']['reduce_gpu_steady_s'],
			'speedup_vs_dev_cpu': s27['timing']['speedup_gpu_vs_dev_cpu'],
			'speedup_vs_opt_cpu': s27['timing']['speedup_gpu_vs_vectorized_cpu'],
			'gpu_peak_mempool_mb': s27['timing']['gpu_peak_mempool_mb'],
			'flux_mad_pixel_sigma': s27['parity']['flux_mad_in_pixel_sigma'],
			'q1_ratio': s27['quality']['q1_gpu_over_cpu_median_ratio'],
			'q2_fast_ratio': s27['quality']['q2_fast_gpu_over_cpu_median_ratio'],
			'q2_slow_ratio': s27['quality']['q2_slow_gpu_over_cpu_median_ratio'],
		},
	}
	digest_path = os.path.join(args.results_dir, 'gpu_benchmark_summary_metrics.json')
	with open(digest_path, 'w') as f:
		json.dump(digest, f, indent=2)
	print('Saved:', digest_path)


if __name__ == '__main__':
	main()
