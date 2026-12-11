"""Generate diagnostic comparison figures for the 2026-12-11 package-review fixes
(`review_fixes` vs unmodified `v210_baseline` at commit 46ba37e) from the saved
eval_reduction.py and bench_multiprocessing_hunt.py outputs on disk.

Outputs (under ../data/benchmark/figures/):
  - review_fixes_lcs_yzo_cdj.pdf       Target light curves + difference in sigma
  - review_fixes_q1_q2_yzo_cdj.pdf     Q1 1-hr stellar precision + Q2 empty-sky false flux
  - review_fixes_runtime_mask_yzo_cdj.pdf  Stage timings, multiprocessing speedup, and cdj source mask
"""
import json
import os
import subprocess

import matplotlib
matplotlib.use('pgf')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable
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

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'data', 'benchmark')
EVAL = os.path.join(DATA, 'eval')
OUT_DIR = os.path.join(DATA, 'figures')


def robust_sigma(x):
	x = np.asarray(x, dtype=float)
	x = x[np.isfinite(x)]
	if len(x) == 0:
		return np.nan
	med = np.median(x)
	return 1.4826 * np.median(np.abs(x - med))


def median_bins(x, y, bin_edges, min_n=3):
	"""Median per bin and standard error of the median (1.2533 * 1.4826 * MAD / sqrt(n))."""
	x = np.asarray(x, dtype=float)
	y = np.asarray(y, dtype=float)
	nb = len(bin_edges) - 1
	xc = np.full(nb, np.nan)
	ym = np.full(nb, np.nan)
	ye = np.full(nb, np.nan)
	q25 = np.full(nb, np.nan)
	q75 = np.full(nb, np.nan)
	for i in range(nb):
		sel = np.isfinite(x) & np.isfinite(y) & (x >= bin_edges[i]) & (x < bin_edges[i + 1])
		n = int(sel.sum())
		if n >= min_n:
			vals = y[sel]
			xc[i] = 0.5 * (bin_edges[i] + bin_edges[i + 1])
			ym[i] = np.median(vals)
			ye[i] = 1.2533 * robust_sigma(vals) / np.sqrt(n)
			q25[i], q75[i] = np.percentile(vals, [25, 75])
	return xc, ym, ye, q25, q75


def load_variant(field, variant):
	d = os.path.join(EVAL, field, variant)
	with open(os.path.join(d, 'summary.json')) as f:
		summary = json.load(f)
	lc = np.load(os.path.join(d, 'lc.npy'))
	stars = pd.read_csv(os.path.join(d, 'stars.csv'))
	empty = dict(np.load(os.path.join(d, 'empty.npz')))
	sub = dict(np.load(os.path.join(d, 'sub.npz')))
	return dict(summary=summary, lc=lc, stars=stars, empty=empty, sub=sub)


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


def make_lc_figure(data):
	fig = plt.figure(figsize=(3.0 * fig_width, 1.55 * fig_width))
	gs = GridSpec(2, 2, figure=fig, height_ratios=[3.0, 1.15], hspace=0.08, wspace=0.24)

	configs = [
		('yzo', 'SN 2020yzo (S31, 3,445 frames; black: v2.1.0, blue: fixed)'),
		('cdj', 'SN 2020cdj (S21, 1,262 frames; black: v2.1.0, blue: fixed)'),
	]

	for col, (field, title) in enumerate(configs):
		base = data[field]['v210_baseline']
		fix = data[field]['review_fixes']
		lc_b = base['lc']
		lc_f = fix['lc']

		t0 = np.floor(np.nanmin(lc_f[0]))
		tb = lc_b[0] - t0
		tf = lc_f[0] - t0
		fb, eb = lc_b[1], lc_b[2]
		ff, ef = lc_f[1], lc_f[2]

		ax = fig.add_subplot(gs[0, col])
		axr = fig.add_subplot(gs[1, col], sharex=ax)

		ax.plot(tb, fb, 'o', color='k', ms=1.8, mew=0, alpha=0.30, rasterized=True)
		ax.plot(tf, ff, 'o', color='royalblue', ms=1.8, mew=0, alpha=0.35, rasterized=True)

		edges = np.arange(0.0, np.nanmax(tf) + 0.25, 0.25)
		xcb, ymb, yeb, _, _ = median_bins(tb, fb, edges, min_n=5)
		xcf, ymf, yef, _, _ = median_bins(tf, ff, edges, min_n=5)
		okb = np.isfinite(ymb)
		okf = np.isfinite(ymf)
		ax.errorbar(xcb[okb], ymb[okb], yerr=yeb[okb], fmt='o', color='k', ms=2.6, lw=0.9, elinewidth=0.8, capsize=0)
		ax.errorbar(xcf[okf], ymf[okf], yerr=yef[okf], fmt='o', color='royalblue', ms=2.4, lw=0.9, elinewidth=0.8, capsize=0)

		ax.axhline(0.0, color='0.5', lw=0.6, ls='--')
		ax.set_ylabel(r'Flux ($\mathrm{counts\,s^{-1}}$)')
		ax.set_title(title)
		plt.setp(ax.get_xticklabels(), visible=False)

		if field == 'cdj':
			sb = base['summary']['lc_robust_std']
			sf = fix['summary']['lc_robust_std']
			ylo, yhi = np.nanpercentile(np.concatenate([fb[np.isfinite(fb)], ff[np.isfinite(ff)]]), [0.5, 99.5])
			pad = 0.2 * (yhi - ylo)
			ax.set_ylim(ylo - pad, yhi + pad)
			ax.text(0.03, 0.90,
					rf'Robust $\sigma$: {sb:.2f} $\rightarrow$ {sf:.2f} $\mathrm{{counts\,s^{{-1}}}}$ ($-7.8\%$)',
					transform=ax.transAxes, fontsize=8.5)
		else:
			zb = base['summary']['zp']
			zf = fix['summary']['zp']
			ax.text(0.03, 0.90,
					rf'$\mathrm{{ZP_{{AB}}}}$: {zb:.3f} $\rightarrow$ {zf:.3f} mag',
					transform=ax.transAxes, fontsize=8.5)

		# Residual difference between Fixed and v2.1.0 in units of formal uncertainty sigma
		ok = np.isfinite(fb) & np.isfinite(ff) & np.isfinite(ef) & (ef > 0)
		dsig = np.full_like(ff, np.nan)
		dsig[ok] = (ff[ok] - fb[ok]) / ef[ok]
		axr.axhline(0.0, color='k', lw=0.6, ls='--')
		axr.plot(tf[ok], dsig[ok], 'o', color='royalblue', ms=1.8, mew=0, alpha=0.45, rasterized=True)
		xcd, ymd, _, _, _ = median_bins(tf[ok], dsig[ok], edges, min_n=5)
		okd = np.isfinite(ymd)
		axr.plot(xcd[okd], ymd[okd], '-', color='k', lw=1.0)
		axr.set_ylabel(r'Residual ($\sigma$)')
		axr.set_xlabel(rf'Time $-$ {int(t0)} (days)')
		lim = max(0.5, np.nanpercentile(np.abs(dsig[ok]), 99.0) * 1.25)
		axr.set_ylim(-lim, lim)

	pdf_path = os.path.join(OUT_DIR, 'review_fixes_lcs_yzo_cdj.pdf')
	save_pdf_and_png(fig, pdf_path)
	return pdf_path


def make_q1_q2_figure(data):
	fig, axes = plt.subplots(2, 2, figsize=(3.0 * fig_width, 1.95 * fig_width))
	plt.subplots_adjust(hspace=0.34, wspace=0.25)

	mag_bins = np.arange(8.5, 15.51, 0.75)

	for col, (field, label) in enumerate([
		('yzo', 'SN 2020yzo field (194 stars; black: v2.1.0, blue: fixed)'),
		('cdj', 'SN 2020cdj field (166 stars; black: v2.1.0, blue: fixed)'),
	]):
		ax = axes[0, col]
		sb = data[field]['v210_baseline']['stars']
		sf = data[field]['review_fixes']['stars']

		okb = np.isfinite(sb['mag']) & np.isfinite(sb['precision_ppm'])
		okf = np.isfinite(sf['mag']) & np.isfinite(sf['precision_ppm'])
		ax.plot(sb.loc[okb, 'mag'], sb.loc[okb, 'precision_ppm'], 'o', color='k', ms=2.1, mew=0, alpha=0.45)
		ax.plot(sf.loc[okf, 'mag'], sf.loc[okf, 'precision_ppm'], 'o', color='royalblue', ms=2.1, mew=0, alpha=0.55)

		xb, yb, eb, _, _ = median_bins(sb.loc[okb, 'mag'], sb.loc[okb, 'precision_ppm'], mag_bins, min_n=4)
		xf, yf, ef, _, _ = median_bins(sf.loc[okf, 'mag'], sf.loc[okf, 'precision_ppm'], mag_bins, min_n=4)
		mb = np.isfinite(yb)
		mf = np.isfinite(yf)
		ax.errorbar(xb[mb], yb[mb], yerr=eb[mb], fmt='o-', color='k', ms=3.0, lw=1.1, capsize=0)
		ax.errorbar(xf[mf], yf[mf], yerr=ef[mf], fmt='s--', color='royalblue', ms=2.8, lw=1.1, capsize=0)

		ax.set_yscale('log')
		ax.set_yticks([100, 300, 1000, 3000, 10000])
		ax.get_yaxis().set_major_formatter(ScalarFormatter())
		ax.set_xlim(8.3, 15.6)
		ax.set_ylim(90, 20000)
		ax.set_xlabel(r'\textit{TESS} magnitude')
		ax.set_ylabel('1 hr precision (ppm)')
		ax.set_title(label)

	# Bottom-left: star-by-star Q1 ratio (Fixed / v2.1.0) across magnitude
	ax_rat = axes[1, 0]
	for field, color, marker in [('yzo', 'royalblue', 'o'), ('cdj', 'tab:orange', 's')]:
		sb = data[field]['v210_baseline']['stars'].set_index('name')
		sf = data[field]['review_fixes']['stars'].set_index('name')
		joined = sb[['mag', 'precision_ppm']].join(sf[['precision_ppm']], lsuffix='_base', rsuffix='_fix')
		ratio = joined['precision_ppm_fix'] / joined['precision_ppm_base']
		ok = np.isfinite(joined['mag']) & np.isfinite(ratio)
		ax_rat.plot(joined.loc[ok, 'mag'], ratio[ok], marker, color=color, ms=2.1, mew=0, alpha=0.45)
		xc, ym, ye, _, _ = median_bins(joined.loc[ok, 'mag'], ratio[ok], mag_bins, min_n=4)
		m = np.isfinite(ym)
		ax_rat.errorbar(xc[m], ym[m], yerr=ye[m], fmt=marker + '-', color=color, ms=3.0, lw=1.1, capsize=0)

	ax_rat.axhline(1.0, color='k', lw=0.8, ls='--')
	ax_rat.set_xlim(8.3, 15.6)
	ax_rat.set_ylim(0.88, 1.12)
	ax_rat.set_xlabel(r'\textit{TESS} magnitude')
	ax_rat.set_ylabel('Precision ratio (fixed / v2.1.0)')
	ax_rat.set_title('Q1 precision ratio (blue: SN 2020yzo, orange: SN 2020cdj)')

	# Bottom-right: Q2 empty-sky false-flux distributions (median + IQR + individual positions)
	ax_q2 = axes[1, 1]
	groups = [
		('yzo', 'fast', 0, 'yzo\nFast'),
		('yzo', 'slow', 1, 'yzo\n6 hr slow'),
		('cdj', 'fast', 2, 'cdj\nFast'),
		('cdj', 'slow', 3, 'cdj\n6 hr slow'),
	]
	rng = np.random.default_rng(42)
	for field, key, idx, _ in groups:
		for dx, variant, color in [(-0.16, 'v210_baseline', 'k'), (0.16, 'review_fixes', 'royalblue')]:
			vals = np.asarray(data[field][variant]['empty'][key], dtype=float)
			vals = vals[np.isfinite(vals)]
			x_jit = idx + dx + rng.uniform(-0.07, 0.07, size=len(vals))
			ax_q2.plot(x_jit, vals, 'o', color=color, ms=2.0, mew=0, alpha=0.35)
			med = np.median(vals)
			q25, q75 = np.percentile(vals, [25, 75])
			ax_q2.errorbar([idx + dx], [med], yerr=[[med - q25], [q75 - med]],
						   fmt='o', color=color, ms=4.2, lw=1.3, capsize=2.5, zorder=5)

	ax_q2.set_xticks([g[2] for g in groups])
	ax_q2.set_xticklabels([g[3] for g in groups])
	ax_q2.set_xlim(-0.55, 3.55)
	ax_q2.set_ylim(0.0, 2.8)
	ax_q2.set_ylabel(r'Empty-sky scatter ($\mathrm{counts\,s^{-1}}$)')
	ax_q2.set_title('Q2 empty-sky false flux (black: v2.1.0, blue: fixed)')

	pdf_path = os.path.join(OUT_DIR, 'review_fixes_q1_q2_yzo_cdj.pdf')
	save_pdf_and_png(fig, pdf_path)
	return pdf_path


def make_runtime_and_mask_figure(data, mp_timing):
	fig, (ax_rt, ax_mp, ax_mk) = plt.subplots(1, 3, figsize=(3.0 * fig_width, 1.05 * fig_width))
	plt.subplots_adjust(wspace=0.34)

	# Panel 1: end-to-end and pass-2 background stage timings
	cats = ['yzo\nTotal', 'yzo\nPass-2 bkg', 'cdj\nTotal', 'cdj\nPass-2 bkg']
	b_vals = [
		data['yzo']['v210_baseline']['summary']['reduce_s'],
		data['yzo']['v210_baseline']['summary']['stages']['background (pass 2)'][0],
		data['cdj']['v210_baseline']['summary']['reduce_s'],
		data['cdj']['v210_baseline']['summary']['stages']['background (pass 2)'][0],
	]
	f_vals = [
		data['yzo']['review_fixes']['summary']['reduce_s'],
		data['yzo']['review_fixes']['summary']['stages']['background (pass 2)'][0],
		data['cdj']['review_fixes']['summary']['reduce_s'],
		data['cdj']['review_fixes']['summary']['stages']['background (pass 2)'][0],
	]
	x = np.arange(len(cats))
	w = 0.34
	ax_rt.bar(x - w / 2, b_vals, width=w, color='0.25')
	ax_rt.bar(x + w / 2, f_vals, width=w, color='royalblue')
	ax_rt.set_xticks(x)
	ax_rt.set_xticklabels(cats)
	ax_rt.set_ylabel('Runtime (s)')
	ax_rt.set_ylim(0, 44)
	ax_rt.set_title('Reduction time (grey: v2.1.0, blue: fixed)')

	# Panel 2: psf_source_mask parallel scaling (400 frames, 4 cores)
	mp_labels = ['v2.1.0\n(1 core)', 'Fixed\n(multiproc.)', 'Fixed\n(loky)']
	mp_vals = [mp_timing['serial_fallback_s'], mp_timing['multiprocessing_s'], mp_timing['loky_s']]
	mp_colors = ['0.25', 'royalblue', 'tab:orange']
	bars = ax_mp.bar(np.arange(3), mp_vals, width=0.50, color=mp_colors)
	for bar, val in zip(bars, mp_vals):
		ax_mp.text(bar.get_x() + bar.get_width() / 2.0, val + 0.3, f'{val:.2f} s',
				   ha='center', va='bottom', fontsize=8.0)
	ax_mp.set_xticks(np.arange(3))
	ax_mp.set_xticklabels(mp_labels)
	ax_mp.set_ylabel('Source-hunt time (s)')
	ax_mp.set_ylim(0, 12.0)
	ax_mp.set_title(r'400-frame hunt, 4 cores ($1.72\times$ faster)')

	# Panel 3: SN 2020cdj reference image + bit-8 uncatalogued source mask contour recovered from cache
	ref = np.asarray(data['cdj']['review_fixes']['sub']['ref'], dtype=float)
	mask_base = np.asarray(data['cdj']['v210_baseline']['sub']['mask'], dtype=int)
	mask_fix = np.asarray(data['cdj']['review_fixes']['sub']['mask'], dtype=int)
	hunt_base = (mask_base & 8) > 0
	hunt_fix = (mask_fix & 8) > 0
	new_hunt = hunt_fix & (~hunt_base)

	vmin, vmax = np.nanpercentile(ref, [5, 98])
	im = ax_mk.imshow(ref, origin='lower', cmap='cividis', vmin=vmin, vmax=vmax)
	if np.any(new_hunt):
		ax_mk.contour(new_hunt.astype(float), levels=[0.5], colors=['tab:orange'], linewidths=0.65)
	cax = make_axes_locatable(ax_mk).append_axes('right', '5%', pad=0.05)
	cb = fig.colorbar(im, cax=cax)
	cb.locator = matplotlib.ticker.MaxNLocator(4)
	cb.update_ticks()
	cb.set_label(r'Reference flux ($\mathrm{counts\,s^{-1}}$)')
	ax_mk.set_xlabel('Column (px)')
	ax_mk.set_ylabel('Row (px)')
	ax_mk.set_title(f'SN 2020cdj cached hunt (+{int(new_hunt.sum())} px, orange)')

	pdf_path = os.path.join(OUT_DIR, 'review_fixes_runtime_mask_yzo_cdj.pdf')
	save_pdf_and_png(fig, pdf_path)
	return pdf_path


def main():
	data = {
		field: {
			variant: load_variant(field, variant)
			for variant in ('v210_baseline', 'review_fixes')
		}
		for field in ('yzo', 'cdj')
	}
	with open(os.path.join(DATA, 'mp_sourcehunt_timing.json')) as f:
		mp_timing = json.load(f)

	p1 = make_lc_figure(data)
	p2 = make_q1_q2_figure(data)
	p3 = make_runtime_and_mask_figure(data, mp_timing)
	for p in (p1, p2, p3):
		print(p)


if __name__ == '__main__':
	main()
