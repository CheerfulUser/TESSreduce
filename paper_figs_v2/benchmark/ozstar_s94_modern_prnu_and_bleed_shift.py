"""Fast ozstar check for two concrete S94 findings:
  1. Modern 200-s Cam3/Ccd2 PRNU donors from /fred/oz335/TESSdata/Sector109-111
     (read-only, exact pixel origin via 1024 - CRPIX1/2 on Cut*of64):
       - S94 331 (col=[276, 365], row=[875, 964]) vs Cut26of64
       - S94 326 (col=[496, 585], row=[902, 991]) vs Cut27of64
     Answers whether 200-s sectors match S94's 0.057% PRNU (gain ~ 1.0) or S045/S051's 0.16%.
  2. Order=5 shift Gibbs ringing fix for dynamic full-well saturation bleed:
     Temporarily zero/fill `dyn_bleed_3d` pixels ONLY during the order=5 `nd_shift`
     prefilter, then restore those exact pixels via order=1 shift (zero valid-pixel loss).
     Checks unmasked full-sky m_d / z5d / PSD on S94 331, S94 326, S67 South, S20 C12, YZO
     and saves a 300-dpi before/after zoom + full-frame PNG on S94 331 t=185.

Env vars: BENCH_IN, BENCH_OUT, TESSDATA, N_JOBS.
"""
import glob
import json
import os
import shutil
import sys
import time
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
from astropy.io import fits
from scipy.ndimage import shift as nd_shift

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

from ozstar_s94_motion_poly2_prnu import (
	_eval_state,
	_hp_2d,
	_load_npz_field,
	_metrics,
	_robust_gain,
	_run_spline,
)
from tessreduce.spline_background import _shift_one, _tukey_weights, grow_dynamic_bleed_mask


def _extract_tessdata_crpix(tessdata, sector, col0, row0, ny=90, nx=90, n_top=60):
	"""Extract (ny, nx) sky-weighted Tukey-IRLS HP PRNU flat from Sector<N>/Cam3/Ccd2/Cut*of64
	using `col0_cut = round(1024 - CRPIX1)`, `row0_cut = round(1024 - CRPIX2)`."""
	base = os.path.join(tessdata, f'Sector{int(sector)}', 'Cam3', 'Ccd2')
	if not os.path.isdir(base):
		return None, dict(sector=sector, status='missing_dir')
	c_hi, r_hi = col0 + nx, row0 + ny
	best_ov = (0, None)
	for fp in sorted(glob.glob(os.path.join(base, 'Cut*of64', f'sector{int(sector)}_cam3_ccd2_cut*_of64.fits'))):
		try:
			h2 = fits.getheader(fp, 2)
			c1 = int(round(1024.0 - float(h2['CRPIX1'])))
			r1 = int(round(1024.0 - float(h2['CRPIX2'])))
			bnx, bny = int(h2['NAXIS1']), int(h2['NAXIS2'])
		except Exception:
			continue
		oc0, oc1 = max(col0, c1), min(c_hi, c1 + bnx)
		or0, or1 = max(row0, r1), min(r_hi, r1 + bny)
		if oc1 > oc0 and or1 > or0:
			area = (oc1 - oc0) * (or1 - or0)
			if area > best_ov[0]:
				best_ov = (area, (fp, c1, r1, oc0, oc1, or0, or1))
	if best_ov[1] is None or best_ov[0] < 900:
		return None, dict(sector=sector, status='not_covered', best_area=best_ov[0])
	fp, c1, r1, oc0, oc1, or0, or1 = best_ov[1]
	cdir = os.path.dirname(fp)
	stem = os.path.basename(fp)[:-5]
	rf_p = os.path.join(cdir, f'{stem}_ReducedFlux.npy')
	bg_p = os.path.join(cdir, f'{stem}_Background.npy')
	if not (os.path.isfile(rf_p) and os.path.isfile(bg_p)):
		return None, dict(sector=sector, cut=os.path.basename(cdir), status='missing_npy')
	sx0, sx1 = oc0 - c1, oc1 - c1
	sy0, sy1 = or0 - r1, or1 - r1
	tx0, tx1 = oc0 - col0, oc1 - col0
	ty0, ty1 = or0 - row0, or1 - row0
	rf_mm = np.load(rf_p, mmap_mode='r')
	bg_mm = np.load(bg_p, mmap_mode='r')
	bg_sub = np.asarray(bg_mm[:, sy0:sy1, sx0:sx1], dtype=np.float64)
	sky_1d = np.nanmedian(bg_sub[:, ::4, ::4], axis=(1, 2))
	ok_t = np.isfinite(sky_1d) & (sky_1d > 100.0)
	if int(np.sum(ok_t)) < 15:
		return None, dict(sector=sector, cut=os.path.basename(cdir), status='too_few_bright_frames', n_ok=int(np.sum(ok_t)))
	idx_all = np.flatnonzero(ok_t)
	order = idx_all[np.argsort(sky_1d[idx_all])[::-1][:min(n_top, len(idx_all))]]
	rf_top = np.asarray(rf_mm[order, sy0:sy1, sx0:sx1], dtype=np.float64)
	bg_top = bg_sub[order]
	valid = np.isfinite(rf_top) & np.isfinite(bg_top) & (bg_top > 100.0)
	frac = np.where(valid, rf_top / np.maximum(bg_top, 100.0), np.nan)
	hp_frames = np.full_like(rf_top, np.nan)
	for k in range(len(order)):
		mk = valid[k] & (np.abs(frac[k]) < 0.02)
		if int(np.sum(mk)) < 400:
			continue
		hp_frames[k] = _hp_2d(rf_top[k], mk, sigma=2.5)
	m_r = valid & np.isfinite(hp_frames)
	hp_z = np.where(m_r, hp_frames, 0.0)
	bg_z = np.where(m_r, bg_top, 0.0)
	den = np.sum(bg_z * bg_z, axis=0)
	e_sub = np.where(den > 0.0, np.sum(bg_z * hp_z, axis=0) / np.maximum(den, 1e-12), np.nan)
	for _ in range(3):
		res = hp_z - e_sub[None, :, :] * bg_z
		mad = max(1.4826 * float(np.nanmedian(np.abs(res[m_r]))), 0.5) if np.any(m_r) else 1.0
		tw = _tukey_weights(res / mad, c=4.685)
		w_i = np.where(m_r, tw * bg_z * bg_z, 0.0)
		den = np.sum(w_i, axis=0)
		e_sub = np.where(den > 0.0, np.sum(np.where(m_r, tw * bg_z * hp_z, 0.0), axis=0) / np.maximum(den, 1e-12), np.nan)
	e_map = np.full((ny, nx), np.nan, dtype=np.float64)
	e_map[ty0:ty1, tx0:tx1] = e_sub
	e_ok = e_sub[np.isfinite(e_sub) & (np.abs(e_sub) < 0.005)]
	hp_mad_pct = float(1.4826 * np.median(np.abs(e_ok - np.median(e_ok))) * 100.0) if len(e_ok) > 100 else float('nan')
	meta = dict(
		sector=int(sector), cut=os.path.basename(cdir), status='ok',
		c1=c1, r1=r1, ov_shape=[int(ty1 - ty0), int(tx1 - tx0)],
		n_frames_total=int(len(sky_1d)), n_top=int(len(order)),
		sky_top_med=round(float(np.nanmedian(sky_1d[order])), 1),
		sky_max=round(float(np.nanmax(sky_1d[order])), 1),
		hp_mad_pct=round(hp_mad_pct, 4), n_valid_px=int(len(e_ok)),
	)
	return e_map, meta


def _shift_bleed_isolated(raw_cube, bkg_cube, shift_arr, ref_clean, bleed_3d, sat_3d):
	"""Shift (raw - bkg) with order=5 while excluding `sat_3d | bleed_3d` spikes from
	the order=5 prefilter, then restore those exact pixels via order=1 shift (no valid loss)."""
	T, ny, nx = raw_cube.shape
	out = np.empty((T, ny, nx), dtype=np.float64)
	mask3 = sat_3d | bleed_3d
	for i in range(T):
		raw_i = np.asarray(raw_cube[i], dtype=np.float64)
		bkg_i = np.asarray(bkg_cube[i], dtype=np.float64)
		nan_i = ~np.isfinite(raw_i)
		star_i = np.where(nan_i, 0.0, raw_i - bkg_i)
		sh = shift_arr[i]
		mi = mask3[i] & (~nan_i)
		if np.any(mi):
			clean_i = np.where(mi, 0.0, star_i)
			out_i = _shift_one(clean_i, sh)
			# Restore bleed/saturated pixels locally with order=1 shift (zero Gibbs ringing)
			raw_o1 = nd_shift(star_i, [float(sh[0]), float(sh[1])], mode='nearest', order=1)
			m_s = nd_shift(mi.astype(np.float64), [float(sh[0]), float(sh[1])], mode='nearest', order=1) > 0.25
			out_i[m_s] = raw_o1[m_s]
		else:
			out_i = _shift_one(star_i, sh)
		if np.any(nan_i):
			bad_s = nd_shift(nan_i.astype(np.float64), [float(sh[0]), float(sh[1])], mode='nearest', order=1) > 0.2
			out_i[bad_s] = np.nan
		out[i] = out_i - ref_clean
	return out


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_s94_diag2'))
	tessdata = os.environ.get('TESSDATA', '/fred/oz335/TESSdata')
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	out = dict(modern_200s_prnu={}, bleed_isolated_shift={})

	# --- 1. Modern 200-s PRNU check (S109, S110, S111) ---
	print('=== 1. Modern 200-s Cam3/Ccd2 PRNU donor check (CRPIX-aligned) ===', flush=True)
	z_old_p = os.path.join(bench_in, 's94_331_s045_s051_skyw_hp.npz')
	e45 = e51 = None
	if os.path.isfile(z_old_p):
		with np.load(z_old_p) as zo:
			e45 = np.array(zo['e45'], dtype=np.float64)
			e51 = np.array(zo['e51'], dtype=np.float64)

	for lbl, col0, row0 in [('s94_331', 276, 875), ('s94_326', 496, 902)]:
		fd = _load_npz_field(cache_dir, lbl)
		R_sp, rc_sp, B_sp, d_sp = _run_spline(fd, n_jobs=n_jobs)
		st = _eval_state(fd, R_sp, B_sp, rc_sp, diag=d_sp)
		mb = _metrics(R_sp, st, st['sky_al'])
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			t_sl = np.nanmedian(R_sp[st['top']] / np.maximum(st['B_al'][st['top']], 50.0), axis=0)
		t_hp = _hp_2d(t_sl, st['sky_al'], sigma=2.5)
		print(f"\n[{lbl}] base={mb}", flush=True)
		frec = dict(base=mb, donors={})
		best = None
		for sec in (109, 110, 111):
			e_sec, meta = _extract_tessdata_crpix(tessdata, sec, col0=col0, row0=row0, ny=90, nx=90, n_top=60)
			if e_sec is None:
				print(f"  S{sec}: {meta}", flush=True)
				frec['donors'][f'S{sec}'] = meta
				continue
			g, r, n = _robust_gain(e_sec, t_hp, clip_v=0.005)
			meta.update(r_vs_target=round(r, 4), gain_vs_target=round(g, 4), n_overlap=n)
			if lbl == 's94_331' and e45 is not None:
				g45, r45, _ = _robust_gain(e45, e_sec, clip_v=0.005)
				g51, r51, _ = _robust_gain(e51, e_sec, clip_v=0.005)
				meta.update(r_vs_s045=round(r45, 4), slope_over_s045=round(g45, 4), r_vs_s051=round(r51, 4), slope_over_s051=round(g51, 4))
			print(f"  S{sec}: hp_mad={meta['hp_mad_pct']}% sky_top={meta['sky_top_med']} cut={meta['cut']} ov={meta['ov_shape']} | r={r:.4f} g={g:.4f} | vs S045 r={meta.get('r_vs_s045')} sl={meta.get('slope_over_s045')} | vs S051 r={meta.get('r_vs_s051')} sl={meta.get('slope_over_s051')}", flush=True)
			frec['donors'][f'S{sec}'] = meta
			np.savez_compressed(os.path.join(bench_out, f'{lbl}_s{sec}_skyw_hp.npz'), e=e_sec, meta=json.dumps(meta))
			if best is None or r > best[0]:
				best = (r, g, sec, e_sec, meta)
		if best is not None and best[0] > 0.15:
			rb, gb, sb, eb, mb_d = best
			pf_g = np.where(np.isfinite(eb) & (np.abs(eb) < 0.005), np.clip(gb, 0.0, 1.5) * eb, 0.0)
			pf_1 = np.where(np.isfinite(eb) & (np.abs(eb) < 0.005), eb, 0.0)
			Rg, _, _, _ = _run_spline(fd, n_jobs=n_jobs, prnu_flat=pf_g)
			R1, _, _, _ = _run_spline(fd, n_jobs=n_jobs, prnu_flat=pf_1)
			mg, m1 = _metrics(Rg, st, st['sky_al']), _metrics(R1, st, st['sky_al'])
			print(f"  -> apply S{sb}: g={gb:.2f}:{mg} | g=1.0:{m1}", flush=True)
			frec['best_apply'] = dict(sector=sb, r=round(rb, 4), gain=round(gb, 4), gain_scaled=mg, unit_gain=m1)
			if lbl == 's94_331':
				has_tex = shutil.which('latex') is not None
				plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 8.2})
				pk = int(st['top'][len(st['top']) // 2])
				sig_pk = np.sqrt(np.maximum(st['sig2'][pk], 0.25))
				fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.35), gridspec_kw={'wspace': 0.34, 'top': 0.80, 'bottom': 0.14, 'left': 0.065, 'right': 0.945})
				for ci, (Rc, ttl) in enumerate([
					(R_sp, r'\texttt{7e9876b} (no $T_0$)' + f"\n{mb['m_d']:.2f} / {mb['z5d']:.1f} / {mb['psd']:.0f}"),
					(Rg, rf'+\,S{sb} ($r={rb:.2f}, g={gb:.2f}$)' + f"\n{mg['m_d']:.2f} / {mg['z5d']:.1f} / {mg['psd']:.0f}"),
					(R1, rf'+\,S{sb} ($g=1.0$)' + f"\n{m1['m_d']:.2f} / {m1['z5d']:.1f} / {m1['psd']:.0f}"),
				]):
					ax = axes[ci]
					im = ax.imshow(np.where(st['on_ccd'], Rc[pk] / sig_pk, np.nan), origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
					ax.set_title(ttl, fontsize=8.0, pad=3.5)
					ax.set_xlabel('Pixel X (px)', fontsize=8.2)
					if ci == 0:
						ax.set_ylabel('Pixel Y (px)', fontsize=8.2)
					div = make_axes_locatable(ax)
					cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
					cb.ax.tick_params(labelsize=6.8)
					cb.set_label(r'Residual ($\sigma$)', fontsize=7.2)
				fig.suptitle(rf'S94 331 (frame $t={pk}$, $m_d / z_{{5\mathrm{{d}}}} / \mathrm{{PSD}}$): modern 200-s S{sb} donor $T_0$ PRNU flat', y=0.955, fontsize=9.1)
				p_prnu = os.path.join(bench_out, 'diag_s94_modern_200s_prnu.png')
				with warnings.catch_warnings():
					warnings.simplefilter('ignore')
					fig.savefig(p_prnu, dpi=300, bbox_inches='tight')
				plt.close(fig)
				print(f"  saved={p_prnu}", flush=True)
		out['modern_200s_prnu'][lbl] = frec

	# --- 2. Order=5 shift Gibbs ringing fix for dynamic full-well saturation bleed ---
	print('\n=== 2. Order=5 shift bleed-isolation test (apples-to-apples Stage-1 shift) ===', flush=True)
	for lbl in ('s94_331', 's94_326', 's67_south', 's20_c12', 'yzo'):
		fd = _load_npz_field(cache_dir, lbl)
		R_sp, rc_sp, B_sp, d_sp = _run_spline(fd, n_jobs=n_jobs)
		st = _eval_state(fd, R_sp, B_sp, rc_sp, diag=d_sp)
		sat_3d = np.isfinite(fd['flux_raw']) & (fd['flux_raw'] > 7.2e4)
		# Detect dynamic bleed from star-subtracted cube (raw - B_sp)
		bleed_3d = grow_dynamic_bleed_mask(fd['flux_raw'], fd['flux_raw'] - B_sp, sat_thresh=7.2e4)
		n_hit = int(np.sum(sat_3d | bleed_3d))
		zero3 = np.zeros_like(sat_3d, dtype=bool)
		R_s1_base = _shift_bleed_isolated(fd['flux_raw'], B_sp, fd['shift'], rc_sp, zero3, zero3)
		mb = _metrics(R_s1_base, st, st['sky_al'])
		if n_hit > 0:
			R_iso = _shift_bleed_isolated(fd['flux_raw'], B_sp, fd['shift'], rc_sp, bleed_3d, sat_3d)
			mi = _metrics(R_iso, st, st['sky_al'])
		else:
			R_iso = R_s1_base
			mi = mb
		rec = dict(n_bleed_px=n_hit, stage1_base=mb, bleed_iso=mi)
		if lbl == 's94_331':
			# Check exact comb region (x=14..28, y=75..88) incl. col 21
			comb_b = np.nanmedian(R_s1_base[st['top'], 75:88, 14:29], axis=(0, 1))
			comb_i = np.nanmedian(R_iso[st['top'], 75:88, 14:29], axis=(0, 1))
			rec['comb_cols_base'] = [round(float(v), 1) for v in comb_b]
			rec['comb_cols_iso'] = [round(float(v), 1) for v in comb_i]
			print(f"  [s94_331 comb base]: {rec['comb_cols_base']}", flush=True)
			print(f"  [s94_331 comb iso ]: {rec['comb_cols_iso']}", flush=True)
			has_tex = shutil.which('latex') is not None
			plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 8.0})
			fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.2), gridspec_kw={'wspace': 0.34, 'hspace': 0.34, 'top': 0.90, 'bottom': 0.07, 'left': 0.09, 'right': 0.92})
			ti = 185
			sig_ti = np.sqrt(np.maximum(st['sig2'][ti], 0.25))
			for ri, (sl, ttl_r) in enumerate([(slice(None), 'Full 90x90'), (slice(68, 90), 'Comb zoom (y=68..89, x=10..33)')]):
				slx = slice(None) if ri == 0 else slice(10, 34)
				for ci, (Rc, tag, m) in enumerate([(R_s1_base, r'Standard \texttt{order=5} shift', mb), (R_iso, 'Bleed-isolated order=5 shift', mi)]):
					ax = axes[ri, ci]
					z = np.where(st['on_ccd'], Rc[ti] / sig_ti, np.nan)[sl, slx]
					im = ax.imshow(z, origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
					ax.set_title(f"{ttl_r}: {tag}\n{m['m_d']:.2f} / {m['z5d']:.1f} / {m['psd']:.0f}", fontsize=7.9, pad=3.0)
					if ci == 0:
						ax.set_ylabel('Pixel Y (px)', fontsize=8.0)
					if ri == 1:
						ax.set_xlabel('Pixel X (px)', fontsize=8.0)
					div = make_axes_locatable(ax)
					cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
					cb.ax.tick_params(labelsize=6.6)
					cb.set_label(r'Residual ($\sigma$)', fontsize=7.0)
			fig.suptitle(r'S94 331 ($t=185$): eliminating \texttt{order=5} shift Gibbs comb from saturation bleed', y=0.96, fontsize=9.2)
			p_cb = os.path.join(bench_out, 'diag_s94_331_bleed_comb_fix.png')
			with warnings.catch_warnings():
				warnings.simplefilter('ignore')
				fig.savefig(p_cb, dpi=300, bbox_inches='tight')
			plt.close(fig)
			print(f"  saved={p_cb}", flush=True)
		out['bleed_isolated_shift'][lbl] = rec
		print(f"  [{lbl:9s}] n_bleed={n_hit:6d} | s1_base={mb['m_d']:.2f}/{mb['z5d']:.1f}/{mb['psd']:.0f} -> iso={mi['m_d']:.2f}/{mi['z5d']:.1f}/{mi['psd']:.0f}", flush=True)

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	p_json = os.path.join(bench_out, 'ozstar_s94_modern_prnu_and_bleed_shift.json')
	with open(p_json, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"DONE elapsed={out['elapsed_s']}s saved={p_json}", flush=True)


if __name__ == '__main__':
	main()
