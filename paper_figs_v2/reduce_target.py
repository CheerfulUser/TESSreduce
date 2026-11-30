"""Reduce one paper target with the current TESSreduce and save the products used by the v2 figures."""
import argparse
import contextlib
import io
import os
import time
import numpy as np
import tessreduce as tr

TARGETS = {
    'sn2020fqv': dict(tpf='/Users/rridden/Documents/work/data/tess/2020fqv.fits'),
    'sn2020fqv_kernel': dict(tpf='/Users/rridden/Documents/work/data/tess/2020fqv.fits', kernel_match=True),
    'sn2020cdj': dict(sn='sn2020cdj', time='max'),
    'sn2020yzo': dict(sn='sn2020yzo'),
    'sn2020adw': dict(sn='sn2020adw'),
    'grb191016a': dict(ra=30.26933, dec=24.50988, sector=17, quality_bitmask='default'),
    'dn_sdssj1227': dict(ra=186.9201047, dec=51.6569499, sector=15),
}

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def build(name):
    t = TARGETS[name]
    kw = dict(plot=False, verbose=1, timing=True, backend='loky', kernel_match=t.get('kernel_match', False),
              quality_bitmask=t.get('quality_bitmask', 'default'), phot_method='scene',
              vector_path='/Users/rridden/Documents/work/data/tess/TESSVectors')
    if 'tpf' in t:
        return tr.tessreduce(tpf=t['tpf'], **kw), None
    if 'sn' in t:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            obs = tr.sn_lookup(t['sn'], time=t.get('time', 'disc'))
        return tr.tessreduce(obs_list=obs, **kw), buf.getvalue()
    return tr.tessreduce(ra=t['ra'], dec=t['dec'], sector=t['sector'], **kw), None


def star_zeropoints(tess, mag_lo=11.0, mag_hi=15.5, stamp_size=9, poly_order=2):
    """Stage-1 per-star zeropoints of the default Gaia pathway (field_calibration._calibrate_common)."""
    from tessreduce import field_calibration as fc, scene_photom as sp
    cat = tess.cat
    ra, dec, mag = cat['RA_ICRS'].values, cat['DE_ICRS'].values, cat['rp_ab'].values
    x, y = tess.wcs.all_world2pix(ra, dec, 0)
    ny, nx = tess.ref.shape
    idx = np.where((mag > mag_lo) & (mag < mag_hi) & (x > 5) & (x < nx - 5) & (y > 5) & (y < ny - 5))[0]
    idx = idx[fc._select_isolated(ra[idx], dec[idx], mag[idx], ra, dec, mag)]
    rows = []
    for i in idx:
        col = int(np.clip(tess.column - int(tess.size // 2) + x[i] + 45, 45, 2090))
        row = int(np.clip(tess.row - int(tess.size // 2) + y[i] + 1, 1, 2040))
        prf = sp._prf_cache(tess.camera, tess.ccd, tess.sector, col, row, tess._prf_path)
        f, ef = fc._fit_star(np.asarray(tess.ref, float), prf, x[i], y[i], stamp_size, poly_order)
        if f is not None:
            rows.append([mag[i], f, ef, x[i], y[i]])
    rows = np.array(rows)
    keep = fc._err_keep_mask(rows[:, 2], rows[:, 1])
    zp = rows[:, 0] + 2.5 * np.log10(np.where(rows[:, 1] > 0, rows[:, 1], np.nan))
    return np.column_stack([rows, zp, keep])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('name', choices=list(TARGETS))
    name = p.parse_args().name
    os.makedirs(OUT, exist_ok=True)

    t0 = time.perf_counter()
    tess, obs = build(name)
    runtime = time.perf_counter() - t0

    # raw-aperture light curve at the target (5x5 sum of the uncorrected cutout)
    x, y = tess.wcs.all_world2pix(tess.ra, tess.dec, 0)
    x, y = int(np.round(x)), int(np.round(y))
    raw_lc = np.nansum(tess.flux_raw[:, y - 2:y + 3, x - 2:x + 3], axis=(1, 2))

    # frame for the background figure: the good frame with the highest background at the target (9x9 box), where
    # background errors would show in the light curve
    bkg_level = np.nanmedian(tess.bkg_orig, axis=(1, 2))
    bkg_target = np.nanmedian(tess.bkg_orig[:, y - 4:y + 5, x - 4:x + 5], axis=(1, 2))
    good = np.isfinite(bkg_target) & (np.nansum(tess.flux_raw, axis=(1, 2)) != 0)
    # only frames that subtract well: robust scatter of the difference frame away from the target, relative to the
    # photon noise of the background (scatter / sqrt(background)), within 1.5x the sector median. Raw scatter would
    # reject every high-background frame; this excludes frames that subtract worse than their background explains,
    # such as those just after an orbit start while the pointing settles.
    away = np.ones(tess.flux.shape[1:], bool)
    away[max(y - 6, 0):y + 7, max(x - 6, 0):x + 7] = False
    resid = np.array([1.4826 * np.nanmedian(np.abs(fr[away] - np.nanmedian(fr[away]))) for fr in tess.flux])
    excess = resid / np.sqrt(np.clip(bkg_level, 1, None))
    good &= excess < 1.5 * np.nanmedian(excess[good])
    i_bkg = int(np.where(good)[0][np.argmax(bkg_target[good])])
    i_peak = int(np.nanargmax(tess.lc[1]))

    np.savez_compressed(
        os.path.join(OUT, f'{name}.npz'),
        mjd=tess.mjd, lc=tess.lc, sky=tess.sky, raw_lc=raw_lc, xy=np.array([x, y]),
        shift=tess.shift, zp=tess.zp, zp_e=tess.zp_e, ra=tess.ra, dec=tess.dec,
        sector=tess.sector, camera=tess.camera, ccd=tess.ccd, column=tess.column, row=tess.row,
        ref=tess.ref, ref_ind=tess.ref_ind, mask=tess.mask, qe=tess.qe[i_bkg],
        i_bkg=i_bkg, raw_frame=tess.flux_raw[i_bkg], bkg1_frame=tess.bkg_orig[i_bkg],
        bkg2_frame=tess.bkg[i_bkg], diff_frame=tess.flux[i_bkg], i_peak=i_peak,
        peak_frame=tess.flux[i_peak], aligned_frame=tess._flux_aligned[i_bkg],
        bkg_level=bkg_level, runtime=runtime, wcs_header=tess.wcs.to_header_string(),
        star_zp=star_zeropoints(tess))
    if obs is not None:
        with open(os.path.join(OUT, f'{name}_lookup.txt'), 'w') as f:
            f.write(obs)
    print(f'{name}: zp={tess.zp:.3f}+-{tess.zp_e:.3f}, runtime {runtime:.0f}s')


if __name__ == '__main__':
    main()
