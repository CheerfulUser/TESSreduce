"""Build the packaged fallback zeropoint map from the TESSELLATE per-cut zeropoints of Sectors 27-55 (Y3 & Y4).

Inputs (collected on ozstar by data/precision_s34/... collect_zp.py):
  data/tessellate_zp_y3y4.csv          sector, cam, ccd, cut, zp_ab, e_zp for every calibrated cut
  data/tessellate_zp_offset_check.csv  the Gaia Rp Vega->AB offset actually applied in each sector, recovered by
                                       matching calibration stars to the cut Gaia catalogue
Most sectors were calibrated with the superseded offset 0.152 (Sectors 40 and 42 with 0.379); the published value is
0.3561 (Riello et al. 2021, Table 3; field_calibration.GAIA_RP_AB_OFFSET), so each sector's zeropoints are shifted
by 0.3561 - applied offset.

Output: tessreduce/tessellate_zp_map.csv with one row per (camera, CCD, cut): the cut centre in the PRF/CCD pixel
convention used by tessreduce (column = FFI array x + 1, row = FFI array y + 1), the median zeropoint over sectors,
its robust sector-to-sector scatter, and the number of sectors."""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'tessreduce', 'tessellate_zp_map.csv')
GAIA_RP_AB_OFFSET = 25.1040 - 24.7479  # Riello et al. (2021) Table 3, as tessreduce.field_calibration
N, OVERLAP, CUT_SIZE = 8, 10, 266  # TESSELLATE 8x8 cuts per CCD, 266 px each with overlap


def cut_corner(cut):
    """TESSELLATE cut corner (FFI array x, y), as in tessellate.localisation.CutWCS._get_corner."""
    i = cut - 1
    col, row = i % N, i // N
    step = 2048 / N
    x, y = np.floor(44 + col * step), np.floor(row * step)
    x -= OVERLAP if col == N - 1 else (OVERLAP // 2 if col else 0)
    y -= OVERLAP if row == N - 1 else (OVERLAP // 2 if row else 0)
    return x, y


if __name__ == '__main__':
    z = pd.read_csv(os.path.join(HERE, 'data', 'tessellate_zp_y3y4.csv'))
    off = pd.read_csv(os.path.join(HERE, 'data', 'tessellate_zp_offset_check.csv')).groupby('sector').applied_offset.median()
    z = z[z.sector.isin(off.index) & np.isfinite(z.zp_ab)].copy()
    z['zp_ab'] += GAIA_RP_AB_OFFSET - z.sector.map(off)
    rows = []
    for (cam, ccd, cut), g in z.groupby(['cam', 'ccd', 'cut']):
        x0, y0 = cut_corner(cut)
        med = float(np.median(g.zp_ab))
        rows.append(dict(cam=cam, ccd=ccd, cut=cut, column=x0 + CUT_SIZE / 2 + 1, row=y0 + CUT_SIZE / 2 + 1,
                         zp_ab=round(med, 4), zp_scatter=round(float(1.4826 * np.median(np.abs(g.zp_ab - med))), 4),
                         n_sectors=len(g)))
    m = pd.DataFrame(rows)
    with open(OUT, 'w') as fh:
        fh.write('# TESSreduce fallback zeropoint map: median TESSELLATE AB zeropoint per camera/CCD/cut over Sectors 27-55,\n'
                 '# corrected to the Gaia Rp Vega->AB offset of Riello et al. (2021), 0.3561 (sectors were calibrated with 0.152 or 0.379).\n'
                 '# column/row: cut centre in CCD pixels (FFI array index + 1). zp_scatter: robust sector-to-sector scatter.\n')
        m.to_csv(fh, index=False)
    print(f'{len(m)} cells -> {OUT}')
    print('zp median %.3f, range %.3f-%.3f; median scatter %.3f; median sectors per cell %d' % (
        m.zp_ab.median(), m.zp_ab.min(), m.zp_ab.max(), m.zp_scatter.median(), m.n_sectors.median()))
    print(m.groupby('cam').zp_ab.median().round(3).to_string())
