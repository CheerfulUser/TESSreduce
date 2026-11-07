"""Compare two Fausnaugh retest folders (saved npz per SN): early 8-h rms and Tlim versus ISIS, and the shape residual
of the TESSreduce light curve fitted to ISIS. usage: python3 compare_fausnaugh.py <folderA> <folderB>"""
import os, sys, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fausnaugh_retest import bin8, tlim
a, b = sys.argv[1:3]; root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
def metrics(p):
    z = np.load(p); t, f, ti, fi = z['t_tr'], z['f_tr'], z['t_isis'], z['f_isis']
    sel = (ti > np.nanmin(t)) & (ti < np.nanmax(t)); ok = np.isfinite(f)
    lim_i, rms_i = tlim(ti[sel], fi[sel]); lim_t, rms_t = tlim(t[ok], f[ok])
    tbi, fbi = bin8(ti[sel], fi[sel]); fbt = np.interp(tbi, *bin8(t[ok], f[ok]))
    A = np.column_stack([fbt, np.ones_like(fbt)]); c = np.linalg.lstsq(A, fbi, rcond=None)[0]
    res = fbi - A @ c; peak = np.nanmax(fbi)
    return lim_i, lim_t, rms_t * c[0], rms_i, float(np.std(res) / peak)
print(f'{"SN":10s} {"Tlim ISIS":>9s} {"Tlim A":>7s} {"Tlim B":>7s} | {"rms A":>6s} {"rms B":>6s} {"ISIS":>6s} (ISIS units) | shape A  shape B')
better = 0; n = 0
for p in sorted(glob.glob(f'{root}/{a}/SN*.npz')):
    q = p.replace(f'/{a}/', f'/{b}/')
    if not os.path.exists(q) or '_' in os.path.basename(p): continue
    try: ma = metrics(p); mb = metrics(q)
    except Exception as e: print(os.path.basename(p)[:-4], 'skipped:', e); continue
    n += 1; better += mb[2] < ma[2]
    print(f'{os.path.basename(p)[:-4]:10s} {ma[0]:9.2f} {ma[1]:7.2f} {mb[1]:7.2f} | {ma[2]:6.2f} {mb[2]:6.2f} {ma[3]:6.2f} | {100 * ma[4]:6.1f}%  {100 * mb[4]:6.1f}%')
print(f'early rms better in B for {better}/{n}')
