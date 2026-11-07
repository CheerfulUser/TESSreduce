"""AB - Vega zeropoint offsets of the Gaia DR3 passbands (calibrimbore data/gaia_bands), computed as for the
package's G_RP constant: zp_AB - zp_Vega from calibrimbore.bill.get_pb_zpt (pysynphot Vega spectrum)."""
import sys
import numpy as np
np.alltrue = np.all
np.sometrue = np.any
np.product = np.prod
np.trapz = getattr(np, 'trapz', np.trapezoid)
sys.path.insert(0, '/Users/rridden/Documents/work/code/calibrimbore')
import pysynphot as S
from calibrimbore.bill import get_pb_zpt

D = '/Users/rridden/Documents/work/code/calibrimbore/calibrimbore/data/gaia_bands'
for k, name in (('b', 'G_BP'), ('g', 'G'), ('r', 'G_RP')):
    band = S.ArrayBandpass(*np.loadtxt(f'{D}/gaia3_{k}.dat')[:, :2].T)
    ab = get_pb_zpt(band, reference='ab', model_mag=0)
    vega = get_pb_zpt(band, reference='vega', model_mag=0)
    print('%-5s zp_AB - zp_Vega = %.4f mag' % (name, ab - vega))
