"""The field set for periodic validation: cached TESScut cutouts spanning cadence (30 min / 10 min / 200 s),
ecliptic and galactic latitude and crowding. Labels are used for the Gaia CSV cache and the eval output folders.
usage (module): from fields import FIELDS; FIELDS[label] -> dict(tpf, ra, dec, note)
"""
import os

C = os.path.expanduser('~/.lightkurve/cache/tesscut')
FIELDS = {
    'yzo': dict(tpf=f'{C}/tess-s0031-4-3_100.883958_-72.590369_90x90_astrocut.fits', ra=100.883958, dec=-72.590369,
                note='S31, 10 min, ecl. lat -85, dense southern field (development field)'),
    'toi519': dict(tpf=f'{C}/tess-s0061-2-3_124.606950_-19.662917_90x90_astrocut.fits', ra=124.606950, dec=-19.662917,
                   note='S61, 200 s, ecl. lat -38, crowded low galactic latitude (development field)'),
    'cdj': dict(tpf=f'{C}/tess-s0021-4-3_269.048792_62.757069_90x90_astrocut.fits', ra=269.048792, dec=62.757069,
                note='S21, 30 min, ecl. lat +85, northern CVZ edge, SN 2020cdj host'),
    's32_ecl': dict(tpf=f'{C}/tess-s0032-1-1_64.390000_0.523300_90x90_astrocut.fits', ra=64.39, dec=0.5233,
                    note='S32, 10 min, ecl. lat -18, camera 1'),
    's43_ecl': dict(tpf=f'{C}/tess-s0043-1-3_7.287433_4.721151_90x90_astrocut.fits', ra=7.287433, dec=4.721151,
                    note='S43, 10 min, ecl. lat +1 (ecliptic: asteroids, large beaming drift), high galactic latitude'),
    's57_200s': dict(tpf=f'{C}/tess-s0057-1-3_10.387800_20.930900_90x90_astrocut.fits', ra=10.3878, dec=20.9309,
                     note='S57, 200 s, ecl. lat +14, camera 1'),
    's67_south': dict(tpf=f'{C}/tess-s0067-2-4_303.115500_-55.356300_90x90_astrocut.fits', ra=303.1155, dec=-55.3563,
                      note='S67, 200 s, ecl. lat -35, southern, galactic lat -35'),
}
EXTRA = [k for k in FIELDS if k not in ('yzo', 'toi519')]
