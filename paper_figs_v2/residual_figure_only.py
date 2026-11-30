"""Rebuild only the calibration residual figure (calibration_figs.residual_figures) without the other calibration figures."""
import json
import os
import calibration_figs as cf

out = cf.residual_figures(cf.spectra())
path = os.path.join(cf.DATA, 'calibration_numbers.json')
d = json.load(open(path)) if os.path.exists(path) else {}
d['composite'] = out
json.dump(d, open(path, 'w'), indent=1)
for k, v in out.items():
    print('%-10s median %+.1f mmag, 16-84%% %+.1f to %+.1f, n=%d (%d clipped)' % (k, v['median'], v['p16'], v['p84'], v['n'], v['n_clipped']))
