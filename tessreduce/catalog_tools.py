import numpy as np
import os
import matplotlib.pyplot as plt
import lightkurve as lk
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord, Angle
from copy import deepcopy
import pandas as pd
from .R_load import R_val

package_directory = os.path.dirname(os.path.abspath(__file__)) + '/'

from .helpers import *

def Get_Catalogue(ra,dec,shape, Catalog = 'gaia'):
	"""
	Get the coordinates and mag of all sources in the field of view from a specified catalogue.


	I/347/gaia2dis   Distances to 1.33 billion stars in Gaia DR2 (Bailer-Jones+, 2018)

	-------
	Inputs-
	-------
		tpf 				class 	target pixel file lightkurve class
		Catalogue 			str 	Permitted options: 'gaia', 'dist', 'ps1'
	
	--------
	Outputs-
	--------
		coords 	array	coordinates of sources
		Gmag 	array 	Gmags of sources
	"""
	c1 = SkyCoord(ra, dec, frame='icrs', unit='deg')
	# Use pixel scale for query size	
	pix_scale = 21.0
	rad = Angle(np.max(shape[1:]) * pix_scale + 60, "arcsec")
	# We are querying with a diameter as the radius, overfilling by 2x.
	from astroquery.vizier import Vizier
	Vizier.ROW_LIMIT = -1
	if Catalog == 'gaia':
		catalog = "I/355/gaiadr3"
	elif Catalog == 'dist':
		catalog = "I/355/gaiadr3"
	elif Catalog == 'ps1':
		catalog = "II/349/ps1"
	elif Catalog == 'skymapper':
		#catalog = 'II/358/smss'
		result = _get_skymapper(c1,rad)
	else:
		raise ValueError(f"{catalog} not recognised as a catalog. Available options: 'gaia', 'dist','ps1'")
	if Catalog == 'gaia':
		result = _query_gaia(c1, rad)
	elif Catalog == 'ps1':
		result = Vizier.query_region(c1, catalog=[catalog],
									 radius=Angle(np.max(shape[1:]) * pix_scale + 60, "arcsec"))

	no_targets_found_message = ValueError('Either no sources were found in the query region '
										  'or Vizier is unavailable')
	#too_few_found_message = ValueError('No sources found brighter than {:0.1f}'.format(magnitude_limit))
	if result is None:
		raise no_targets_found_message
	elif len(result) == 0:
		raise no_targets_found_message
	if Catalog not in ('skymapper', 'gaia'):
		result = result[catalog].to_pandas()
	if Catalog == 'gaia':
		result = result[np.isfinite(result.Gmag) & (result.Gmag < 19)].reset_index(drop=True)
		if len(result) == 0:
			raise no_targets_found_message
	if Catalog == 'ps1':
		result = result[np.isfinite(result.rmag) & np.isfinite(result.imag)]
		result = PS1_to_TESS_mag(result)
	
	return result 


_GAIA_CACHE = {}


def cache_dir(sub=None):
	"""
	Directory for files the package downloads once and reuses (Gaia queries, PRF models):
	$TESSREDUCE_CACHE or ~/.tessreduce, with an optional subdirectory. Created if needed.
	"""
	d = os.environ.get('TESSREDUCE_CACHE', os.path.join(os.path.expanduser('~'), '.tessreduce'))
	if sub is not None:
		d = os.path.join(d, sub)
	os.makedirs(d, exist_ok=True)
	return d


def _query_gaia(coord, rad):
	"""
	Gaia DR3 sources within rad of coord, with the VizieR column names used across the
	package (Source, RA_ICRS, DE_ICRS, Gmag, BPmag, RPmag). The ESA Gaia archive is queried
	first and VizieR only if it fails, and the result is cached for the session, so the
	mask, calibration and scene neighbours of one field share a single query.
	"""
	key = (round(coord.ra.deg, 5), round(coord.dec.deg, 5), round(rad.arcsec, 1))
	if key in _GAIA_CACHE:
		return _GAIA_CACHE[key].copy()
	# on disk across sessions as well, so a field is only ever queried once
	disk = os.path.join(cache_dir('gaia'), 'gaia_%.5f_%.5f_%.1f.csv' % key)
	if os.path.exists(disk):
		try:
			result = pd.read_csv(disk)
			_GAIA_CACHE[key] = result
			return result.copy()
		except Exception:
			pass
	result = None
	try:
		from astroquery.gaia import Gaia
		Gaia.ROW_LIMIT = -1
		job = Gaia.cone_search_async(coord, radius=rad,
									 columns=['source_id', 'ra', 'dec', 'phot_g_mean_mag',
											  'phot_bp_mean_mag', 'phot_rp_mean_mag'])
		result = job.get_results().to_pandas()
		result = result.rename(columns={'source_id': 'Source', 'SOURCE_ID': 'Source', 'ra': 'RA_ICRS',
										'dec': 'DE_ICRS', 'phot_g_mean_mag': 'Gmag',
										'phot_bp_mean_mag': 'BPmag', 'phot_rp_mean_mag': 'RPmag'})
	except Exception:
		from astroquery.vizier import Vizier
		Vizier.ROW_LIMIT = -1
		# Server-side column_filters={'Gmag':'<19'} is unreliable here -- it
		# has been observed to return an empty result even when the same
		# unfiltered query clearly contains matching sources (confirmed by
		# re-querying without the filter and checking Gmag client-side).
		# Filter in pandas instead of relying on Vizier's filter.
		viz = Vizier.query_region(coord, catalog=['I/355/gaiadr3'], radius=rad)
		if viz is not None and len(viz) > 0:
			result = viz['I/355/gaiadr3'].to_pandas()
	if result is not None:
		_GAIA_CACHE[key] = result
		try:
			result.to_csv(disk, index=False)
		except Exception:
			pass
		result = result.copy()
	return result


def _get_skymapper(coord,rad):
	query = f'https://skymapper.anu.edu.au/sm-cone/public/query?RA={coord.ra.value}&DEC={coord.dec.value}&SR={np.round(rad.deg,3)}&RESPONSEFORMAT=CSV'
	try:
		sm = pd.read_csv(query)
	except Exception:
		return None
	if len(sm) > 0:
		keep = ['object_id','raj2000','dej2000','u_psf', 'e_u_psf',
				'v_psf', 'e_v_psf','g_psf', 'e_g_psf','r_psf', 
				'e_r_psf','i_psf', 'e_i_psf','z_psf', 'e_z_psf']
		sm = sm[keep]
		sm = sm.rename(columns={'raj2000':'RAJ2000','dej2000':'DEJ2000','u_psf':'umag',
								'v_psf':'vmag','g_psf':'gmag','r_psf':'rmag',
								'i_psf':'imag','z_psf':'zmag',
								'e_u_psf':'e_umag','e_v_psf':'e_vmag','e_g_psf':'e_gmag',
								'e_r_psf':'e_rmag','e_i_psf':'e_imag','e_z_psf':'e_zmag'})
		sm = SM_to_TESS_mag(sm)
	else:
		sm = None
	return sm



def Get_Catalogue_External(ra,dec,size,Catalog = 'gaia'):
	"""
	Get the coordinates and mag of all sources in the field of view from a specified catalogue.


	I/347/gaia2dis   Distances to 1.33 billion stars in Gaia DR2 (Bailer-Jones+, 2018)

	-------
	Inputs-
	-------
		tpf 				class 	target pixel file lightkurve class
		Catalogue 			str 	Permitted options: 'gaia', 'dist', 'ps1'
	
	--------
	Outputs-
	--------
		coords 	array	coordinates of sources
		Gmag 	array 	Gmags of sources
	"""
	c1 = SkyCoord(ra, dec, frame='icrs', unit='deg')
	# Use pixel scale for query size
	pix_scale = 21.0
	# We are querying with a diameter as the radius, overfilling by 2x.
	from astroquery.vizier import Vizier
	Vizier.ROW_LIMIT = -1
	if Catalog == 'gaia':
		catalog = "I/355/gaiadr3"
	elif Catalog == 'dist':
		catalog = "I/355/gaiadr3"
	elif Catalog == 'ps1':
		catalog = "II/349/ps1"
	elif Catalog == 'skymapper':
		catalog = 'II/358/smss'
	else:
		raise ValueError(f"{catalog} not recognised as a catalog. Available options: 'gaia', 'dist','ps1'")
	if Catalog == 'gaia':
		result = Vizier.query_region(c1, catalog=[catalog],
							 		 radius=Angle(size * pix_scale + 60, "arcsec"),column_filters={'Gmag':'<19'},cache=False)
	else:
		result = Vizier.query_region(c1, catalog=[catalog],
									 radius=Angle(size * pix_scale + 60, "arcsec"),cache=False)

	no_targets_found_message = ValueError('Either no sources were found in the query region '
										  'or Vizier is unavailable')
	#too_few_found_message = ValueError('No sources found brighter than {:0.1f}'.format(magnitude_limit))
	if result is None:
		raise no_targets_found_message
	elif len(result) == 0:
		raise no_targets_found_message
	result = result[catalog].to_pandas()
	
	return result 

def _gaia_to_tess_ab(df):
	"""TESS AB magnitude from Gaia DR3 RPmag (and BPmag colour spline when present), matching field_calibration."""
	from .field_calibration import gaia_tess_mag, GAIA_RP_AB_OFFSET
	n = len(df)
	rp = df['RPmag'].values.astype(float) if 'RPmag' in df.columns else np.full(n, np.nan)
	bp = df['BPmag'].values.astype(float) if 'BPmag' in df.columns else np.full(n, np.nan)
	g = df['Gmag'].values.astype(float) if 'Gmag' in df.columns else np.full(n, np.nan)
	tmag = gaia_tess_mag(rp, bp)
	rp_ok = np.isfinite(rp) & (rp > 0)
	tmag = np.where(np.isfinite(tmag), tmag, np.where(rp_ok, rp + GAIA_RP_AB_OFFSET, g - 0.40))
	return tmag


def Get_Gaia_External(ra,dec,size,wcsObj,magnitude_limit = 18, Offset = 10):
	"""
	Get the coordinates and mag of all gaia sources in the field of view.

	-------
	Inputs-
	-------
		tpf 				class 	target pixel file lightkurve class
		magnitude_limit 	float 	cutoff for Gaia sources
		Offset 				int 	offset for the boundary 
	
	--------
	Outputs-
	--------
		coords 	array	coordinates of sources
		Gmag 	array 	Gmags of sources 
	"""
	keys = ['objID','RAJ2000','DEJ2000','e_RAJ2000','e_DEJ2000','gmag','e_gmag','gKmag','e_gKmag','rmag',
			'e_rmag','rKmag','e_rKmag','imag','e_imag','iKmag','e_iKmag','zmag','e_zmag','zKmag','e_zKmag',
			'ymag','e_ymag','yKmag','e_yKmag','tmag','gaiaid','gaiamag','gaiadist','gaiadist_u','gaiadist_l',
			'row','col']

	#result =  Get_Catalogue_External(ra,dec,size,Catalog = 'gaia')

	result = Get_Catalogue_External(ra,dec,size,Catalog='gaia')

	result = result[result.Gmag < magnitude_limit]
	if len(result) == 0:
		raise ValueError('Either no sources were found in the query region or Vizier is unavailable')
	radecs = np.vstack([result['RA_ICRS'], result['DE_ICRS']]).T
	try:
		coords = wcsObj.all_world2pix(radecs, 0) ## TODO, is origin supposed to be zero or one?
	except:
		good_coords = []
		for i,radec in enumerate(radecs):
			try:
				c = wcsObj.all_world2pix(radec[0],radec[1], 0)
				good_coords.append(i)
			except:
				pass
		radecs = radecs[good_coords]
		result = result.iloc[good_coords]
		coords = wcsObj.all_world2pix(radecs, 0) ## TODO, is origin supposed to be zero or one?

	source = result['Source'].values
	tmag_all = _gaia_to_tess_ab(result)
	ind = (((coords[:,0] >= -10) & (coords[:,1] >= -10)) &
		   ((coords[:,0] < (size + 10)) & (coords[:,1] < (size + 10))))
	coords = coords[ind]
	radecs = radecs[ind]
	source = source[ind]
	Tmag = tmag_all[ind]
	return radecs, Tmag, source

def Get_Gaia(ra,dec,wcs,shape, magnitude_limit = 18, Offset = 10):
	"""
	Get the coordinates and mag of all gaia sources in the field of view.

	-------
	Inputs-
	-------
		tpf 				class 	target pixel file lightkurve class
		magnitude_limit 	float 	cutoff for Gaia sources
		Offset 				int 	offset for the boundary 
	
	--------
	Outputs-
	--------
		coords 	array	coordinates of sources
		Gmag 	array 	Gmags of sources 
	"""
	keys = ['objID','RAJ2000','DEJ2000','e_RAJ2000','e_DEJ2000','gmag','e_gmag','gKmag','e_gKmag','rmag',
			'e_rmag','rKmag','e_rKmag','imag','e_imag','iKmag','e_iKmag','zmag','e_zmag','zKmag','e_zKmag',
			'ymag','e_ymag','yKmag','e_yKmag','tmag','gaiaid','gaiamag','gaiadist','gaiadist_u','gaiadist_l',
			'row','col']

	result =  Get_Catalogue(ra,dec,shape, Catalog = 'gaia')

	result = result[result.Gmag < magnitude_limit]
	if len(result) == 0:
		raise ValueError('Either no sources were found in the query region or Vizier is unavailable')
	radecs = np.vstack([result['RA_ICRS'], result['DE_ICRS']]).T
	coords = wcs.all_world2pix(radecs, 0) ## TODO, is origin supposed to be zero or one?
	tmag_all = _gaia_to_tess_ab(result)
	ind = (((coords[:,0] >= -10) & (coords[:,1] >= -10)) &
		   ((coords[:,0] < (shape[2] + 10)) & (coords[:,1] < (shape[1] + 10))))
	coords = coords[ind]
	Tmag = tmag_all[ind]
	return coords, Tmag


def mag2flux(mag,zp):
	f = 10**(2/5*(zp-mag))
	return f

def PS1_to_TESS_mag(PS1,ebv = 0):
	zp = 25
	gr = (PS1.gmag - PS1.rmag).values
	
	eg, e = R_val('g',gr=gr,ext=ebv); er, e = R_val('r',gr=gr,ext=ebv)
	ei, e = R_val('i',gr=gr,ext=ebv); ez, e = R_val('z',gr=gr,ext=ebv)
	ey, e = R_val('y',gr=gr,ext=ebv); et, e = R_val('tess',gr=gr,ext=ebv)
	eg = eg  * ebv; er = er  * ebv; ei = ei  * ebv; ez = ez  * ebv
	ey = ey  * ebv; et = et  * ebv

	g = mag2flux(PS1.gmag.values - eg,zp)
	r = mag2flux(PS1.rmag.values - er,zp)
	i = mag2flux(PS1.imag.values - ei,zp)
	z = mag2flux(PS1.zmag.values - ez,zp)
	y = mag2flux(PS1.ymag.values - ey,zp)
	
	# re-derived via calibrimbore (sauron(band='tess.dat',system='ps1',gr_lims=[-.5,.8]))
	cr = 0.23693349; ci = 0.34742086; cz = 0.28054228
	cy = 0.13630491; cp = 0.00036188

	t = (cr*r + ci*i + cz*z + cy*y)*(g/i)**cp
	t = -2.5*np.log10(t) + zp + et
	PS1['tmag'] = t
	return PS1

def SM_to_TESS_mag(SM,ebv = 0):
	zp = 25
	gr = (SM.gmag - SM.rmag).values
	
	eg, e = R_val('g',gr=gr,ext=ebv,system='skymapper')
	er, e = R_val('r',gr=gr,ext=ebv,system='skymapper')
	ei, e = R_val('i',gr=gr,ext=ebv,system='skymapper') 
	ez, e = R_val('z',gr=gr,ext=ebv,system='skymapper')
	et, e = R_val('tess',gr=gr,ext=ebv)
	eg = eg  * ebv; er = er  * ebv; ei = ei  * ebv
	ez = ez  * ebv; et = et  * ebv

	g = mag2flux(SM.gmag.values - eg,zp)
	r = mag2flux(SM.rmag.values - er,zp)
	i = mag2flux(SM.imag.values - ei,zp)
	z = mag2flux(SM.zmag.values - ez,zp)
	
	# re-derived via calibrimbore (sauron(band='tess.dat',system='skymapper',gr_lims=[-.5,.8]))
	cr = 0.25323566; ci = 0.42107837
	cz = 0.32697125; cp = -0.01408441

	t = (cr*r + ci*i + cz*z)*(g/i)**cp
	t = -2.5*np.log10(t) + zp + et
	SM['tmag'] = t
	return SM



def Get_PS1(ra,dec,wcs,shape, magnitude_limit = 20, Offset = 10):
	"""
	Get the coordinates and mag of all PS1 sources in the field of view.

	-------
	Inputs-
	-------
		tpf 				class 	target pixel file lightkurve class
		magnitude_limit 	float 	cutoff for Gaia sources
		Offset 				int 	offset for the boundary 

	--------
	Outputs-
	--------
		coords 	array	coordinates of sources
		Gmag 	array 	Gmags of sources
	"""
	result =  Get_Catalogue(ra,dec,shape, Catalog = 'ps1')
	result = result[np.isfinite(result.rmag) & np.isfinite(result.imag)]# & np.isfinite(result.zmag)& np.isfinite(result.ymag)]
	result = PS1_to_TESS_mag(result)
	
	
	result = result[result.tmag < magnitude_limit]
	if len(result) == 0:
		raise ValueError('Either no sources were found in the query region or Vizier is unavailable')
	radecs = np.vstack([result['RAJ2000'], result['DEJ2000']]).T
	coords = wcs.all_world2pix(radecs, 0) ## TODO, is origin supposed to be zero or one?
	Tessmag = result['tmag'].values
	#Jmag = result['Jmag']
	ind = (((coords[:,0] >= -Offset) & (coords[:,1] >= -Offset)) & 
		   ((coords[:,0] < (shape[1] + Offset)) & (coords[:,1] < (shape[2] + Offset))))
	coords = coords[ind]
	Tessmag = Tessmag[ind]
	#Jmag = Jmag[ind]
	return coords, Tessmag


def Skymapper_df(sm):
	a = np.zeros(len(sm['ObjectId']),dtype=object)
	a[:] = 's'
	b = sm['ObjectId'].values.astype(str).astype(object)
	obj = a+b
	
	keep = ['objID','RAJ2000', 'DEJ2000','e_RAJ2000','e_DEJ2000','gmag', 'e_gmag', 'gKmag',
		   'e_gKmag', 'rmag', 'e_rmag', 'rKmag', 'e_rKmag',
		   'imag', 'e_imag', 'iKmag', 'e_iKmag', 'zmag', 'e_zmag',
		   'zKmag', 'e_zKmag', 'ymag', 'e_ymag', 'yKmag', 'e_yKmag',
		   'tmag']
	df = pd.DataFrame(columns=keep)
	df['objID'] = obj
	df['RAJ2000'] = sm['RAICRS'].values
	df['DEJ2000'] = sm['DEICRS'].values

	df['e_RAJ2000'] = sm['e_RAICRS'].values
	df['e_DEJ2000'] = sm['e_DEICRS'].values

	df['gmag'] = sm['gPSF'].values
	df['rmag'] = sm['rPSF'].values
	df['imag'] = sm['iPSF'].values
	df['zmag'] = sm['zPSF'].values

	df['e_gmag'] = sm['gPSF'].values * np.nan
	df['e_rmag'] = sm['rPSF'].values * np.nan
	df['e_imag'] = sm['iPSF'].values * np.nan
	df['e_zmag'] = sm['zPSF'].values * np.nan

	df['gKmag'] = sm['gPetro'].values
	df['rKmag'] = sm['rPetro'].values
	df['iKmag'] = sm['iPetro'].values
	df['zKmag'] = sm['zPetro'].values
	return df


def Unified_catalog(ra,dec,wcs,shape,magnitude_limit=18,offset=10):
	"""
	Find all sources present in the TESS field from PS!, and Gaia. Catalogs are cross
	matched through distance, and Gaia distances are assigned from Gaia ID.
	Returns a pandas dataframe with all relevant catalog information
	
	------
	Input-
	------
		tpf  lk.Targetpixelfile  target pixel file of the TESS region
		
	-------
	Output-
	-------
		result pd.DataFrame	 Combined catalog
	"""
	
	pd.options.mode.chained_assignment = None
	# need to look at how the icrs coords are offset from J2000
	# Get gaia catalogs 
	gaia = Get_Catalogue(ra,dec,shape, Catalog = 'gaia')
	gaiadist = Get_Catalogue(ra,dec,shape, Catalog = 'dist')
	# Get PS1 and structure it
	if dec > -30:
		ps1 = Get_Catalogue(ra,dec,shape, Catalog = 'ps1')
		ps1 = ps1[np.isfinite(ps1.rmag) & np.isfinite(ps1.imag)]# & np.isfinite(result.zmag)& np.isfinite(result.ymag)]
		ps1 = PS1_to_TESS_mag(ps1)
		keep = ['objID','RAJ2000', 'DEJ2000','e_RAJ2000','e_DEJ2000','gmag', 'e_gmag', 'gKmag',
			   'e_gKmag', 'rmag', 'e_rmag', 'rKmag', 'e_rKmag',
			   'imag', 'e_imag', 'iKmag', 'e_iKmag', 'zmag', 'e_zmag',
			   'zKmag', 'e_zKmag', 'ymag', 'e_ymag', 'yKmag', 'e_yKmag',
			   'tmag']
		result = ps1[keep]
	else:
		sm = Get_Catalogue(ra,dec,shape, Catalog = 'skymapper')
		if 'RAJ2000' not in sm.columns:
			sm = Skymapper_df(sm)
		sm = sm[np.isfinite(sm.rmag) & np.isfinite(sm.imag)]
		sm = SM_to_TESS_mag(sm)
		result = sm
	# Define the columns for Gaia information
	result['gaiaid'] = 0
	result['gaiaid'] = result['gaiaid'].astype(int)
	result['gaiamag'] = np.nan
	result['gaiadist'] = np.nan
	result['gaiadist_u'] = np.nan
	result['gaiadist_l'] = np.nan
	# Set up arrays to calculate the distance between all PS1 and Gaia sources
	dra = np.zeros((len(gaia),len(result)))
	dra = dra + gaia.RA_ICRS.values[:,np.newaxis]
	dra = dra - result.RAJ2000.values[np.newaxis,:]

	dde = np.zeros((len(gaia),len(result)))
	dde = dde + gaia.DE_ICRS.values[:,np.newaxis]
	dde = dde - result.DEJ2000.values[np.newaxis,:]
	# Calculate distance
	dist = np.sqrt(dde**2 + dra**2)
	
	if isinstance(dist,np.ndarray):
		ind = np.argmin(dist,axis=1)

		far = dist <= (1/60**2) * 1 # difference smaller than 1 arcsec
		# Get index of all valid matches and add the Gaia info
		indo = np.nansum(far,axis=1) > 0
		ind = ind[indo]
		result.gaiaid.iloc[ind] = gaia.Source.values[indo]
		result.gaiamag.iloc[ind] = gaia.Gmag.values[indo]
		#result.tmag.iloc[ind] = gaia.Gmag.values[indo] - .5
		# Add Gaia sources without matches to the dataframe
		keys = list(result.keys())
		indo = np.where(~indo)[0]
		for i in indo:
			df = pd.DataFrame(columns=keys)
			row = np.zeros(len(keys)) * np.nan
			df.RAJ2000 = [gaia.RA_ICRS[i]]; df.DEJ2000 = [gaia.DE_ICRS[i]] 
			df.gaiaid = [gaia.Source[i]]; df.gaiamag = [gaia.Gmag[i]]
			result = pd.concat([result, df], ignore_index=True)

		# Find matches from the distance catalog and add them in
		if False:
			s = np.zeros((len(gaiadist),len(result)))
			s = s + gaiadist.Source.values[:,np.newaxis]
			s = s - result.gaiaid.values[np.newaxis,:]
			inds = np.where(s == 0)[0]
			ind = np.zeros(len(result))
			ind[inds] = 1
			ind = ind > 0
			print(max(ind),len(result))
			print('ind ',ind,type(ind))
			result.gaiadist.iloc[ind] = gaiadist.rest
			result.gaiadist_u.iloc[ind] = gaiadist.B_rest
			result.gaiadist_l.iloc[ind] = gaiadist.b_rest
	
	result = result.iloc[result.tmag.values < magnitude_limit]
	no_targets_found_message = ('Either no sources were found in the query region '
										  'or Vizier is unavailable')
	if len(result) == 0:
		print(no_targets_found_message)

	radecs = np.vstack([result['RAJ2000'], result['DEJ2000']]).T
	coords = wcs.all_world2pix(radecs, 0)
	result['row'] = coords[:,1]
	result['col'] = coords[:,0]
	#Jmag = result['Jmag']
	ind = (((coords[:,0] >= -offset) & (coords[:,1] >= -offset)) & 
		   ((coords[:,0] < (shape[1] + offset)) & (coords[:,1] < (shape[2] + offset))))
	result = result.iloc[ind]
	
	return result

def Reformat_df(df):
	new_cols = ['objID', 'RAJ2000', 'DEJ2000', 'e_RAJ2000', 'e_DEJ2000', 'gMeanPSFMag',
			   'gMeanPSFMagErr', 'gKmag', 'e_gKmag', 'rMeanPSFMag', 'rMeanPSFMagErr', 'rKmag', 'e_rKmag',
			   'iMeanPSFMag', 'iMeanPSFMagErr', 'iKmag', 'e_iKmag', 'zMeanPSFMag', 'zMeanPSFMagErr', 'zKmag',
			   'e_zKmag', 'yMeanPSFMag', 'yMeanPSFMagErr', 'yKmag', 'e_yKmag', 'tmag', 'gaiaid',
			   'gaiamag', 'gaiadist', 'gaiadist_u', 'gaiadist_l', 'row', 'col']
	new_df = deepcopy(df)
	new_df.columns = new_cols
	
	return new_df

def external_save_cat(tpf,save_path,maglim):

	tpfFits = fits.open(tpf)

	ra = tpfFits[1].header['RA_OBJ']
	dec = tpfFits[1].header['DEC_OBJ']
	size = eval(tpfFits[1].header['TDIM8'])[0] 

	wcsObj = WCS(tpfFits[2].header)

	gp,gm, source = Get_Gaia_External(ra,dec,size,wcsObj,magnitude_limit=maglim)
	
	gaia = pd.DataFrame(np.array([gp[:,0],gp[:,1],gm,source]).T,columns=['ra','dec','mag','Source'])

	gaia.to_csv(f'{save_path}/local_gaia_cat.csv',index=False)

def external_load_cat(path,maglim):

	gaia = pd.read_csv(path)
	if 'RA_ICRS' in gaia.columns and 'ra' not in gaia.columns:
		gaia = gaia.rename(columns={'RA_ICRS': 'ra', 'DE_ICRS': 'dec'})
	if 'RPmag' in gaia.columns or 'Gmag' in gaia.columns:
		gaia['mag'] = _gaia_to_tess_ab(gaia)
	gaia = gaia[np.isfinite(gaia['mag']) & (gaia['mag'] < maglim)]
	gaia = gaia[['ra','dec','mag']]
	return gaia

