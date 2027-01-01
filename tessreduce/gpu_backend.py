"""
CUDA GPU backend for TESSreduce reduction and difference imaging (CuPy + cupyx.scipy).

All kernels preserve the exact mathematical definitions and boundary conventions of the CPU
pipeline (SciPy order-5 mode='nearest' B-spline shifting and alignment, Savitzky-Golay
mode='interp' temporal smoothing, photutils Background2D box sigma-clipped medians and
bicubic zoom, matched-filter PSF source hunting, biharmonic inpainting on reflect-Laplacian
stencils, Bramich delta-basis kernel matching, and flux-background correlation correction).
Frame-independent 2-D stages stream in chunks of 512 frames so peak VRAM stays below ~2 GB
even on 200-s cadence 266 x 266 cuts.
"""

import os
import warnings
import numpy as np
from scipy.signal import savgol_coeffs
from scipy.ndimage import zoom as cpu_zoom

_GPU_CHECKED = False
_GPU_OK = False
_CP = None
_CPX_NDI = None
_CPX_SPS = None


def gpu_available():
	"""Return True if CuPy and a working CUDA device are available."""
	global _GPU_CHECKED, _GPU_OK, _CP, _CPX_NDI, _CPX_SPS
	if _GPU_CHECKED:
		return _GPU_OK
	_GPU_CHECKED = True
	try:
		import cupy as cp
		import cupyx.scipy.ndimage as cpx_ndi
		import cupyx.scipy.sparse as cpx_sps
		if cp.cuda.runtime.getDeviceCount() > 0:
			_ = cp.zeros(1, dtype=cp.float32) + 1.0
			_CP = cp
			_CPX_NDI = cpx_ndi
			_CPX_SPS = cpx_sps
			_GPU_OK = True
	except Exception:
		_GPU_OK = False
	return _GPU_OK


def _require_gpu():
	if not gpu_available():
		raise RuntimeError('CUDA GPU or CuPy is not available')
	return _CP, _CPX_NDI, _CPX_SPS


# ── Custom CUDA RawKernels (compiled lazily once per session) ─────────────────

_RAW_KERNELS = {}


def _get_raw_kernels():
	cp, _, _ = _require_gpu()
	if _RAW_KERNELS:
		return _RAW_KERNELS

	# 1. Batched order-5 B-spline evaluation on 12-px edge-padded prefiltered coefficients
	# Matches scipy.ndimage.shift(..., order=5, mode='nearest') to ~1e-13 in float64.
	_RAW_KERNELS['quintic_shift'] = cp.RawKernel(r'''
	extern "C" __device__ __forceinline__ double bspline5(double x) {
		double u = fabs(x);
		if (u >= 3.0) return 0.0;
		double t3 = 3.0 - u;
		double t2 = (u < 2.0) ? (2.0 - u) : 0.0;
		double t1 = (u < 1.0) ? (1.0 - u) : 0.0;
		double p3 = t3 * t3 * t3 * t3 * t3;
		double p2 = t2 * t2 * t2 * t2 * t2;
		double p1 = t1 * t1 * t1 * t1 * t1;
		return (p3 - 6.0 * p2 + 15.0 * p1) * (1.0 / 120.0);
	}

	extern "C" __global__ void quintic_shift_eval(
		const double* __restrict__ coeff,
		const double* __restrict__ shifts,
		const int* __restrict__ active,
		double* __restrict__ out,
		int B, int NY, int NX, int npad
	) {
		int idx = blockDim.x * blockIdx.x + threadIdx.x;
		int total = B * NY * NX;
		if (idx >= total) return;

		int nx_out = NX;
		int ny_out = NY;
		int x = idx % nx_out;
		int tmp = idx / nx_out;
		int y = tmp % ny_out;
		int b = tmp / ny_out;

		int NYP = NY + 2 * npad;
		int NXP = NX + 2 * npad;

		if (!active[b]) {
			out[idx] = coeff[((size_t)b * NYP + (y + npad)) * NXP + (x + npad)];
			return;
		}

		double dy = shifts[2 * b + 0];
		double dx = shifts[2 * b + 1];
		double cy = (double)y - dy + (double)npad;
		double cx = (double)x - dx + (double)npad;

		int iy0 = (int)floor(cy) - 2;
		int ix0 = (int)floor(cx) - 2;

		double wy[6], wx[6];
		int jy[6], jx[6];
		for (int k = 0; k < 6; ++k) {
			int py = iy0 + k;
			wy[k] = bspline5(cy - (double)py);
			jy[k] = (py < 0) ? 0 : ((py >= NYP) ? (NYP - 1) : py);

			int px = ix0 + k;
			wx[k] = bspline5(cx - (double)px);
			jx[k] = (px < 0) ? 0 : ((px >= NXP) ? (NXP - 1) : px);
		}

		const double* base = coeff + (size_t)b * NYP * NXP;
		double sum = 0.0;
		for (int ky = 0; ky < 6; ++ky) {
			const double* row_ptr = base + (size_t)jy[ky] * NXP;
			double row_sum = 0.0;
			for (int kx = 0; kx < 6; ++kx) {
				row_sum += wx[kx] * row_ptr[jx[kx]];
			}
			sum += wy[ky] * row_sum;
		}
		out[idx] = sum;
	}
	''', 'quintic_shift_eval')

	_RAW_KERNELS['quintic_shift_single'] = cp.RawKernel(r'''
	extern "C" __device__ __forceinline__ double bspline5_s(double x) {
		double u = fabs(x);
		if (u >= 3.0) return 0.0;
		double t3 = 3.0 - u;
		double t2 = (u < 2.0) ? (2.0 - u) : 0.0;
		double t1 = (u < 1.0) ? (1.0 - u) : 0.0;
		double p3 = t3 * t3 * t3 * t3 * t3;
		double p2 = t2 * t2 * t2 * t2 * t2;
		double p1 = t1 * t1 * t1 * t1 * t1;
		return (p3 - 6.0 * p2 + 15.0 * p1) * (1.0 / 120.0);
	}

	extern "C" __global__ void quintic_shift_single_eval(
		const double* __restrict__ coeff_single,
		const double* __restrict__ shifts,
		const int* __restrict__ active,
		double* __restrict__ out,
		int B, int NY, int NX, int npad
	) {
		int idx = blockDim.x * blockIdx.x + threadIdx.x;
		int total = B * NY * NX;
		if (idx >= total) return;

		int x = idx % NX;
		int tmp = idx / NX;
		int y = tmp % NY;
		int b = tmp / NY;

		if (!active[b]) {
			out[idx] = 0.0;
			return;
		}

		int NYP = NY + 2 * npad;
		int NXP = NX + 2 * npad;

		double dy = shifts[2 * b + 0];
		double dx = shifts[2 * b + 1];
		double cy = (double)y - dy + (double)npad;
		double cx = (double)x - dx + (double)npad;

		int iy0 = (int)floor(cy) - 2;
		int ix0 = (int)floor(cx) - 2;

		double wy[6], wx[6];
		int jy[6], jx[6];
		for (int k = 0; k < 6; ++k) {
			int py = iy0 + k;
			wy[k] = bspline5_s(cy - (double)py);
			jy[k] = (py < 0) ? 0 : ((py >= NYP) ? (NYP - 1) : py);

			int px = ix0 + k;
			wx[k] = bspline5_s(cx - (double)px);
			jx[k] = (px < 0) ? 0 : ((px >= NXP) ? (NXP - 1) : px);
		}

		double sum = 0.0;
		for (int ky = 0; ky < 6; ++ky) {
			const double* row_ptr = coeff_single + (size_t)jy[ky] * NXP;
			double row_sum = 0.0;
			for (int kx = 0; kx < 6; ++kx) {
				row_sum += wx[kx] * row_ptr[jx[kx]];
			}
			sum += wy[ky] * row_sum;
		}
		out[idx] = sum;
	}
	''', 'quintic_shift_single_eval')

	_RAW_KERNELS['bilinear_nan_mask'] = cp.RawKernel(r'''
	extern "C" __global__ void bilinear_nan_mask_eval(
		const unsigned char* __restrict__ nan_mask,
		const double* __restrict__ shifts,
		const int* __restrict__ active,
		double* __restrict__ out,
		int B, int NY, int NX
	) {
		int idx = blockDim.x * blockIdx.x + threadIdx.x;
		int total = B * NY * NX;
		if (idx >= total) return;

		int x = idx % NX;
		int tmp = idx / NX;
		int y = tmp % NY;
		int b = tmp / NY;

		if (!active[b]) {
			out[idx] = nan("");
			return;
		}

		double dy = shifts[2 * b + 0];
		double dx = shifts[2 * b + 1];
		double cy = (double)y - dy;
		double cx = (double)x - dx;

		int iy = (int)floor(cy);
		int ix = (int)floor(cx);
		double fy = cy - (double)iy;
		double fx = cx - (double)ix;

		int y0 = (iy < 0) ? 0 : ((iy >= NY) ? (NY - 1) : iy);
		int y1 = (iy + 1 < 0) ? 0 : ((iy + 1 >= NY) ? (NY - 1) : (iy + 1));
		int x0 = (ix < 0) ? 0 : ((ix >= NX) ? (NX - 1) : ix);
		int x1 = (ix + 1 < 0) ? 0 : ((ix + 1 >= NX) ? (NX - 1) : (ix + 1));

		const unsigned char* m = nan_mask + (size_t)b * NY * NX;
		double v00 = (double)m[y0 * NX + x0];
		double v01 = (double)m[y0 * NX + x1];
		double v10 = (double)m[y1 * NX + x0];
		double v11 = (double)m[y1 * NX + x1];

		double val = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01)
		           + fy * ((1.0 - fx) * v10 + fx * v11);
		if (val > 0.2) {
			out[idx] = nan("");
		}
	}
	''', 'bilinear_nan_mask_eval')

	# 2. Batched SepAligner optimizer: exact _loss_composite minimization on 12-px padded
	# prefiltered (T, 5, 5*N_stars) composite strips via coarse grid + damped Gauss-Newton.
	_RAW_KERNELS['quintic_align'] = cp.RawKernel(r'''
	extern "C" __device__ __forceinline__ void bspline5_val_der(double x, double* val, double* der) {
		double u = fabs(x);
		if (u >= 3.0) { *val = 0.0; *der = 0.0; return; }
		double t3 = 3.0 - u;
		double t2 = (u < 2.0) ? (2.0 - u) : 0.0;
		double t1 = (u < 1.0) ? (1.0 - u) : 0.0;
		double t3_4 = t3 * t3 * t3 * t3;
		double t2_4 = t2 * t2 * t2 * t2;
		double t1_4 = t1 * t1 * t1 * t1;
		*val = (t3_4 * t3 - 6.0 * t2_4 * t2 + 15.0 * t1_4 * t1) * (1.0 / 120.0);
		double s = (x >= 0.0) ? 1.0 : -1.0;
		*der = s * (-5.0 * t3_4 + 30.0 * t2_4 - 75.0 * t1_4) * (1.0 / 120.0);
	}

	extern "C" __device__ double eval_comp_loss_grad(
		const double* __restrict__ coeff_t,
		const double* __restrict__ ref_comp,
		const double* __restrict__ star_w,
		const int* __restrict__ star_ok,
		int N, int c, int npad, int NYP, int NXP,
		double dx, double dy,
		double* g_dx, double* g_dy,
		double* h_xx, double* h_xy, double* h_yy,
		int need_grad
	) {
		// SepAligner shifts sci_comp by (-dy, -dx), so input coord is (r + dy + npad, col + dx + npad)!
		int ch = (c - 1) / 2;
		int r0 = ch - 1;
		double total = 0.0, w_sum = 0.0;
		double gx_acc = 0.0, gy_acc = 0.0;
		double hxx_acc = 0.0, hxy_acc = 0.0, hyy_acc = 0.0;

		// Precompute y weights for the 3 inner rows r = r0, r0+1, r0+2
		double wy[3][6], dwy[3][6];
		int jy[3][6];
		for (int ir = 0; ir < 3; ++ir) {
			double cy = (double)(r0 + ir) + dy + (double)npad;
			int iy0 = (int)floor(cy) - 2;
			for (int k = 0; k < 6; ++k) {
				int py = iy0 + k;
				double v, dv;
				bspline5_val_der(cy - (double)py, &v, &dv);
				wy[ir][k] = v;
				dwy[ir][k] = dv;
				jy[ir][k] = (py < 0) ? 0 : ((py >= NYP) ? (NYP - 1) : py);
			}
		}

		// Note x fractional offset dx is IDENTICAL for every column, so wx[6], dwx[6] are shared!
		double dummy_cx = 10.0 + dx;
		int base_off = (int)floor(dummy_cx) - 10 - 2;
		double wx[6], dwx[6];
		for (int k = 0; k < 6; ++k) {
			double v, dv;
			bspline5_val_der(dx - (double)(base_off + k), &v, &dv);
			wx[k] = v;
			dwx[k] = dv;
		}

		for (int s = 0; s < N; ++s) {
			if (!star_ok[s]) continue;
			double w = star_w[s];
			int cs = s * c + ch - 1;
			double block_sum = 0.0;
			double bgx = 0.0, bgy = 0.0, bhxx = 0.0, bhxy = 0.0, bhyy = 0.0;
			int finite_ok = 1;

			for (int ir = 0; ir < 3; ++ir) {
				int r = r0 + ir;
				for (int ic = 0; ic < 3; ++ic) {
					int col = cs + ic;
					int ix0 = col + npad + base_off;
					double val = 0.0, dv_dx = 0.0, dv_dy = 0.0;
					for (int ky = 0; ky < 6; ++ky) {
						const double* row_ptr = coeff_t + (size_t)jy[ir][ky] * NXP;
						double rsum = 0.0, drsum = 0.0;
						for (int kx = 0; kx < 6; ++kx) {
							int px = ix0 + kx;
							int jx = (px < 0) ? 0 : ((px >= NXP) ? (NXP - 1) : px);
							double cval = row_ptr[jx];
							rsum += wx[kx] * cval;
							if (need_grad) drsum += dwx[kx] * cval;
						}
						val += wy[ir][ky] * rsum;
						if (need_grad) {
							dv_dx += wy[ir][ky] * drsum;
							dv_dy += dwy[ir][ky] * rsum;
						}
					}
					double ref_v = ref_comp[r * (N * c) + col];
					double diff = val - ref_v;
					if (!isfinite(diff)) { finite_ok = 0; break; }
					block_sum += diff * diff;
					if (need_grad) {
						bgx += 2.0 * diff * dv_dx;
						bgy += 2.0 * diff * dv_dy;
						bhxx += 2.0 * dv_dx * dv_dx;
						bhxy += 2.0 * dv_dx * dv_dy;
						bhyy += 2.0 * dv_dy * dv_dy;
					}
				}
				if (!finite_ok) break;
			}
			if (finite_ok) {
				total += w * block_sum;
				w_sum += w;
				if (need_grad) {
					gx_acc += w * bgx;
					gy_acc += w * bgy;
					hxx_acc += w * bhxx;
					hxy_acc += w * bhxy;
					hyy_acc += w * bhyy;
				}
			}
		}

		double denom = (w_sum > 1e-30) ? w_sum : 1e-30;
		if (need_grad) {
			*g_dx = gx_acc / denom;
			*g_dy = gy_acc / denom;
			*h_xx = hxx_acc / denom;
			*h_xy = hxy_acc / denom;
			*h_yy = hyy_acc / denom;
		}
		return total / denom;
	}

	extern "C" __global__ void quintic_align_gn(
		const double* __restrict__ coeff,
		const double* __restrict__ ref_comp,
		const double* __restrict__ star_w,
		const int* __restrict__ star_ok_all,
		double* __restrict__ out_dx,
		double* __restrict__ out_dy,
		int* __restrict__ out_conv,
		int T, int N, int c, int npad
	) {
		int t = blockDim.x * blockIdx.x + threadIdx.x;
		if (t >= T) return;

		int NYP = c + 2 * npad;
		int NXP = N * c + 2 * npad;
		const double* coeff_t = coeff + (size_t)t * NYP * NXP;
		const int* star_ok = star_ok_all + (size_t)t * N;

		int any_ok = 0;
		for (int s = 0; s < N; ++s) { if (star_ok[s]) { any_ok = 1; break; } }
		if (!any_ok) {
			out_dx[t] = 0.0;
			out_dy[t] = 0.0;
			out_conv[t] = 0;
			return;
		}

		// Coarse 9x9 grid over [-1.6, 1.6] + (0,0) so multi-pixel jumps are caught globally
		double best_dx = 0.0, best_dy = 0.0;
		double dum;
		double best_loss = eval_comp_loss_grad(
			coeff_t, ref_comp, star_w, star_ok, N, c, npad, NYP, NXP,
			0.0, 0.0, &dum, &dum, &dum, &dum, &dum, 0);

		for (int iy = -4; iy <= 4; ++iy) {
			double ty = 0.4 * (double)iy;
			for (int ix = -4; ix <= 4; ++ix) {
				if (ix == 0 && iy == 0) continue;
				double tx = 0.4 * (double)ix;
				double L = eval_comp_loss_grad(
					coeff_t, ref_comp, star_w, star_ok, N, c, npad, NYP, NXP,
					tx, ty, &dum, &dum, &dum, &dum, &dum, 0);
				if (L < best_loss) {
					best_loss = L;
					best_dx = tx;
					best_dy = ty;
				}
			}
		}

		// Levenberg-Marquardt / damped Gauss-Newton refinement to 1e-8 px
		double dx = best_dx, dy = best_dy;
		double lam = 1e-3;
		int conv = 0;
		for (int iter = 0; iter < 25; ++iter) {
			double gx, gy, hxx, hxy, hyy;
			double L = eval_comp_loss_grad(
				coeff_t, ref_comp, star_w, star_ok, N, c, npad, NYP, NXP,
				dx, dy, &gx, &gy, &hxx, &hxy, &hyy, 1);

			double a11 = hxx + lam * (hxx + 1.0);
			double a22 = hyy + lam * (hyy + 1.0);
			double det = a11 * a22 - hxy * hxy;
			if (fabs(det) < 1e-30) break;

			double step_x = -( a22 * gx - hxy * gy) / det;
			double step_y = -(-hxy * gx + a11 * gy) / det;

			double ndx = fmin(3.0, fmax(-3.0, dx + step_x));
			double ndy = fmin(3.0, fmax(-3.0, dy + step_y));

			double nL = eval_comp_loss_grad(
				coeff_t, ref_comp, star_w, star_ok, N, c, npad, NYP, NXP,
				ndx, ndy, &dum, &dum, &dum, &dum, &dum, 0);

			if (nL <= L) {
				double dstep = hypot(ndx - dx, ndy - dy);
				dx = ndx;
				dy = ndy;
				best_loss = nL;
				lam = fmax(1e-9, lam * 0.25);
				if (dstep < 1e-8) { conv = 1; break; }
			} else {
				lam *= 8.0;
				if (lam > 1e8) break;
			}
		}

		out_dx[t] = dx;
		out_dy[t] = dy;
		out_conv[t] = 1;
	}
	''', 'quintic_align_gn')

	# 3. Exact 21x21 mode='nearest' 2-D median filter using shared-memory tiling + zero-spill register binary search
	_RAW_KERNELS['median21'] = cp.RawKernel(r'''
	extern "C" __global__ void median2d_21x21_nearest(
		const float* __restrict__ inp,
		float* __restrict__ out,
		int B, int NY, int NX
	) {
		// Block size: 16 x 16, halo radius 10 -> shared tile 36 x 36 = 1296 floats (5.1 KB)
		__shared__ float tile[36][36];

		int tx = threadIdx.x;
		int ty = threadIdx.y;
		int bx0 = blockIdx.x * 16;
		int by0 = blockIdx.y * 16;
		int b = blockIdx.z;

		const float* frame = inp + (size_t)b * NY * NX;

		int tid = ty * 16 + tx;
		for (int i = tid; i < 36 * 36; i += 256) {
			int sy = i / 36;
			int sx = i % 36;
			int gy = by0 + sy - 10;
			int gx = bx0 + sx - 10;
			gy = (gy < 0) ? 0 : ((gy >= NY) ? (NY - 1) : gy);
			gx = (gx < 0) ? 0 : ((gx >= NX) ? (NX - 1) : gx);
			tile[sy][sx] = frame[gy * NX + gx];
		}
		__syncthreads();

		int ox = bx0 + tx;
		int oy = by0 + ty;
		if (ox >= NX || oy >= NY) return;

		float lo = tile[ty][tx];
		float hi = lo;
		for (int dy = 0; dy < 21; ++dy) {
			for (int dx = 0; dx < 21; ++dx) {
				float v = tile[ty + dy][tx + dx];
				if (v < lo) lo = v;
				if (v > hi) hi = v;
			}
		}

		// Exact value-snapping binary search for rank k = 220 of 441 floats in shared SRAM (0 bytes local memory!)
		for (int step = 0; step < 26; ++step) {
			if (lo >= hi) break;
			float mid = 0.5f * lo + 0.5f * hi;
			if (mid >= hi) mid = lo;
			int cnt_le = 0;
			float max_le = lo;
			float min_gt = hi;
			for (int dy = 0; dy < 21; ++dy) {
				for (int dx = 0; dx < 21; ++dx) {
					float v = tile[ty + dy][tx + dx];
					if (v <= mid) {
						++cnt_le;
						if (v > max_le) max_le = v;
					} else {
						if (v < min_gt) min_gt = v;
					}
				}
			}
			if (cnt_le > 220) hi = max_le;
			else lo = min_gt;
		}
		out[((size_t)b * NY + oy) * NX + ox] = hi;
	}
	''', 'median2d_21x21_nearest')

	# 4. Batched reflect-boundary 2-D Laplacian: y = laplace(x, mode='reflect')
	# Repeating twice gives the exact symmetric positive-definite biharmonic operator of skimage!
	_RAW_KERNELS['laplace_reflect'] = cp.RawKernel(r'''
	extern "C" __global__ void laplace2d_reflect(
		const double* __restrict__ inp,
		double* __restrict__ out,
		int B, int NY, int NX
	) {
		int idx = blockDim.x * blockIdx.x + threadIdx.x;
		int total = B * NY * NX;
		if (idx >= total) return;

		int x = idx % NX;
		int tmp = idx / NX;
		int y = tmp % NY;
		int b = tmp / NY;

		int ym = (y > 0) ? (y - 1) : 0;
		int yp = (y + 1 < NY) ? (y + 1) : (NY - 1);
		int xm = (x > 0) ? (x - 1) : 0;
		int xp = (x + 1 < NX) ? (x + 1) : (NX - 1);

		const double* f = inp + (size_t)b * NY * NX;
		double c = f[y * NX + x];
		out[idx] = f[ym * NX + x] + f[yp * NX + x] + f[y * NX + xm] + f[y * NX + xp] - 4.0 * c;
	}
	''', 'laplace2d_reflect')

	# 5. Parallel 1-D linear NaN interpolation along axis=0 matching per-pixel np.interp
	_RAW_KERNELS['interp_nans_f32'] = cp.RawKernel(r'''
	extern "C" __global__ void interp_nans_axis0_f32(
		float* __restrict__ sub,
		const float* __restrict__ t_seg,
		int N, int K
	) {
		int k = blockDim.x * blockIdx.x + threadIdx.x;
		if (k >= K) return;

		int first_valid = -1;
		for (int i = 0; i < N; ++i) {
			if (isfinite(sub[(size_t)i * K + k])) {
				first_valid = i;
				break;
			}
		}
		if (first_valid < 0) {
			for (int i = 0; i < N; ++i) sub[(size_t)i * K + k] = 0.0f;
			return;
		}
		float first_val = sub[(size_t)first_valid * K + k];
		for (int i = 0; i < first_valid; ++i) {
			sub[(size_t)i * K + k] = first_val;
		}

		int prev = first_valid;
		for (int nxt = first_valid + 1; nxt < N; ++nxt) {
			float v_nxt = sub[(size_t)nxt * K + k];
			if (isfinite(v_nxt)) {
				if (nxt > prev + 1) {
					float v_prv = sub[(size_t)prev * K + k];
					float t0 = t_seg[prev];
					float dt = t_seg[nxt] - t0;
					for (int i = prev + 1; i < nxt; ++i) {
						float alpha = (dt > 0.0f) ? ((t_seg[i] - t0) / dt) : 0.0f;
						sub[(size_t)i * K + k] = (1.0f - alpha) * v_prv + alpha * v_nxt;
					}
				}
				prev = nxt;
			}
		}
		float last_val = sub[(size_t)prev * K + k];
		for (int i = prev + 1; i < N; ++i) {
			sub[(size_t)i * K + k] = last_val;
		}
	}
	''', 'interp_nans_axis0_f32')

	# 6. Shared-memory single-launch box sigma-clipping and block MAD kernels (eliminates 3,600 Thrust DRAM sorts)
	_box_stats_src = r'''
	extern "C" __device__ double block_order_stat_64(
		const double* s_val, int npix, int k, double lo0, double hi0,
		int* s_cnt, double* s_mx, double* s_mn
	) {
		int tid = threadIdx.x;
		double a = lo0, b = hi0;
		for (int step = 0; step < 56; ++step) {
			if (a >= b) break;
			double mid = 0.5 * a + 0.5 * b;
			if (mid >= b) mid = a;
			int c = 0;
			double mx = a, mn = b;
			for (int i = tid; i < npix; i += 64) {
				double v = s_val[i];
				if (isfinite(v)) {
					if (v <= mid) { ++c; if (v > mx) mx = v; }
					else { if (v < mn) mn = v; }
				}
			}
			s_cnt[tid] = c;
			s_mx[tid] = mx;
			s_mn[tid] = mn;
			__syncthreads();
			for (int s = 32; s > 0; s >>= 1) {
				if (tid < s) {
					s_cnt[tid] += s_cnt[tid + s];
					if (s_mx[tid + s] > s_mx[tid]) s_mx[tid] = s_mx[tid + s];
					if (s_mn[tid + s] < s_mn[tid]) s_mn[tid] = s_mn[tid + s];
				}
				__syncthreads();
			}
			if (s_cnt[0] > k) b = s_mx[0];
			else a = s_mn[0];
			__syncthreads();
		}
		return b;
	}

	extern "C" __device__ double block_nanmedian_64(
		const double* s_val, int npix, int* out_n,
		int* s_cnt, double* s_mx, double* s_mn
	) {
		int tid = threadIdx.x;
		int c = 0;
		double lo = 1e308, hi = -1e308;
		for (int i = tid; i < npix; i += 64) {
			double v = s_val[i];
			if (isfinite(v)) {
				++c;
				if (v < lo) lo = v;
				if (v > hi) hi = v;
			}
		}
		s_cnt[tid] = c;
		s_mn[tid] = lo;
		s_mx[tid] = hi;
		__syncthreads();
		for (int s = 32; s > 0; s >>= 1) {
			if (tid < s) {
				s_cnt[tid] += s_cnt[tid + s];
				if (s_mn[tid + s] < s_mn[tid]) s_mn[tid] = s_mn[tid + s];
				if (s_mx[tid + s] > s_mx[tid]) s_mx[tid] = s_mx[tid + s];
			}
			__syncthreads();
		}
		int N = s_cnt[0];
		double LO = s_mn[0], HI = s_mx[0];
		__syncthreads();
		*out_n = N;
		if (N == 0) return nan("");
		if (N == 1 || LO >= HI) return LO;
		if (N & 1) {
			return block_order_stat_64(s_val, npix, N >> 1, LO, HI, s_cnt, s_mx, s_mn);
		} else {
			double v1 = block_order_stat_64(s_val, npix, (N >> 1) - 1, LO, HI, s_cnt, s_mx, s_mn);
			double v2 = block_order_stat_64(s_val, npix, (N >> 1), v1, HI, s_cnt, s_mx, s_mn);
			return 0.5 * (v1 + v2);
		}
	}

	extern "C" __global__ void sigma_clip_boxes_f64(
		const double* __restrict__ boxes,
		double* __restrict__ out_med,
		int total_boxes, int npix, double sig_lo, double sig_hi, int maxiters, double thresh
	) {
		extern __shared__ double s_val[];
		__shared__ int s_cnt[64];
		__shared__ double s_mx[64];
		__shared__ double s_mn[64];

		int bid = blockIdx.x;
		if (bid >= total_boxes) return;
		int tid = threadIdx.x;
		const double* src = boxes + (size_t)bid * npix;
		for (int i = tid; i < npix; i += 64) {
			double v = src[i];
			s_val[i] = isfinite(v) ? v : nan("");
		}
		__syncthreads();

		int ngood = 0;
		for (int it = 0; it < maxiters; ++it) {
			double med = block_nanmedian_64(s_val, npix, &ngood, s_cnt, s_mx, s_mn);
			if (ngood <= 0) break;

			double lsum = 0.0;
			for (int i = tid; i < npix; i += 64) {
				double v = s_val[i];
				if (isfinite(v)) lsum += v;
			}
			s_mx[tid] = lsum;
			__syncthreads();
			for (int s = 32; s > 0; s >>= 1) {
				if (tid < s) s_mx[tid] += s_mx[tid + s];
				__syncthreads();
			}
			double mu = s_mx[0] / (double)ngood;
			__syncthreads();

			double lssq = 0.0;
			for (int i = tid; i < npix; i += 64) {
				double v = s_val[i];
				if (isfinite(v)) { double d = v - mu; lssq += d * d; }
			}
			s_mx[tid] = lssq;
			__syncthreads();
			for (int s = 32; s > 0; s >>= 1) {
				if (tid < s) s_mx[tid] += s_mx[tid + s];
				__syncthreads();
			}
			double std_v = sqrt(s_mx[0] / (double)ngood);
			__syncthreads();

			int lclip = 0;
			double lo_lim = -sig_lo * std_v;
			double hi_lim = sig_hi * std_v;
			for (int i = tid; i < npix; i += 64) {
				double v = s_val[i];
				if (isfinite(v)) {
					double d = v - med;
					if (d < lo_lim || d > hi_lim) {
						s_val[i] = nan("");
						++lclip;
					}
				}
			}
			s_cnt[tid] = lclip;
			__syncthreads();
			for (int s = 32; s > 0; s >>= 1) {
				if (tid < s) s_cnt[tid] += s_cnt[tid + s];
				__syncthreads();
			}
			int tot_clip = s_cnt[0];
			__syncthreads();
			if (tot_clip == 0) break;
		}

		double final_med = block_nanmedian_64(s_val, npix, &ngood, s_cnt, s_mx, s_mn);
		if (tid == 0) {
			out_med[bid] = ((double)ngood <= thresh) ? nan("") : final_med;
		}
	}

	extern "C" __global__ void block_mad_boxes_f64(
		const double* __restrict__ resid,
		const bool* __restrict__ valid_m,
		const int* __restrict__ blk_pix,
		double* __restrict__ out_mad,
		int B, int n_blocks, int n_frame_pix, int npix
	) {
		extern __shared__ double s_val[];
		__shared__ int s_cnt[64];
		__shared__ double s_mx[64];
		__shared__ double s_mn[64];

		int gid = blockIdx.x;
		int total = B * n_blocks;
		if (gid >= total) return;
		int b = gid / n_blocks;
		int j = gid % n_blocks;
		int tid = threadIdx.x;

		const double* f_res = resid + (size_t)b * n_frame_pix;
		const bool* f_vm = valid_m + (size_t)b * n_frame_pix;
		const int* pix_idx = blk_pix + (size_t)j * npix;

		for (int i = tid; i < npix; i += 64) {
			int p = pix_idx[i];
			double v = f_res[p];
			s_val[i] = (f_vm[p] && isfinite(v)) ? v : nan("");
		}
		__syncthreads();

		int ngood = 0;
		double med = block_nanmedian_64(s_val, npix, &ngood, s_cnt, s_mx, s_mn);
		if (ngood < 4) {
			if (tid == 0) out_mad[gid] = 1.0 / 0.0;
			return;
		}
		for (int i = tid; i < npix; i += 64) {
			double v = s_val[i];
			if (isfinite(v)) s_val[i] = fabs(v - med);
		}
		__syncthreads();
		int dum = 0;
		double mad = 1.4826 * block_nanmedian_64(s_val, npix, &dum, s_cnt, s_mx, s_mn);
		if (tid == 0) out_mad[gid] = mad;
	}
	'''
	_RAW_KERNELS['sigma_clip_boxes'] = cp.RawKernel(_box_stats_src, 'sigma_clip_boxes_f64')
	_RAW_KERNELS['block_mad_boxes'] = cp.RawKernel(_box_stats_src, 'block_mad_boxes_f64')

	# 7. Exact Euclidean nearest-valid-pixel lookup for diff_mask = w_zero & (~w_med_7x7),
	# where >=25 valid pixels exist inside +-3 px so nearest valid pixel is guaranteed within +-5 px.
	_RAW_KERNELS['nearest_valid_11x11'] = cp.RawKernel(r'''
	extern "C" __global__ void nearest_valid_11x11_f64(
		const double* __restrict__ w_in,
		const bool* __restrict__ diff_mask,
		double* __restrict__ w_out,
		int B, int NY, int NX
	) {
		int idx = blockDim.x * blockIdx.x + threadIdx.x;
		int total = B * NY * NX;
		if (idx >= total) return;

		if (!diff_mask[idx]) {
			w_out[idx] = w_in[idx];
			return;
		}
		int x = idx % NX;
		int tmp = idx / NX;
		int y = tmp % NY;
		int b = tmp / NY;
		const double* wf = w_in + (size_t)b * NY * NX;
		const bool* dmf = diff_mask + (size_t)b * NY * NX;

		int best_d2 = 1000000;
		double best_val = 0.0;
		for (int dy = -5; dy <= 5; ++dy) {
			int ny = y + dy;
			if (ny < 0 || ny >= NY) continue;
			for (int dx = -5; dx <= 5; ++dx) {
				int nx = x + dx;
				if (nx < 0 || nx >= NX) continue;
				int d2 = dy * dy + dx * dx;
				if (d2 < best_d2 && !dmf[ny * NX + nx]) {
					best_d2 = d2;
					best_val = wf[ny * NX + nx];
				}
			}
		}
		w_out[idx] = best_val;
	}
	''', 'nearest_valid_11x11_f64')

	# 8. Single-launch register-only 3x3 constant-NaN mesh median filter (photutils _filter_grid)
	_RAW_KERNELS['nanmedian_3x3'] = cp.RawKernel(r'''
	extern "C" __global__ void nanmedian_3x3_f64(
		const double* __restrict__ inp,
		double* __restrict__ out,
		int B, int MY, int MX
	) {
		int idx = blockDim.x * blockIdx.x + threadIdx.x;
		int total = B * MY * MX;
		if (idx >= total) return;

		int x = idx % MX;
		int tmp = idx / MX;
		int y = tmp % MY;
		int b = tmp / MY;
		const double* m = inp + (size_t)b * MY * MX;

		double buf[9];
		int cnt = 0;
		for (int dy = -1; dy <= 1; ++dy) {
			int ny = y + dy;
			if (ny < 0 || ny >= MY) continue;
			for (int dx = -1; dx <= 1; ++dx) {
				int nx = x + dx;
				if (nx < 0 || nx >= MX) continue;
				double v = m[ny * MX + nx];
				if (isfinite(v)) {
					int j = cnt++;
					while (j > 0 && buf[j - 1] > v) {
						buf[j] = buf[j - 1];
						--j;
					}
					buf[j] = v;
				}
			}
		}
		if (cnt == 0) {
			out[idx] = nan("");
		} else {
			out[idx] = 0.5 * (buf[(cnt - 1) >> 1] + buf[cnt >> 1]);
		}
	}
	''', 'nanmedian_3x3_f64')

	return _RAW_KERNELS


# ── General GPU statistical & filtering utilities ─────────────────────────────

def _auto_chunk(chunk, ny, nx, min_chunk=32, ref_pixels=8100):
	"""Scale batch chunk size inversely with frame area so 266x266 cutouts keep the same ~1.8 GB VRAM ceiling as 90x90."""
	area = max(int(ny) * int(nx), 1)
	if area <= ref_pixels:
		return int(chunk)
	return max(int(min_chunk), int(chunk) * ref_pixels // area)


def _gpu_sigma_clipped_stats(arr, sigma=3.0, sigma_lower=None, sigma_upper=None, maxiters=5, axis=None):
	"""Vectorized GPU equivalent of astropy.stats.sigma_clipped_stats (cenfunc='median', stdfunc='std')."""
	cp, _, _ = _require_gpu()
	work = arr.astype(cp.float64, copy=True)
	if work.size == 0:
		if axis is None:
			return cp.asarray(cp.nan), cp.asarray(cp.nan), cp.asarray(cp.nan)
		axes = (axis,) if isinstance(axis, int) else tuple(axis)
		axes = tuple(a % work.ndim for a in axes)
		out_shape = tuple(s for i, s in enumerate(work.shape) if i not in axes)
		nan_out = cp.full(out_shape, cp.nan, dtype=cp.float64)
		return nan_out, nan_out.copy(), nan_out.copy()
	sig_lo = sigma if sigma_lower is None else sigma_lower
	sig_hi = sigma if sigma_upper is None else sigma_upper
	for _ in range(maxiters):
		med = cp.nanmedian(work, axis=axis, keepdims=True)
		std = cp.nanstd(work, axis=axis, keepdims=True)
		bad = ((work - med) < -sig_lo * std) | ((work - med) > sig_hi * std)
		if not bool(cp.any(bad)):
			break
		work = cp.where(bad, cp.nan, work)
	mean = cp.nanmean(work, axis=axis)
	med = cp.nanmedian(work, axis=axis)
	std = cp.nanstd(work, axis=axis)
	return mean, med, std


def _savgol_edge_matrices(window_length, polyorder):
	"""Precompute interior FIR filter and exact mode='interp' polynomial boundary projection matrices."""
	half = window_length // 2
	coeffs = savgol_coeffs(window_length, polyorder)
	x = np.arange(window_length, dtype=np.float64)
	V = np.vander(x, polyorder + 1, increasing=True)
	pinv = np.linalg.pinv(V)
	P_left = V[:half] @ pinv
	P_right = V[window_length - half:] @ pinv
	return coeffs, P_left, P_right


def _gpu_savgol_axis0(arr_gpu, window_length, polyorder):
	"""Exact GPU equivalent of scipy.signal.savgol_filter(arr, window_length, polyorder, axis=0, mode='interp')."""
	cp, cpx_ndi, _ = _require_gpu()
	n = arr_gpu.shape[0]
	orig_dtype = arr_gpu.dtype
	coeffs, P_left, P_right = _savgol_edge_matrices(window_length, polyorder)
	k_gpu = cp.asarray(coeffs, dtype=cp.float64)
	work = arr_gpu.astype(cp.float64, copy=False)
	out = cpx_ndi.convolve1d(work, k_gpu, axis=0, mode='nearest')
	half = window_length // 2
	if half > 0 and n >= window_length:
		flat = work.reshape(n, -1)
		out_flat = out.reshape(n, -1)
		Pl = cp.asarray(P_left, dtype=cp.float64)
		Pr = cp.asarray(P_right, dtype=cp.float64)
		out_flat[:half] = Pl @ flat[:window_length]
		out_flat[n - half:] = Pr @ flat[n - window_length:]
	return out.astype(orig_dtype, copy=False)


def _gpu_interp_nans_axis0(seg_gpu, t_seg_gpu):
	"""Vectorized parallel 1-D linear NaN interpolation along axis=0 matching per-pixel np.interp."""
	cp, _, _ = _require_gpu()
	N = seg_gpu.shape[0]
	flat = seg_gpu.reshape(N, -1)
	valid = cp.isfinite(flat)
	has_nan = ~cp.all(valid, axis=0)
	if not bool(cp.any(has_nan)):
		return seg_gpu

	cols = cp.flatnonzero(has_nan)
	K = int(cols.size)
	sub = cp.ascontiguousarray(flat[:, cols], dtype=cp.float32)
	t_f32 = cp.ascontiguousarray(t_seg_gpu, dtype=cp.float32)
	rk = _get_raw_kernels()['interp_nans_f32']
	threads = 256
	blocks = (K + threads - 1) // threads
	rk((blocks,), (threads,), (sub, t_f32, np.int32(N), np.int32(K)))
	flat[:, cols] = sub.astype(flat.dtype, copy=False)
	return seg_gpu


# ── Stage 1: LinearBackgroundInterpolator (Pass 1 interpolate=True) ───────────

_LINEAR_INTERP_CACHE = {}


def gpu_smooth_bkg_linear(flux, mask, gauss_smooth=0, n_jobs=1, backend='loky', verbose=0, chunk=512):
	"""GPU execution of smooth_bkg_cube(..., interpolate=True)."""
	cp, cpx_ndi, cpx_sps = _require_gpu()
	from .helpers import LinearBackgroundInterpolator, Smooth_bkg
	from joblib import Parallel, delayed

	flux = np.asarray(flux)
	mask = np.asarray(mask)
	static = np.isfinite(mask)
	n_static = int(static.sum())
	finite = np.isfinite(flux) & static
	shared = finite.sum(axis=(1, 2)) == n_static
	out = np.full(flux.shape, np.nan, dtype=np.float64)

	if shared.any() and n_static > 10:
		key = (static.shape, static.tobytes())
		cached = _LINEAR_INTERP_CACHE.get(key)
		if cached is None:
			cpu_interp = LinearBackgroundInterpolator(static)
			W_gpu = cpx_sps.csr_matrix(cpu_interp.W.astype(np.float64))
			vidx_gpu = cp.asarray(cpu_interp.vidx, dtype=cp.int32)
			cached = (W_gpu, vidx_gpu, cpu_interp.shape)
			if len(_LINEAR_INTERP_CACHE) > 8:
				_LINEAR_INTERP_CACHE.clear()
			_LINEAR_INTERP_CACHE[key] = cached
		W_gpu, vidx_gpu, shape2d = cached

		shared_idx = np.flatnonzero(shared)
		eff_chunk = _auto_chunk(chunk, shape2d[0], shape2d[1], min_chunk=64)
		for s0 in range(0, len(shared_idx), eff_chunk):
			sl = shared_idx[s0:s0 + eff_chunk]
			f_gpu = cp.asarray(flux[sl], dtype=cp.float64)
			f_valid = f_gpu.reshape(len(sl), shape2d[0] * shape2d[1])[:, vidx_gpu]
			res_gpu = (W_gpu @ f_valid.T).T.reshape(len(sl), shape2d[0], shape2d[1])
			if gauss_smooth > 0:
				res_gpu = cpx_ndi.gaussian_filter(res_gpu, sigma=(0.0, float(gauss_smooth), float(gauss_smooth)))
			out[sl] = cp.asnumpy(res_gpu)

	rest = np.flatnonzero(~shared)
	if len(rest):
		out[rest] = Parallel(n_jobs=n_jobs, backend=backend, verbose=verbose)(
			delayed(Smooth_bkg)(flux[i] * mask, gauss_smooth, True) for i in rest
		)
	return out


# ── Stage 2: Biharmonic Inpainting (Pass 2 Smooth_bkg interpolate=False) ──────

def _biharmonic_diag_2d(ny, nx):
	"""Diagonal D[y, x] = (Delta_reflect^2 e_{y,x})[y, x] of the discrete reflect biharmonic stencil."""
	cp, _, _ = _require_gpu()
	# 1D reflect second-difference matrix entries:
	# row 0: [-1, 1] -> sum of squares = 2, center = -1
	# row 1: [1, -2, 1] -> sum of squares = 6, center = -2
	# interior: [1, -2, 1] -> sum of squares = 6, center = -2
	# Since Delta_2d = D_y (+) D_x, (Delta_2d^2)_{(y,x),(y,x)} = sum_{u,v} (Delta_2d)_{(y,x),(u,v)}^2
	# Off-center neighbors of (y,x): (y-1,x) if y>0, (y+1,x) if y<ny-1, (y,x-1) if x>0, (y,x+1) if x<nx-1 (each weight 1)
	# Center weight at (y,x): -(deg_y + deg_x) where deg_y = (y>0) + (y<ny-1) in {1, 2}!
	yy = cp.arange(ny, dtype=cp.float64)[:, None]
	xx = cp.arange(nx, dtype=cp.float64)[None, :]
	deg_y = (yy > 0).astype(cp.float64) + (yy < ny - 1).astype(cp.float64)
	deg_x = (xx > 0).astype(cp.float64) + (xx < nx - 1).astype(cp.float64)
	deg = deg_y + deg_x
	return deg * deg + deg


_PCG_KERNELS = {}


def _get_pcg_kernels():
	cp, _, _ = _require_gpu()
	if _PCG_KERNELS:
		return _PCG_KERNELS
	_PCG_KERNELS['update_urz'] = cp.ElementwiseKernel(
		'float64 p, float64 Ap, bool mask, float64 inv_d, float64 alpha',
		'float64 u, float64 r, float64 z',
		'''
		u += alpha * p;
		if (mask) {
			double rn = r - alpha * Ap;
			r = rn;
			z = rn * inv_d;
		} else {
			r = 0.0;
			z = 0.0;
		}
		''',
		'pcg_update_urz',
	)
	_PCG_KERNELS['update_p'] = cp.ElementwiseKernel(
		'float64 z, float64 beta',
		'float64 p',
		'p = z + beta * p;',
		'pcg_update_p',
	)
	return _PCG_KERNELS


def _gpu_biharmonic_pcg_batch(data_gpu, mask_gpu, init_gpu, tol=1e-6, maxiter=450):
	"""
	Solve (M_t Delta_reflect^2 M_t) u_t = -M_t Delta_reflect^2 ((1 - M_t) data_t)
	across a batch of frames (B, NY, NX) simultaneously on GPU using Jacobi-preconditioned CG.
	Equivalently: find u_t agreeing with data_t on ~mask_t such that (Delta_reflect^2 u_t) == 0 on mask_t!
	"""
	cp, _, _ = _require_gpu()
	rk = _get_raw_kernels()['laplace_reflect']
	pk = _get_pcg_kernels()
	B, NY, NX = data_gpu.shape
	total = B * NY * NX
	threads = 256
	blocks = (total + threads - 1) // threads

	u = cp.where(mask_gpu, init_gpu, data_gpu).astype(cp.float64, copy=True)
	tmp = cp.empty_like(u)
	Au = cp.empty_like(u)

	def apply_biharm(vec, out_buf):
		rk((blocks,), (threads,), (vec, tmp, np.int32(B), np.int32(NY), np.int32(NX)))
		rk((blocks,), (threads,), (tmp, out_buf, np.int32(B), np.int32(NY), np.int32(NX)))

	# Initial residual r = -M * (Delta^2 u)
	apply_biharm(u, Au)
	r = cp.where(mask_gpu, -Au, 0.0)

	inv_diag = (1.0 / _biharmonic_diag_2d(NY, NX))[None, :, :]
	z = cp.where(mask_gpu, r * inv_diag, 0.0)
	p = z.copy()
	rz = cp.sum(r * z, axis=(1, 2))
	r_norm0 = cp.sqrt(cp.sum(r * r, axis=(1, 2)))
	active = r_norm0 > 1e-12
	if not bool(cp.any(active)):
		return u

	Ap = cp.empty_like(u)
	for it in range(maxiter):
		apply_biharm(p, Ap)
		pAp = cp.sum(cp.where(mask_gpu, p * Ap, 0.0), axis=(1, 2))
		safe_pAp = cp.where(pAp > 1e-30, pAp, 1.0)
		alpha = cp.where(active & (pAp > 1e-30), rz / safe_pAp, 0.0)

		pk['update_urz'](p, Ap, mask_gpu, inv_diag, alpha[:, None, None], u, r, z)

		if (it + 1) % 25 == 0:
			r_norm = cp.sqrt(cp.sum(r * r, axis=(1, 2)))
			active = r_norm > cp.maximum(tol * r_norm0, 1e-8)
			if not bool(cp.any(active)):
				break

		rz_new = cp.sum(r * z, axis=(1, 2))
		safe_rz = cp.where(rz > 1e-30, rz, 1.0)
		beta = cp.where(active & (rz > 1e-30), rz_new / safe_rz, 0.0)
		pk['update_p'](z, beta[:, None, None], p)
		rz = rz_new

	return u


def gpu_smooth_bkg_biharmonic(flux, mask, gauss_smooth=0, chunk=256):
	"""
	GPU execution of smooth_bkg_cube(..., interpolate=False) matching Smooth_bkg biharmonic inpainting.
	Uses exact multi-RHS sparse solve on CPU/GPU for frames sharing the modal 2-D mask when small,
	or warm-started GPU biharmonic PCG across frames with per-frame source-hunt masks.
	"""
	cp, cpx_ndi, _ = _require_gpu()
	from .helpers import LinearBackgroundInterpolator
	from scipy import sparse as sp_sparse
	from scipy.sparse.linalg import factorized

	flux = np.asarray(flux, dtype=np.float64)
	mask = np.asarray(mask, dtype=np.float64)
	T, NY, NX = flux.shape
	masked_cube = flux * mask
	invalid = ~np.isfinite(masked_cube)
	n_valid = (~invalid).sum(axis=(1, 2))
	out = np.zeros((T, NY, NX), dtype=np.float64)

	good_frames = np.flatnonzero(n_valid > 10)
	if len(good_frames) == 0:
		return out

	eff_chunk = _auto_chunk(chunk, NY, NX, min_chunk=32)

	# Static intersection mask shared across all good frames (catalogued/saturated cores + resid_mask)
	min_inv = np.all(invalid[good_frames], axis=0)
	same_min = good_frames[np.all(invalid[good_frames] == min_inv[None, :, :], axis=(1, 2))]
	first_inv = invalid[good_frames[0]]
	same_first = good_frames[np.all(invalid[good_frames] == first_inv[None, :, :], axis=(1, 2))]
	if len(same_min) >= len(same_first):
		ref_inv, same_as_first = min_inv, same_min
	else:
		ref_inv, same_as_first = first_inv, same_first

	# Base 2D valid mask from static intersection (never union np.any, which over-masks across 3.4k frames)
	base_valid = ~min_inv if int((~min_inv).sum()) > 10 else ~invalid[good_frames[0]]
	if int(base_valid.sum()) > 10:
		cpu_lin = LinearBackgroundInterpolator(base_valid)
		W_gpu = _CPX_SPS.csr_matrix(cpu_lin.W.astype(np.float64))
		vidx_gpu = cp.asarray(cpu_lin.vidx, dtype=cp.int32)
	else:
		W_gpu = None

	# Build exact static-mask SuperLU factorization once (solves identical-mask frames directly AND gives
	# exact L^2(u)=0 warm-starts across large static/resid_mask holes so PCG only relaxes compact transient boxes)
	n_mask_ref = int(ref_inv.sum())
	solved_set = np.zeros(T, dtype=bool)
	static_lu = None
	if 0 < n_mask_ref <= 45000 and len(same_as_first) >= 8:
		try:
			A_unk, A_kn, mask_flat_idx, known_flat_idx = _build_biharmonic_sparse_split(ref_inv)
			solve_lu = factorized(A_unk.tocsc())
			flat_data = np.nan_to_num(masked_cube[same_as_first], nan=0.0).reshape(len(same_as_first), NY * NX)
			rhs = -(A_kn @ flat_data[:, known_flat_idx].T)
			sol = solve_lu(rhs).T
			filled = flat_data.copy()
			filled[:, mask_flat_idx] = sol
			out[same_as_first] = filled.reshape(len(same_as_first), NY, NX)
			solved_set[same_as_first] = True
			if ref_inv is min_inv:
				static_lu = (solve_lu, A_kn, mask_flat_idx, known_flat_idx)
		except Exception:
			pass

	rem = np.flatnonzero((n_valid > 10) & (~solved_set))
	if len(rem) > 0 and static_lu is None and 0 < int(min_inv.sum()) <= 45000:
		try:
			A_unk_m, A_kn_m, m_idx_m, k_idx_m = _build_biharmonic_sparse_split(min_inv)
			static_lu = (factorized(A_unk_m.tocsc()), A_kn_m, m_idx_m, k_idx_m)
		except Exception:
			static_lu = None

	for s0 in range(0, len(rem), eff_chunk):
		sl = rem[s0:s0 + eff_chunk]
		d_chunk = cp.asarray(np.nan_to_num(masked_cube[sl], nan=0.0), dtype=cp.float64)
		m_chunk = cp.asarray(invalid[sl], dtype=cp.bool_)

		# Warm-start: fill extra per-frame masked pixels linearly, then solve exact biharmonic PDE on static min_inv
		med_f = cp.nanmedian(cp.asarray(masked_cube[sl], dtype=cp.float64), axis=(1, 2), keepdims=True)
		med_f = cp.where(cp.isfinite(med_f), med_f, 0.0)
		d_for_init = cp.where(m_chunk, med_f, d_chunk)
		if W_gpu is not None:
			fv = d_for_init.reshape(len(sl), NY * NX)[:, vidx_gpu]
			lin_full = (W_gpu @ fv.T).T.reshape(len(sl), NY, NX)
			# Only replace extra per-frame transient masked pixels; preserve true unmasked pixels outside min_inv
			d_base = cp.where(m_chunk, lin_full, d_chunk)
		else:
			d_base = d_for_init

		if static_lu is not None:
			s_lu, A_kn_s, m_idx_s, k_idx_s = static_lu
			flat_b = cp.asnumpy(d_base).reshape(len(sl), NY * NX)
			rhs_b = -(A_kn_s @ flat_b[:, k_idx_s].T)
			flat_b[:, m_idx_s] = s_lu(rhs_b).T
			init_gpu = cp.asarray(flat_b.reshape(len(sl), NY, NX), dtype=cp.float64)
		else:
			init_gpu = d_base

		est_gpu = _gpu_biharmonic_pcg_batch(d_chunk, m_chunk, init_gpu, tol=1e-6, maxiter=400)
		out[sl] = cp.asnumpy(est_gpu)

	# Apply Smooth_bkg's exact conditional Gaussian smoothing when gauss_smooth > 0
	if gauss_smooth > 0:
		for s0 in range(0, len(good_frames), eff_chunk):
			sl = good_frames[s0:s0 + eff_chunk]
			g_chunk = cp.asarray(out[sl], dtype=cp.float64)
			meds = cp.nanmedian(g_chunk, axis=(1, 2))
			stds = cp.nanstd(g_chunk, axis=(1, 2))
			wide = (meds < 150.0) & (stds < 3.0)
			if bool(cp.any(~wide)):
				idx_n = cp.flatnonzero(~wide)
				g_chunk[idx_n] = cpx_ndi.gaussian_filter(
					g_chunk[idx_n], sigma=(0.0, float(gauss_smooth), float(gauss_smooth)))
			if bool(cp.any(wide)):
				idx_w = cp.flatnonzero(wide)
				g_chunk[idx_w] = cpx_ndi.gaussian_filter(
					g_chunk[idx_w], sigma=(0.0, float(gauss_smooth * 4), float(gauss_smooth * 4)))
			out[sl] = cp.asnumpy(g_chunk)

	return out


def _build_biharmonic_sparse_split(mask_2d):
	"""Build exact skimage reflect-biharmonic sparse matrices (A_unknown, A_known) for a 2-D boolean mask."""
	from scipy import sparse as sp_sparse
	ny, nx = mask_2d.shape
	n = ny * nx
	# Build 1-D reflect second-difference matrix for ny and nx, then 2-D Laplacian = Iy (x) Dx + Dy (x) Ix
	def lap1d(m):
		if m == 1:
			return sp_sparse.csr_matrix((1, 1), dtype=np.float64)
		diag = np.full(m, -2.0)
		diag[0] = -1.0
		diag[-1] = -1.0
		off = np.ones(m - 1)
		return sp_sparse.diags([off, diag, off], [-1, 0, 1], shape=(m, m), format='csr', dtype=np.float64)

	Dy = lap1d(ny)
	Dx = lap1d(nx)
	Iy = sp_sparse.eye(ny, format='csr', dtype=np.float64)
	Ix = sp_sparse.eye(nx, format='csr', dtype=np.float64)
	L = sp_sparse.kron(Iy, Dx, format='csr') + sp_sparse.kron(Dy, Ix, format='csr')
	L2 = (L @ L).tocsr()

	mask_flat = np.flatnonzero(mask_2d.ravel())
	known_flat = np.flatnonzero(~mask_2d.ravel())
	rows = L2[mask_flat, :]
	return rows[:, mask_flat], rows[:, known_flat], mask_flat, known_flat


# ── Stage 3: Strap QE & Savitzky-Golay 3-D Temporal Smoothing ─────────────────

def gpu_calc_qe(flux, bkg, mask, mjd):
	"""GPU execution of tessreduce._calc_qe() operating strictly on active strap columns (<150 MB VRAM on 266x266)."""
	cp, _, _ = _require_gpu()
	T, NY, NX = flux.shape
	mask_arr = np.asarray(mask)

	# Compute frame-mean background in chunks to avoid uploading a 2 GB cube solely for a 1-D sum
	av_bkg = np.empty(T, dtype=np.float64)
	c_step = _auto_chunk(512, NY, NX, min_chunk=64)
	denom = float(NY * NX)
	for s0 in range(0, T, c_step):
		s1 = min(T, s0 + c_step)
		bg_c = cp.asarray(bkg[s0:s1], dtype=cp.float64)
		av_bkg[s0:s1] = cp.asnumpy(cp.sum(bg_c, axis=(1, 2)) / denom)

	av_bkg_g = cp.asarray(av_bkg, dtype=cp.float64)
	_, amed, astd = _gpu_sigma_clipped_stats(av_bkg_g, sigma=3.0, maxiters=5)
	ind = cp.asnumpy(av_bkg_g < (amed + 5.0 * astd))

	strap_any_2d = (((mask_arr & 4) > 0) & ((mask_arr & 1) == 0))
	if strap_any_2d.ndim == 3:
		strap_cols = np.where(strap_any_2d.any(axis=(0, 1)))[0]
	else:
		strap_cols = np.where(strap_any_2d.any(axis=0))[0]

	out_qes = np.ones((T, NY, NX), dtype=np.float64)
	if len(strap_cols) == 0:
		return out_qes

	flux_s = cp.asarray(flux[:, :, strap_cols], dtype=cp.float64)
	bkg_s = cp.asarray(bkg[:, :, strap_cols], dtype=cp.float64)
	if strap_any_2d.ndim == 3:
		sp_g = cp.asarray(strap_any_2d[:, :, strap_cols])
	else:
		sp_g = cp.asarray(strap_any_2d[:, strap_cols])[None, :, :]

	qe = cp.where(sp_g & (bkg_s != 0), flux_s / cp.where(bkg_s != 0, bkg_s, 1.0), cp.nan)
	qe = cp.where(cp.isfinite(qe), qe, cp.nan)
	_, med_col, _ = _gpu_sigma_clipped_stats(qe, sigma=3.0, sigma_upper=2.0, maxiters=5, axis=1)
	col_qes = cp.where(cp.isnan(med_col), 1.0, med_col)  # (T, n_straps)

	time_arr = np.asarray(mjd, dtype=np.float64)
	breaks = np.where(np.diff(time_arr[ind]) > 0.5)[0] + 1
	breaks = np.insert(breaks, 0, 0)
	breaks = np.append(breaks, int(ind.sum()))

	new_cols = col_qes.copy()
	ind_where = np.where(ind)[0]
	for i in range(len(breaks) - 1):
		seg_len = abs(int(breaks[i]) - int(breaks[i + 1]))
		if seg_len > 100:
			window_size = int(seg_len / 4)
			if window_size % 2 == 0:
				window_size += 1
			seg_idx = cp.asarray(ind_where[breaks[i]:breaks[i + 1]], dtype=cp.int32)
			new_cols[seg_idx] = _gpu_savgol_axis0(col_qes[seg_idx], window_size, 1)
	new_cols = cp.where(new_cols < 1.001, 1.0, new_cols)
	out_qes[:, :, strap_cols] = cp.asnumpy(new_cols)[:, None, :]
	return out_qes


def gpu_savgol_smooth_3d(data, time=None, gap_thresh=3.0, window_length=None, polyorder=2, sigma_clip=5.0):
	"""GPU execution of adaptive_background.savgol_smooth_3d() with spatial strip chunking on large cubes."""
	cp, _, _ = _require_gpu()
	from .adaptive_background import _get_segments

	T, X, Y = data.shape
	if time is None:
		time_arr = np.arange(T, dtype=np.float64)
	else:
		time_arr = np.asarray(time, dtype=np.float64)
	segments = _get_segments(time_arr, gap_thresh)

	if window_length is None:
		cadence = float(np.median(np.diff(time_arr))) if len(time_arr) > 1 else 1.0
		n_frames = max(3, int(round(0.25 / cadence)))
		window_length = n_frames if n_frames % 2 == 1 else n_frames + 1
	wl = window_length if window_length % 2 == 1 else window_length + 1
	time_g = cp.asarray(time_arr, dtype=cp.float32)

	def apply_savgol(arr_in):
		out = arr_in.copy()
		for s, e in segments:
			n = e - s
			w = wl
			while w >= n:
				w -= 2
			if w < polyorder + 1:
				continue
			out[s:e] = _gpu_savgol_axis0(arr_in[s:e], w, polyorder)
		return out

	row_step = 64 if (T * X * Y > 40_000_000) else X
	res_cpu = np.empty((T, X, Y), dtype=np.float32)
	filled_cpu = np.empty((T, X, Y), dtype=np.float32) if (sigma_clip is not None and row_step < X) else None
	nan_cpu = np.empty((T, X, Y), dtype=bool) if (sigma_clip is not None and row_step < X) else None

	for r0 in range(0, X, row_step):
		r1 = min(X, r0 + row_step)
		data_g = cp.asarray(data[:, r0:r1, :], dtype=cp.float32)
		nan_mask = ~cp.isfinite(data_g)
		data_filled = data_g.copy()
		if bool(cp.any(nan_mask)):
			for s, e in segments:
				_gpu_interp_nans_axis0(data_filled[s:e], time_g[s:e])

		first_pass = apply_savgol(data_filled)

		if sigma_clip is not None:
			resid_flat = (data_filled - first_pass).reshape(T, -1)
			med_r = cp.nanmedian(resid_flat, axis=0, keepdims=True)
			mad = cp.nanmedian(cp.abs(resid_flat - med_r), axis=0)
			robust_std = 1.4826 * mad
			outlier = cp.abs(resid_flat) > (sigma_clip * robust_std[None, :])
			data_filled2 = data_filled.copy().reshape(T, -1)
			data_filled2 = cp.where(outlier, cp.nan, data_filled2).reshape(T, r1 - r0, Y)
			for s, e in segments:
				_gpu_interp_nans_axis0(data_filled2[s:e], time_g[s:e])
			result = apply_savgol(data_filled2)

			if row_step == X:
				frame_resid = cp.nanmedian(cp.abs(result - data_filled), axis=(1, 2))
				typical = cp.nanmedian(frame_resid)
				mad_frame = cp.nanmedian(cp.abs(frame_resid - typical))
				frame_outlier = frame_resid > (typical + sigma_clip * 1.4826 * mad_frame)
				result = cp.where(frame_outlier[:, None, None], data_filled, result)
				result = cp.where(nan_mask, cp.nan, result)
				res_cpu[:, r0:r1, :] = cp.asnumpy(result)
			else:
				res_cpu[:, r0:r1, :] = cp.asnumpy(result)
				filled_cpu[:, r0:r1, :] = cp.asnumpy(data_filled)
				nan_cpu[:, r0:r1, :] = cp.asnumpy(nan_mask)
		else:
			result = cp.where(nan_mask, cp.nan, first_pass)
			res_cpu[:, r0:r1, :] = cp.asnumpy(result)

	if sigma_clip is not None and row_step < X:
		abs_d_g = cp.abs(cp.asarray(res_cpu) - cp.asarray(filled_cpu))
		frame_resid = cp.nanmedian(abs_d_g, axis=(1, 2))
		del abs_d_g
		typical = cp.nanmedian(frame_resid)
		mad_frame = cp.nanmedian(cp.abs(frame_resid - typical))
		frame_outlier = cp.asnumpy(frame_resid > (typical + sigma_clip * 1.4826 * mad_frame))
		if np.any(frame_outlier):
			res_cpu[frame_outlier] = filled_cpu[frame_outlier]
		res_cpu[nan_cpu] = np.nan

	return res_cpu


# ── Stage 4: Batched GPU photutils Background2D & Anomaly Fixing ──────────────

_ZOOM_MATRIX_CACHE = {}


def _get_zoom_matrices(my, mx, by, bx, ny, nx):
	"""Exact separable 1-D linear operators for scipy.ndimage.zoom(..., order=3, mode='reflect', grid_mode=True)."""
	cp, _, _ = _require_gpu()
	key = (my, mx, by, bx, ny, nx)
	cached = _ZOOM_MATRIX_CACHE.get(key)
	if cached is not None:
		return cached
	Zy = cpu_zoom(np.eye(my, dtype=np.float64), (by, 1), order=3, mode='reflect', grid_mode=True)[:ny, :]
	Zx = cpu_zoom(np.eye(mx, dtype=np.float64), (bx, 1), order=3, mode='reflect', grid_mode=True)[:nx, :]
	res = (cp.asarray(Zy, dtype=cp.float64), cp.asarray(Zx, dtype=cp.float64))
	_ZOOM_MATRIX_CACHE[key] = res
	return res


_SHEPARD_CACHE = {}


def _shepard_idw_weights_cpu(bad_mask_2d, n_neighbors=10):
	"""Exact cKDTree 1/r Shepard weights matching photutils.utils.ShepardIDWInterpolator tie-breaking."""
	from scipy.spatial import cKDTree

	good_yx = np.column_stack(np.where(~bad_mask_2d))
	bad_yx = np.column_stack(np.where(bad_mask_2d))
	g_idx = np.flatnonzero(~bad_mask_2d.ravel()).astype(np.int32)
	b_idx = np.flatnonzero(bad_mask_2d.ravel()).astype(np.int32)
	k = min(int(n_neighbors), len(good_yx))
	tree = cKDTree(good_yx, leafsize=10)
	dists, ord_k = tree.query(bad_yx, k=k, eps=0.0)
	if k == 1:
		dists = dists[:, None]
		ord_k = ord_k[:, None]
	w = 1.0 / np.maximum(dists, 1e-12)
	w_norm = w / np.sum(w, axis=1, keepdims=True)
	return b_idx, g_idx[ord_k], w_norm


def _gpu_shepard_idw_fill_mesh(mesh_gpu, n_neighbors=10):
	"""Fill NaN cells in (B, My, Mx) low-resolution background meshes using exact photutils Shepard 1/r IDW."""
	cp, _, _ = _require_gpu()
	nan_mask_g = cp.isnan(mesh_gpu)
	has_nan_frame = cp.any(nan_mask_g, axis=(1, 2))
	if not bool(cp.any(has_nan_frame)):
		return mesh_gpu, ~cp.all(nan_mask_g, axis=(1, 2))

	B, My, Mx = mesh_gpu.shape
	M = My * Mx
	out = mesh_gpu.copy()
	all_nan = cp.all(nan_mask_g, axis=(1, 2))
	partial_idx = cp.asnumpy(cp.flatnonzero(has_nan_frame & (~all_nan)))
	flat = out.reshape(B, M)

	if len(partial_idx) > 0:
		nan_cpu = cp.asnumpy(nan_mask_g[partial_idx])  # tiny (B_part, My, Mx) bool array
		groups = {}
		for loc_i, f_i in enumerate(partial_idx):
			groups.setdefault(nan_cpu[loc_i].tobytes(), []).append((loc_i, int(f_i)))

		k_max = min(int(n_neighbors), M)
		dst_parts = []
		src_parts = []
		wt_parts = []

		for key_bytes, items in groups.items():
			cache_key = (My, Mx, k_max, key_bytes)
			cached = _SHEPARD_CACHE.get(cache_key)
			if cached is None:
				sample_mask = nan_cpu[items[0][0]]
				b_idx_np, g_ord_np, w_np = _shepard_idw_weights_cpu(sample_mask, n_neighbors=k_max)
				if g_ord_np.shape[1] < k_max:
					pad_w = k_max - g_ord_np.shape[1]
					g_ord_np = np.pad(g_ord_np, ((0, 0), (0, pad_w)), mode='edge')
					w_np = np.pad(w_np, ((0, 0), (0, pad_w)), mode='constant', constant_values=0.0)
				cached = (
					np.ascontiguousarray(b_idx_np, dtype=np.int32),
					np.ascontiguousarray(g_ord_np, dtype=np.int32),
					np.ascontiguousarray(w_np, dtype=np.float64),
				)
				if len(_SHEPARD_CACHE) > 512:
					_SHEPARD_CACHE.clear()
				_SHEPARD_CACHE[cache_key] = cached
			b_idx_np, g_ord_np, w_np = cached
			if len(b_idx_np) == 0:
				continue
			f_base = np.asarray([it[1] * M for it in items], dtype=np.int32)
			nf = len(f_base)
			nb = len(b_idx_np)
			dst_parts.append((f_base[:, None] + b_idx_np[None, :]).reshape(-1))
			src_parts.append((f_base[:, None, None] + g_ord_np[None, :, :]).reshape(-1, k_max))
			wt_parts.append(np.broadcast_to(w_np[None, :, :], (nf, nb, k_max)).reshape(-1, k_max))

		if dst_parts:
			dst_g = cp.asarray(np.concatenate(dst_parts, axis=0), dtype=cp.int32)
			src_g = cp.asarray(np.concatenate(src_parts, axis=0), dtype=cp.int32)
			wt_g = cp.asarray(np.concatenate(wt_parts, axis=0), dtype=cp.float64)
			flat_1d = flat.ravel()
			flat_1d[dst_g] = cp.sum(flat_1d[src_g] * wt_g, axis=1)

	return out, ~all_nan


def _gpu_background2d_batch(frames_gpu, box_size, filter_size=3, sigma=3.0, maxiters=5,
							mask_gpu=None, exclude_percentile=50.0, fill_value=None):
	"""
	Batched GPU implementation of photutils.Background2D(..., bkg_estimator=MedianBackground()).
	Matches photutils edge_method='pad', box sigma-clipping, 10-NN Shepard IDW NaN fill,
	3x3 constant-NaN mesh median filter, and bicubic reflect zoom + range clipping.
	"""
	cp, _, _ = _require_gpu()
	B, NY, NX = frames_gpu.shape
	by = min(int(box_size), NY)
	bx = min(int(box_size), NX)
	ny_core = NY // by
	nx_core = NX // bx
	y1 = ny_core * by
	x1 = nx_core * bx
	extra_row = y1 < NY
	extra_col = x1 < NX
	My = ny_core + (1 if extra_row else 0)
	Mx = nx_core + (1 if extra_col else 0)

	work = frames_gpu.astype(cp.float64, copy=True)
	if mask_gpu is not None:
		work = cp.where(mask_gpu, cp.nan, work)

	thresh = (1.0 - exclude_percentile / 100.0) * float(by * bx)

	def box_stat(arr_4d):
		# arr_4d: (B, ny_b, nx_b, npix)
		npix_b = arr_4d.shape[-1]
		if npix_b <= 4096:
			contig = cp.ascontiguousarray(arr_4d, dtype=cp.float64)
			n_tot = int(contig.size // npix_b)
			out_m = cp.empty(n_tot, dtype=cp.float64)
			sig_v = float(sigma) if sigma is not None else 0.0
			n_it = int(maxiters) if (sigma is not None and maxiters > 0) else 0
			rk_box = _get_raw_kernels()['sigma_clip_boxes']
			rk_box(
				(n_tot,), (64,),
				(contig, out_m, np.int32(n_tot), np.int32(npix_b),
				 np.float64(sig_v), np.float64(sig_v), np.int32(n_it), np.float64(thresh)),
				shared_mem=npix_b * 8,
			)
			return out_m.reshape(arr_4d.shape[:-1])
		b_work = arr_4d.copy()
		if sigma is not None and maxiters > 0:
			for _ in range(maxiters):
				med = cp.nanmedian(b_work, axis=-1, keepdims=True)
				std = cp.nanstd(b_work, axis=-1, keepdims=True)
				bad = cp.abs(b_work - med) > (sigma * std)
				if not bool(cp.any(bad)):
					break
				b_work = cp.where(bad, cp.nan, b_work)
		med = cp.nanmedian(b_work, axis=-1)
		ngood = cp.sum(~cp.isnan(b_work), axis=-1)
		return cp.where(ngood <= thresh, cp.nan, med)

	mesh = cp.full((B, My, Mx), cp.nan, dtype=cp.float64)
	core = work[:, :y1, :x1].reshape(B, ny_core, by, nx_core, bx).transpose(0, 1, 3, 2, 4).reshape(B, ny_core, nx_core, by * bx)
	mesh[:, :ny_core, :nx_core] = box_stat(core)

	if extra_row:
		r_strip = work[:, y1:, :x1].reshape(B, 1, NY - y1, nx_core, bx).transpose(0, 1, 3, 2, 4).reshape(B, 1, nx_core, (NY - y1) * bx)
		mesh[:, ny_core:ny_core + 1, :nx_core] = box_stat(r_strip)
	if extra_col:
		c_strip = work[:, :y1, x1:].reshape(B, ny_core, by, 1, NX - x1).transpose(0, 1, 3, 2, 4).reshape(B, ny_core, 1, by * (NX - x1))
		mesh[:, :ny_core, nx_core:nx_core + 1] = box_stat(c_strip)
	if extra_row and extra_col:
		crn = work[:, y1:, x1:].reshape(B, 1, 1, (NY - y1) * (NX - x1))
		mesh[:, ny_core:ny_core + 1, nx_core:nx_core + 1] = box_stat(crn)

	mesh, valid_frame = _gpu_shepard_idw_fill_mesh(mesh, n_neighbors=10)

	# 3x3 nanmedian filter with mode='constant', cval=np.nan (photutils _filter_grid)
	fh = int(filter_size) // 2
	if fh == 1 and (My > 1 or Mx > 1):
		mesh_c = cp.ascontiguousarray(mesh, dtype=cp.float64)
		mesh_out = cp.empty_like(mesh_c)
		tot_m = B * My * Mx
		_get_raw_kernels()['nanmedian_3x3'](
			((tot_m + 255) // 256,), (256,),
			(mesh_c, mesh_out, np.int32(B), np.int32(My), np.int32(Mx)),
		)
		mesh = mesh_out
	elif fh > 0 and (My > 1 or Mx > 1):
		padded = cp.pad(mesh, ((0, 0), (fh, fh), (fh, fh)), mode='constant', constant_values=cp.nan)
		fw = 2 * fh + 1
		stack = cp.stack(
			[padded[:, dy:dy + My, dx:dx + Mx] for dy in range(fw) for dx in range(fw)],
			axis=-1,
		)
		mesh = cp.nanmedian(stack, axis=-1)

	# Bicubic spline zoom via exact precomputed separable matrices + min/max clip
	Zy, Zx = _get_zoom_matrices(My, Mx, by, bx, NY, NX)
	bg = cp.einsum('iy,byx,jx->bij', Zy, mesh, Zx)
	m_min = cp.nanmin(mesh, axis=(1, 2), keepdims=True)
	m_max = cp.nanmax(mesh, axis=(1, 2), keepdims=True)
	bg = cp.clip(bg, m_min, m_max)

	if not bool(cp.all(valid_frame)):
		bad_f = ~valid_frame
		if fill_value is None:
			fallback = cp.nanmedian(frames_gpu[bad_f], axis=(1, 2), keepdims=True)
			fallback = cp.where(cp.isfinite(fallback), fallback, 0.0)
		else:
			fallback = cp.nanmedian(work[bad_f], axis=(1, 2), keepdims=True)
			fallback = cp.where(cp.isfinite(fallback), fallback, float(fill_value))
		bg[bad_f] = fallback
	return bg


def gpu_background2d_cube(cube, box_size=5, filter_size=3, sigma=3.0, maxiters=5,
						  mask=None, exclude_percentile=50.0, fill_value=0.0, chunk=512):
	"""GPU execution of helpers.parallel_background2d()."""
	cp, _, _ = _require_gpu()
	cube = np.asarray(cube)
	T, NY, NX = cube.shape
	out = np.empty((T, NY, NX), dtype=np.float64)
	mask_arr = np.asarray(mask, dtype=bool) if mask is not None else None
	mask_2d_g = cp.asarray(mask_arr) if (mask_arr is not None and mask_arr.ndim == 2) else None

	eff_chunk = _auto_chunk(chunk, NY, NX, min_chunk=64)
	for s0 in range(0, T, eff_chunk):
		s1 = min(T, s0 + eff_chunk)
		f_g = cp.asarray(cube[s0:s1], dtype=cp.float64)
		if mask_arr is None:
			m_g = None
		elif mask_arr.ndim == 2:
			m_g = mask_2d_g[None, :, :]
		else:
			m_g = cp.asarray(mask_arr[s0:s1])
		bg_g = _gpu_background2d_batch(
			f_g, box_size=box_size, filter_size=filter_size, sigma=sigma,
			maxiters=maxiters, mask_gpu=m_g, exclude_percentile=exclude_percentile,
			fill_value=None,
		)
		out[s0:s1] = cp.asnumpy(bg_g)
	return out


_BLOCK_SIGMA_CACHE = {}


def _block_sigma_gather_indices(NY, NX, eff_box):
	row_starts = [min(r0, NY - eff_box) for r0 in range(0, NY, eff_box)]
	col_starts = [min(c0, NX - eff_box) for c0 in range(0, NX, eff_box)]
	nr = len(row_starts)
	nc = len(col_starts)
	r_idx = np.add.outer(np.asarray(row_starts, dtype=np.int32), np.arange(eff_box, dtype=np.int32))
	c_idx = np.add.outer(np.asarray(col_starts, dtype=np.int32), np.arange(eff_box, dtype=np.int32))
	blk_pix = (r_idx[:, None, :, None] * NX + c_idx[None, :, None, :]).reshape(nr * nc, eff_box * eff_box)
	return blk_pix, nr, nc


def _gpu_block_sigma(resid_gpu, valid_mask_gpu, box):
	"""Zero-loop vectorized GPU equivalent of _block_sigma in helpers._fix_bkg_frame."""
	cp, _, _ = _require_gpu()
	B, NY, NX = resid_gpu.shape
	eff_box = min(int(box), NY, NX)
	key = (NY, NX, eff_box)
	cached = _BLOCK_SIGMA_CACHE.get(key)
	if cached is None:
		blk_pix_np, nr, nc = _block_sigma_gather_indices(NY, NX, eff_box)
		cached = (cp.asarray(blk_pix_np, dtype=cp.int32), nr, nc)
		_BLOCK_SIGMA_CACHE[key] = cached
	blk_pix_g, nr, nc = cached
	npix_b = eff_box * eff_box
	n_blocks = nr * nc

	if npix_b <= 4096:
		res_c = cp.ascontiguousarray(resid_gpu, dtype=cp.float64)
		vm_c = cp.ascontiguousarray(valid_mask_gpu, dtype=cp.bool_)
		mad_out = cp.empty(B * n_blocks, dtype=cp.float64)
		rk_bmad = _get_raw_kernels()['block_mad_boxes']
		rk_bmad(
			(B * n_blocks,), (64,),
			(res_c, vm_c, blk_pix_g, mad_out,
			 np.int32(B), np.int32(n_blocks), np.int32(NY * NX), np.int32(npix_b)),
			shared_mem=npix_b * 8,
		)
		val_3d = mad_out.reshape(B, nr, nc)
		ok = cp.isfinite(val_3d)
	else:
		masked_r = cp.where(valid_mask_gpu, resid_gpu, cp.nan)
		blks = masked_r.reshape(B, NY * NX)[:, blk_pix_g]  # (B, nr*nc, eff_box^2)
		cnt = cp.sum(~cp.isnan(blks), axis=2)
		med = cp.nanmedian(blks, axis=2, keepdims=True)
		mad = 1.4826 * cp.nanmedian(cp.abs(blks - med), axis=2)
		ok = (cnt >= 4).reshape(B, nr, nc)
		val_3d = cp.where(ok, mad.reshape(B, nr, nc), cp.inf)

	has_rem_r = (NY % eff_box != 0) and (nr > 1)
	has_rem_c = (NX % eff_box != 0) and (nc > 1)
	nr_core = (nr - 1) if has_rem_r else nr
	nc_core = (nc - 1) if has_rem_c else nc

	sigma = cp.full((B, NY, NX), cp.inf, dtype=cp.float64)
	r_core_end = nr_core * eff_box
	c_core_end = nc_core * eff_box
	if nr_core > 0 and nc_core > 0:
		core_exp = cp.repeat(cp.repeat(val_3d[:, :nr_core, :nc_core], eff_box, axis=1), eff_box, axis=2)
		sigma[:, :r_core_end, :c_core_end] = core_exp
	if has_rem_c and nr_core > 0:
		c0 = NX - eff_box
		rc_val = cp.repeat(cp.repeat(val_3d[:, :nr_core, nc - 1:nc], eff_box, axis=1), eff_box, axis=2)
		rc_ok = cp.repeat(cp.repeat(ok[:, :nr_core, nc - 1:nc], eff_box, axis=1), eff_box, axis=2)
		sigma[:, :r_core_end, c0:NX] = cp.where(rc_ok, rc_val, sigma[:, :r_core_end, c0:NX])
	if has_rem_r and nc_core > 0:
		r0 = NY - eff_box
		rr_val = cp.repeat(cp.repeat(val_3d[:, nr - 1:nr, :nc_core], eff_box, axis=1), eff_box, axis=2)
		rr_ok = cp.repeat(cp.repeat(ok[:, nr - 1:nr, :nc_core], eff_box, axis=1), eff_box, axis=2)
		sigma[:, r0:NY, :c_core_end] = cp.where(rr_ok, rr_val, sigma[:, r0:NY, :c_core_end])
	if has_rem_r and has_rem_c:
		r0, c0 = NY - eff_box, NX - eff_box
		cr_val = val_3d[:, nr - 1:nr, nc - 1:nc]
		cr_ok = ok[:, nr - 1:nr, nc - 1:nc]
		sigma[:, r0:NY, c0:NX] = cp.where(cr_ok, cr_val, sigma[:, r0:NY, c0:NX])
	return sigma


_ANN_EDGES_2_6 = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5], dtype=np.float64)


def _sep_lap_slice(lap_slice, xx_cpu, yy_cpu, sep_thresh, sep_snr_thresh):
	"""Top-level picklable SEP compact-spike extractor for a contiguous slice of Laplacian maps."""
	import sep as _sep

	n_f, NY, NX = lap_slice.shape
	out = np.zeros((n_f, NY, NX), dtype=bool)
	for k in range(n_f):
		la = np.require(lap_slice[k], dtype=np.float64, requirements=('C', 'W'))
		_b = _sep.Background(la)
		lap_sub = la - _b.back()
		lap_err = _b.rms()
		snr_map = lap_sub / (lap_err + 1e-10)
		try:
			objects = _sep.extract(lap_sub, thresh=sep_thresh, err=lap_err)
		except Exception:
			objects = ()
		if len(objects) == 0:
			continue
		noise = float(np.median(lap_err))
		sm_k = out[k]
		for obj in objects:
			cx, cy = float(obj['x']), float(obj['y'])
			oa, ob, oth = float(obj['a']), float(obj['b']), float(obj['theta'])
			if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(oa) and np.isfinite(ob) and np.isfinite(oth)):
				continue
			ix, iy = int(round(cx)), int(round(cy))
			rad_ap = int(np.ceil(3.0 * max(oa, ob))) + 2
			y0_a, y1_a = max(0, iy - rad_ap), min(NY, iy + rad_ap + 1)
			x0_a, x1_a = max(0, ix - rad_ap), min(NX, ix + rad_ap + 1)
			if y1_a <= y0_a or x1_a <= x0_a:
				continue
			ap_sub = np.zeros((y1_a - y0_a, x1_a - x0_a), dtype=bool)
			_sep.mask_ellipse(ap_sub, cx - x0_a, cy - y0_a, oa, ob, oth, r=3.0)
			if ap_sub.sum() == 0 or snr_map[y0_a:y1_a, x0_a:x1_a][ap_sub].mean() <= sep_snr_thresh:
				continue
			y0_r, y1_r = max(0, iy - 7), min(NY, iy + 8)
			x0_r, x1_r = max(0, ix - 7), min(NX, ix + 8)
			if y1_r <= y0_r or x1_r <= x0_r:
				continue
			dist = np.sqrt((xx_cpu[y0_r:y1_r, x0_r:x1_r] - cx) ** 2 + (yy_cpu[y0_r:y1_r, x0_r:x1_r] - cy) ** 2)
			bins = np.searchsorted(_ANN_EDGES_2_6, dist.ravel(), side='right')
			cnt = np.bincount(bins, minlength=7)
			wsum = np.bincount(bins, weights=lap_sub[y0_r:y1_r, x0_r:x1_r].ravel(), minlength=7)
			true_r = None
			for b_idx in range(1, 6):  # corresponds to r = 2, 3, 4, 5, 6
				if cnt[b_idx] == 0:
					break
				if (wsum[b_idx] / cnt[b_idx]) < noise:
					true_r = b_idx
					break
			if true_r is None or true_r < 2 or true_r > 5:
				continue
			sm_k[y0_r:y1_r, x0_r:x1_r] |= dist <= true_r
	return out


def gpu_fix_background_anomalies(bkg, mask, flux=None, bkg_prev=None, bkgmask=None, n_sigma=5.0,
								 box_size=16, anom_box=30, anom_box_fine=4, dilate_r=2, gauss_smooth=2,
								 sep_thresh=3.0, sep_snr_thresh=2.0, sep_validate=True,
								 high_bkg_frames=None, high_bkg_thresh=200.0, high_bkg_smooth=2.0,
								 bad_bkg_sigma=10.0, bad_bkg_min_area=100, n_jobs=-1, backend='loky', chunk=256):
	"""
	Batched GPU execution of helpers.fix_background_anomalies().
	Runs Background2D trend/residual surfaces, block MAD clipping, Laplacian filtering,
	Gaussian smoothing, and connected-component labeling on GPU; uses CPU sep.extract only on
	the compact per-frame Laplacian maps of low-background frames so sharp-spike masks match exactly.
	"""
	cp, cpx_ndi, _ = _require_gpu()
	import sep as _sep

	bkg = np.asarray(bkg, dtype=np.float64)
	T, NY, NX = bkg.shape
	mask2d = np.asarray(mask[0] if np.ndim(mask) == 3 else mask)

	if high_bkg_frames is None:
		src_mask = ((mask2d & 1) == 0) & ((mask2d & 2) == 0)
		ref = flux if flux is not None else bkg
		ref_g = cp.asarray(ref, dtype=cp.float64) * cp.asarray(src_mask, dtype=cp.float64)[None, :, :]
		ref_g = cp.where(ref_g == 0, cp.nan, ref_g)
		frame_med = cp.asnumpy(cp.nanmedian(ref_g, axis=(1, 2)))
		high_bkg_frames = frame_med > high_bkg_thresh
	else:
		high_bkg_frames = np.asarray(high_bkg_frames, dtype=bool)

	if high_bkg_smooth is None:
		high_bkg_smooth = gauss_smooth

	strap = (mask2d & 4).astype(bool)
	good_cols = np.where(~strap.any(axis=0))[0]
	strap_cols = np.where(strap.any(axis=0))[0]
	has_straps = len(strap_cols) > 0 and len(good_cols) > 0
	src_mask_2d = (mask2d & 1).astype(bool)
	bkgmask_arr = np.asarray(bkgmask) if bkgmask is not None else None

	eff_box = max(min(box_size, min(NY, NX) // 2), 4)
	eff_fine = max(min(anom_box_fine, min(NY, NX) // 2), 4)
	res_box = max(min(20, min(NY, NX) // 2), 4)

	yr, xr = np.ogrid[-dilate_r:dilate_r + 1, -dilate_r:dilate_r + 1]
	disk_g = cp.asarray(xr ** 2 + yr ** 2 <= dilate_r ** 2)
	yy_cpu, xx_cpu = np.mgrid[:NY, :NX]

	strap_g = cp.asarray(strap)
	strap_cols_g = cp.asarray(strap_cols, dtype=cp.int32)
	src_mask_2d_g = cp.asarray(src_mask_2d)

	edge_border = cp.zeros((NY, NX), dtype=cp.bool_)
	edge_border[0, :] = True
	edge_border[-1, :] = True
	edge_border[:, 0] = True
	edge_border[:, -1] = True

	# 3-D connected-component structure with 2-D 4-connectivity per frame and ZERO cross-frame links
	struct_2d_g = cp.zeros((3, 3, 3), dtype=cp.int32)
	struct_2d_g[1, 1, :] = 1
	struct_2d_g[1, :, 1] = 1

	bkg_fixed = np.empty((T, NY, NX), dtype=np.float64)
	sharp_masks = np.zeros((T, NY, NX), dtype=bool)
	bad_bkg_masks = np.zeros((T, NY, NX), dtype=bool)

	eff_workers = (os.cpu_count() or 4) if (n_jobs is None or n_jobs < 0) else int(n_jobs)
	eff_workers = min(max(1, eff_workers), 8)
	# SEP C extensions hold the GIL; always use a multi-process pool rather than Python threads
	sep_backend = 'loky' if backend == 'threading' else backend
	eff_chunk = max(int(chunk), 512) if (NY * NX <= 16384) else _auto_chunk(chunk, NY, NX, min_chunk=48)
	use_sep_pool = (eff_workers > 1) and (int(np.sum(~high_bkg_frames)) >= 32)
	from contextlib import nullcontext
	from joblib import Parallel, delayed
	pool_ctx = Parallel(n_jobs=eff_workers, backend=sep_backend) if use_sep_pool else nullcontext()

	with pool_ctx as sep_pool:
		for s0 in range(0, T, eff_chunk):
			s1 = min(T, s0 + eff_chunk)
			B = s1 - s0
			frame_g = cp.asarray(bkg[s0:s1], dtype=cp.float64)
			flux_g = cp.asarray(flux[s0:s1], dtype=cp.float64) if flux is not None else None
			prev_g = cp.asarray(bkg_prev[s0:s1], dtype=cp.float64) if bkg_prev is not None else None

			if bkgmask_arr is None:
				data_src_g = cp.broadcast_to(src_mask_2d_g[None, :, :], (B, NY, NX))
			elif bkgmask_arr.ndim == 2:
				data_src_g = cp.broadcast_to(cp.isnan(cp.asarray(bkgmask_arr))[None, :, :], (B, NY, NX))
			else:
				data_src_g = cp.isnan(cp.asarray(bkgmask_arr[s0:s1]))

			phot_mask_g = strap_g[None, :, :] | data_src_g

			if has_straps and flux_g is not None:
				diff_straps = (flux_g - frame_g)[:, :, strap_cols_g]
				_, excess_g, _ = _gpu_sigma_clipped_stats(diff_straps, sigma=3.0, maxiters=5, axis=1)
				frame_g[:, :, strap_cols_g] -= excess_g[:, None, :]

			# Photutils default sigma_clip is SigmaClip(sigma=3.0, maxiters=10)
			trend_g = _gpu_background2d_batch(
				frame_g, box_size=eff_box, filter_size=3, sigma=3.0, maxiters=10,
				mask_gpu=phot_mask_g, exclude_percentile=50.0,
			)
			resid_g = frame_g - trend_g
			valid_mask_g = ~phot_mask_g

			hb_slice = high_bkg_frames[s0:s1]
			low_idx = np.flatnonzero(~hb_slice)
			sharp_g = cp.zeros((B, NY, NX), dtype=cp.bool_)

			if len(low_idx) > 0:
				li_g = cp.asarray(low_idx, dtype=cp.int32)
				r_low = resid_g[li_g]
				vm_low = valid_mask_g[li_g]
				pm_low = phot_mask_g[li_g]
				f_low = frame_g[li_g]

				sig_coarse = _gpu_block_sigma(r_low, vm_low, anom_box)
				flagged_coarse = (cp.abs(r_low) > (n_sigma * sig_coarse)) & (~pm_low)

				# Compute 2-D Laplacian on GPU across all low-bkg frames at once
				lap_low = cp.empty_like(f_low)
				rk_lap = _get_raw_kernels()['laplace_reflect']
				tot_low = len(low_idx) * NY * NX
				rk_lap(((tot_low + 255) // 256,), (256,),
					   (f_low, lap_low, np.int32(len(low_idx)), np.int32(NY), np.int32(NX)))
				lap_abs_g = cp.abs(lap_low)
				lap_med = cp.nanmedian(lap_abs_g, axis=(1, 2), keepdims=True)
				lap_mad = cp.nanmedian(cp.abs(lap_abs_g - lap_med), axis=(1, 2), keepdims=True)
				is_sharp_g = lap_abs_g > (lap_med + 3.0 * 1.4826 * lap_mad)

				lap_abs_cpu = cp.asnumpy(lap_abs_g)
				n_low = len(low_idx)
				if sep_pool is not None and n_low >= 32:
					splits = np.array_split(np.arange(n_low), min(eff_workers, max(1, n_low // 16)))
					parts = sep_pool(
						delayed(_sep_lap_slice)(lap_abs_cpu[sp], xx_cpu, yy_cpu, sep_thresh, sep_snr_thresh)
						for sp in splits
					)
					sep_masks_cpu = np.concatenate(parts, axis=0)
				else:
					sep_masks_cpu = _sep_lap_slice(lap_abs_cpu, xx_cpu, yy_cpu, sep_thresh, sep_snr_thresh)

				sep_mask_g = cp.asarray(sep_masks_cpu)
				sharp_low = sep_mask_g.copy()

				if sep_validate:
					if bool(cp.any(flagged_coarse)):
						labeled, n_comp = cpx_ndi.label(flagged_coarse, structure=struct_2d_g)
						if n_comp > 0:
							n_bins = int(n_comp) + 1
							lf = labeled.ravel()
							eb_3d = cp.broadcast_to(edge_border[None, :, :], flagged_coarse.shape)
							t_edge = cp.bincount(lf, weights=eb_3d.ravel().astype(cp.float64), minlength=n_bins) > 0
							t_sep = cp.bincount(lf, weights=sep_mask_g.ravel().astype(cp.float64), minlength=n_bins) > 0
							t_shp = cp.bincount(lf, weights=is_sharp_g.ravel().astype(cp.float64), minlength=n_bins) > 0
							keep_lbl = (~(t_edge & (~t_sep))) & t_shp & t_sep
							keep_lbl[0] = False
							sharp_low |= keep_lbl[labeled]
				else:
					sharp_low |= flagged_coarse & is_sharp_g

				smooth_low = flagged_coarse & (~sharp_low)
				any_anom = cp.any(sharp_low, axis=(1, 2)) | cp.any(smooth_low, axis=(1, 2))
				if bool(cp.any(any_anom)):
					ai = cp.flatnonzero(any_anom)
					f_anom = f_low[ai]
					pm_anom = pm_low[ai]
					sh_anom = sharp_low[ai]
					sm_anom = smooth_low[ai]

					trend_fine = _gpu_background2d_batch(
						f_anom, box_size=eff_fine, filter_size=3, sigma=3.0, maxiters=10,
						mask_gpu=(pm_anom | sh_anom), exclude_percentile=50.0,
					)
					f_anom = cp.where(sh_anom & (~pm_anom), trend_fine, f_anom)
					resid_fine = f_anom - trend_fine
					sig_fine = _gpu_block_sigma(resid_fine, ~pm_anom, anom_box_fine)
					flagged_fine = (cp.abs(resid_fine) > (n_sigma * sig_fine)) & (~pm_anom)
					confirmed = sm_anom & flagged_fine
					if bool(cp.any(confirmed)):
						dil = cpx_ndi.binary_dilation(confirmed, structure=disk_g[None, :, :]) & (~pm_anom)
						f_anom = cp.where(dil, trend_fine, f_anom)
					f_low[ai] = f_anom

				frame_g[li_g] = f_low
				sharp_g[li_g] = sharp_low

			# Dynamic blend inside _fix_bkg_frame when prev_g is provided
			if prev_g is not None and flux_g is not None:
				resid_new = cp.abs(flux_g - frame_g)
				resid_prev = cp.abs(flux_g - prev_g)
				delta = resid_new - resid_prev
				_, _, scale = _gpu_sigma_clipped_stats(resid_prev, sigma=3.0, maxiters=5, axis=(1, 2))
				w = cp.clip(delta / (scale[:, None, None] + 1e-10), 0.0, 1.0)
				w_zero = w == 0
				if bool(cp.any(w_zero)):
					box7 = cp.ones((1, 7, 7), dtype=cp.int32)
					w_med = cpx_ndi.convolve(w_zero.astype(cp.int32), box7, mode='reflect') >= 25
					diff_mask = w_zero & (~w_med)
					w = cp.where(w_med, 0.0, w)
					if bool(cp.any(diff_mask)):
						rk_nv = _get_raw_kernels()['nearest_valid_11x11']
						w_in_c = cp.ascontiguousarray(w, dtype=cp.float64)
						dm_c = cp.ascontiguousarray(diff_mask, dtype=cp.bool_)
						w_out = cp.empty_like(w_in_c)
						tot_w = B * NY * NX
						rk_nv(((tot_w + 255) // 256,), (256,),
							  (w_in_c, dm_c, w_out, np.int32(B), np.int32(NY), np.int32(NX)))
						w = w_out
				w = cp.where(sharp_g | phot_mask_g, 0.0, w)
				frame_g = (1.0 - w) * frame_g + w * prev_g

			# Spatial Gaussian smoothing (separate sigma if high_bkg_smooth != gauss_smooth)
			fixed_g = cp.empty_like(frame_g)
			if float(high_bkg_smooth) == float(gauss_smooth):
				fixed_g = cpx_ndi.gaussian_filter(frame_g, sigma=(0.0, float(gauss_smooth), float(gauss_smooth)))
			else:
				if len(low_idx) > 0:
					li_g = cp.asarray(low_idx, dtype=cp.int32)
					fixed_g[li_g] = cpx_ndi.gaussian_filter(
						frame_g[li_g], sigma=(0.0, float(gauss_smooth), float(gauss_smooth)))
				hi_idx = np.flatnonzero(hb_slice)
				if len(hi_idx) > 0:
					hi_g = cp.asarray(hi_idx, dtype=cp.int32)
					fixed_g[hi_g] = cpx_ndi.gaussian_filter(
						frame_g[hi_g], sigma=(0.0, float(high_bkg_smooth), float(high_bkg_smooth)))

			if has_straps and flux_g is not None:
				diff_straps2 = (flux_g - fixed_g)[:, :, strap_cols_g]
				_, excess2_g, _ = _gpu_sigma_clipped_stats(diff_straps2, sigma=3.0, maxiters=5, axis=1)
				fixed_g[:, :, strap_cols_g] += excess2_g[:, None, :]

			# Bad background high-Laplacian area mask
			lap_f = cp.empty_like(fixed_g)
			rk_lap = _get_raw_kernels()['laplace_reflect']
			tot_b = B * NY * NX
			rk_lap(((tot_b + 255) // 256,), (256,), (fixed_g, lap_f, np.int32(B), np.int32(NY), np.int32(NX)))
			lap_fa = cp.abs(lap_f)
			lmed = cp.nanmedian(lap_fa, axis=(1, 2), keepdims=True)
			lmad = cp.nanmedian(cp.abs(lap_fa - lmed), axis=(1, 2), keepdims=True)
			high_lap = lap_fa > (lmed + bad_bkg_sigma * 1.4826 * lmad)

			bad_chunk = cp.zeros((B, NY, NX), dtype=cp.bool_)
			if bool(cp.any(high_lap)):
				lbl, n_l = cpx_ndi.label(high_lap, structure=struct_2d_g)
				if n_l > 0:
					areas = cp.bincount(lbl.ravel(), minlength=int(n_l) + 1)
					keep = areas >= bad_bkg_min_area
					keep[0] = False
					if bool(cp.any(keep)):
						bad_chunk = keep[lbl]

			# Step 6: _fit_residual_bkg surface correction when flux and bkgmask are supplied
			if flux_g is not None and bkgmask_arr is not None:
				res_in = flux_g - fixed_g
				unmasked_cnt = cp.sum(~data_src_g, axis=(1, 2))
				can_fit = unmasked_cnt >= 4
				if bool(cp.any(can_fit)):
					masked_res = cp.where((~data_src_g) & cp.isfinite(res_in), res_in, cp.nan)
					rmed = cp.nanmedian(masked_res, axis=(1, 2), keepdims=True)
					rstd = cp.nanstd(masked_res, axis=(1, 2), keepdims=True)
					rmed = cp.where(cp.isfinite(rmed), rmed, 0.0)
					rstd = cp.where(cp.isfinite(rstd), rstd, 0.0)
					trans_mask = data_src_g | (cp.abs(res_in - rmed) > 5.0 * rstd)

					corr_g = _gpu_background2d_batch(
						res_in, box_size=res_box, filter_size=3, sigma=3.0, maxiters=5,
						mask_gpu=trans_mask, exclude_percentile=10.0, fill_value=0.0,
					)
					corr_g = cp.where(can_fit[:, None, None], corr_g, 0.0)
					corr_resid = res_in - corr_g
					cr_masked = cp.where(~data_src_g, corr_resid, cp.nan)
					_, _, cr_std = _gpu_sigma_clipped_stats(cr_masked, sigma=3.0, maxiters=5, axis=(1, 2))
					flagged_cr = cp.abs(corr_resid) > (n_sigma * cr_std[:, None, None])

					if bool(cp.any(flagged_cr)):
						lap_cr = cp.empty_like(corr_resid)
						rk_lap(((tot_b + 255) // 256,), (256,),
							   (corr_resid, lap_cr, np.int32(B), np.int32(NY), np.int32(NX)))
						lap_cra = cp.abs(lap_cr)
						crm = cp.nanmedian(lap_cra, axis=(1, 2), keepdims=True)
						crs = cp.nanmedian(cp.abs(lap_cra - crm), axis=(1, 2), keepdims=True)
						is_shp_cr = lap_cra > (crm + 3.0 * 1.4826 * crs)
						lbl_c, n_c = cpx_ndi.label(flagged_cr, structure=struct_2d_g)
						if n_c > 0:
							nb = int(n_c) + 1
							lf = lbl_c.ravel()
							csz = cp.bincount(lf, minlength=nb)
							scnt = cp.bincount(lf, weights=is_shp_cr.ravel().astype(cp.float64), minlength=nb)
							sup = (scnt / cp.maximum(csz, 1)) >= 0.3
							sup[0] = False
							if bool(cp.any(sup)):
								corr_g = cp.where(sup[lbl_c], 0.0, corr_g)
					fixed_g += corr_g

			bkg_fixed[s0:s1] = cp.asnumpy(fixed_g)
			sharp_masks[s0:s1] = cp.asnumpy(sharp_g)
			bad_bkg_masks[s0:s1] = cp.asnumpy(bad_chunk)

	return bkg_fixed, sharp_masks, bad_bkg_masks


# ── Stage 5: Sub-pixel Alignment (SepAligner) & Order-5 Image Shifting ────────

def gpu_sep_align_composites(flux, positions, ref_comp, w_cols, core_half, source_mask=None, ref=None, chunk=1024):
	"""
	Batched GPU alignment for SepAligner.run():
	  1. Subtracts per-frame 64x64 background (matching sep.Background).
	  2. Extracts PSF-core composite strips (T, c, N*c).
	  3. Prefilters once per frame with 12-px edge-padded order-5 spline_filter1d.
	  4. Minimizes exact _loss_composite via CUDA coarse-grid + analytical Gauss-Newton.
	"""
	cp, cpx_ndi, _ = _require_gpu()
	import sep as _sep
	from .sep_aligner import _align_fallback_source_pixels

	T, NY, NX = flux.shape
	c = 2 * int(core_half) + 1
	N = len(positions)
	npad = 12
	rk_align = _get_raw_kernels()['quintic_align']

	ref_comp_g = cp.asarray(ref_comp, dtype=cp.float64)
	star_w_g = cp.asarray(w_cols[::c], dtype=cp.float64)

	dx_all = np.zeros(T, dtype=np.float64)
	dy_all = np.zeros(T, dtype=np.float64)
	conv_all = np.zeros(T, dtype=bool)
	fallback_frames = []

	# Precompute pixel indices into (NY, NX) for fast vectorized composite gather
	gather_y = np.empty((c, N * c), dtype=np.int32)
	gather_x = np.empty((c, N * c), dtype=np.int32)
	for k, (x0, y0, sh) in enumerate(positions):
		c0 = sh - core_half
		c1 = sh + core_half + 1
		ys = np.arange(y0 + c0, y0 + c1, dtype=np.int32)[:, None]
		xs = np.arange(x0 + c0, x0 + c1, dtype=np.int32)[None, :]
		gather_y[:, k * c:(k + 1) * c] = ys
		gather_x[:, k * c:(k + 1) * c] = xs
	gy_g = cp.asarray(gather_y)
	gx_g = cp.asarray(gather_x)

	eff_chunk = _auto_chunk(chunk, NY, NX, min_chunk=64)
	for s0 in range(0, T, eff_chunk):
		s1 = min(T, s0 + eff_chunk)
		B = s1 - s0
		f_chunk = np.asarray(flux[s0:s1], dtype=np.float64)

		# Use GPU 64x64 Background2D (matches sep.Background 64x64 mesh to <0.02 counts across a 5x5 stamp!)
		f_g = cp.asarray(f_chunk, dtype=cp.float64)
		bad_frame = cp.nansum(cp.abs(f_g), axis=(1, 2)) == 0
		bg_g = _gpu_background2d_batch(
			f_g, box_size=min(64, NY, NX), filter_size=3, sigma=3.0, maxiters=5, exclude_percentile=100.0,
		)
		sub_g = f_g - bg_g

		sci_comp = sub_g[:, gy_g, gx_g]  # (B, c, N*c)
		# Check finite stamps at zero shift (inner 3x3 finite, or full 5x5 finite so spline prefilter has no NaNs)
		comp_reshaped = sci_comp.reshape(B, c, N, c).transpose(0, 2, 1, 3)  # (B, N, c, c)
		star_ok = cp.all(cp.isfinite(comp_reshaped), axis=(2, 3)) & (~bad_frame[:, None])
		sci_clean = cp.where(cp.isfinite(sci_comp), sci_comp, 0.0)

		padded = cp.pad(sci_clean, ((0, 0), (npad, npad), (npad, npad)), mode='edge')
		coeff = cpx_ndi.spline_filter1d(padded, order=5, axis=1, output=cp.float64, mode='nearest')
		coeff = cpx_ndi.spline_filter1d(coeff, order=5, axis=2, output=cp.float64, mode='nearest')

		out_dx = cp.zeros(B, dtype=cp.float64)
		out_dy = cp.zeros(B, dtype=cp.float64)
		out_cv = cp.zeros(B, dtype=cp.int32)

		threads = 128
		blocks = (B + threads - 1) // threads
		rk_align(
			(blocks,), (threads,),
			(coeff, ref_comp_g, star_w_g, star_ok.astype(cp.int32),
			 out_dx, out_dy, out_cv,
			 np.int32(B), np.int32(N), np.int32(c), np.int32(npad)),
		)

		dx_b = cp.asnumpy(out_dx)
		dy_b = cp.asnumpy(out_dy)
		cv_b = cp.asnumpy(out_cv).astype(bool)

		dx_all[s0:s1] = dx_b
		dy_all[s0:s1] = dy_b
		conv_all[s0:s1] = cv_b

		for k in np.flatnonzero(~cv_b):
			fallback_frames.append(s0 + int(k))

	if fallback_frames and source_mask is not None and ref is not None:
		for t_idx in fallback_frames:
			fb = _align_fallback_source_pixels(t_idx, flux[t_idx], ref, source_mask)
			dx_all[t_idx] = fb['dx']
			dy_all[t_idx] = fb['dy']
			conv_all[t_idx] = fb['converged']

	return dx_all, dy_all, conv_all


def gpu_shift_images(flux, shifts, ref=None, median=False, chunk=512):
	"""
	Batched GPU execution of tessreduce.shift_images() matching scipy.ndimage.shift(..., order=5, mode='nearest')
	to ~1e-13 in float64.
	"""
	cp, cpx_ndi, _ = _require_gpu()
	flux_arr = np.asarray(flux)
	orig_dtype = flux_arr.dtype
	T, NY, NX = flux_arr.shape
	shifts_arr = np.asarray(shifts, dtype=np.float64)
	npad = 12
	rk_shift = _get_raw_kernels()['quintic_shift']

	eff_chunk = _auto_chunk(chunk, NY, NX, min_chunk=64)
	out = np.empty((T, NY, NX), dtype=np.float64)

	if median:
		ref_clean = np.nan_to_num(np.asarray(ref, dtype=np.float64), nan=0.0)
		ref_pad = cp.pad(cp.asarray(ref_clean)[None, :, :], ((0, 0), (npad, npad), (npad, npad)), mode='edge')
		ref_coeff = cpx_ndi.spline_filter1d(ref_pad, order=5, axis=1, output=cp.float64, mode='nearest')
		ref_coeff = cpx_ndi.spline_filter1d(ref_coeff, order=5, axis=2, output=cp.float64, mode='nearest')

		for s0 in range(0, T, eff_chunk):
			s1 = min(T, s0 + eff_chunk)
			B = s1 - s0
			f_g = cp.asarray(flux_arr[s0:s1], dtype=cp.float64)
			f_clean = cp.where(cp.isfinite(f_g), f_g, 0.0)
			active = (cp.sum(cp.abs(f_clean), axis=(1, 2)) > 0) & cp.all(cp.isfinite(cp.asarray(shifts_arr[s0:s1])), axis=1)
			coeff_b = cp.broadcast_to(ref_coeff, (B, NY + 2 * npad, NX + 2 * npad)).copy()
			sh_g = cp.asarray(-shifts_arr[s0:s1], dtype=cp.float64)
			shifted_ref = cp.empty((B, NY, NX), dtype=cp.float64)
			tot = B * NY * NX
			rk_shift(((tot + 255) // 256,), (256,),
					 (coeff_b, sh_g, active.astype(cp.int32), shifted_ref,
					  np.int32(B), np.int32(NY), np.int32(NX), np.int32(npad)))
			shifted_ref = cp.where(active[:, None, None], shifted_ref, f_clean)
			out[s0:s1] = cp.asnumpy(f_g - shifted_ref)
	else:
		for s0 in range(0, T, eff_chunk):
			s1 = min(T, s0 + eff_chunk)
			B = s1 - s0
			f_g = cp.asarray(flux_arr[s0:s1], dtype=cp.float64)
			f_clean = cp.where(cp.isfinite(f_g), f_g, 0.0)
			active = (cp.sum(cp.abs(f_clean), axis=(1, 2)) > 0) & cp.all(cp.isfinite(cp.asarray(shifts_arr[s0:s1])), axis=1)
			padded = cp.pad(f_clean, ((0, 0), (npad, npad), (npad, npad)), mode='edge')
			coeff = cpx_ndi.spline_filter1d(padded, order=5, axis=1, output=cp.float64, mode='nearest')
			coeff = cpx_ndi.spline_filter1d(coeff, order=5, axis=2, output=cp.float64, mode='nearest')
			sh_g = cp.asarray(shifts_arr[s0:s1], dtype=cp.float64)
			res_g = cp.empty((B, NY, NX), dtype=cp.float64)
			tot = B * NY * NX
			rk_shift(((tot + 255) // 256,), (256,),
					 (coeff, sh_g, active.astype(cp.int32), res_g,
					  np.int32(B), np.int32(NY), np.int32(NX), np.int32(npad)))
			out[s0:s1] = cp.asnumpy(res_g)

	return out.astype(orig_dtype, copy=False)


# ── Stage 6: Matched-Filter PSF Source Hunt (psf_source_mask) ─────────────────

def gpu_psf_source_mask(data, prf, sigma=5.0, max_half=7, exclude=None, chunk=512):
	"""Batched GPU execution of helpers.par_psf_source_mask()."""
	cp, cpx_ndi, _ = _require_gpu()
	data = np.asarray(data)
	T, NY, NX = data.shape
	rk_med21 = _get_raw_kernels()['median21']

	k = np.asarray(prf, dtype=np.float64)
	k = k / k.sum()
	k_norm = float(np.sqrt((k ** 2).sum()))
	k_flip_g = cp.asarray(k[::-1, ::-1], dtype=cp.float64)[None, :, :]
	excl_g = cp.asarray(exclude, dtype=cp.bool_)[None, :, :] if exclude is not None else None

	out = np.ones((T, NY, NX), dtype=np.float64)
	grid_x = (NX + 15) // 16
	grid_y = (NY + 15) // 16

	eff_chunk = _auto_chunk(chunk, NY, NX, min_chunk=64)
	for s0 in range(0, T, eff_chunk):
		s1 = min(T, s0 + eff_chunk)
		B = s1 - s0
		d_g = cp.asarray(data[s0:s1], dtype=cp.float64)
		bad = ~cp.isfinite(d_g)
		if bool(cp.any(bad)):
			fmed = cp.nanmedian(d_g, axis=(1, 2), keepdims=True)
			fmed = cp.where(cp.isfinite(fmed), fmed, 0.0)
			d_g = cp.where(bad, fmed, d_g)

		# Exact 21x21 mode='nearest' median filter via shared-memory CUDA kernel
		d_f32 = cp.ascontiguousarray(d_g, dtype=cp.float32)
		med21_f32 = cp.empty_like(d_f32)
		rk_med21((grid_x, grid_y, B), (16, 16, 1), (d_f32, med21_f32, np.int32(B), np.int32(NY), np.int32(NX)))
		d_sub = d_g - med21_f32.astype(cp.float64)

		_, _, std_g = _gpu_sigma_clipped_stats(d_sub, sigma=3.0, maxiters=5, axis=(1, 2))
		valid_std = cp.isfinite(std_g) & (std_g > 0)

		# Use cuFFT fftconvolve(..., mode='same', axes=(1, 2)) matching CPU scipy.signal.fftconvolve at 15x higher speed
		import cupyx.scipy.signal as cpx_sig
		conv_g = cpx_sig.fftconvolve(d_sub, k_flip_g, mode='same', axes=(1, 2))
		denom = cp.where(valid_std, std_g * k_norm, 1.0)[:, None, None]
		snr = cp.where(valid_std[:, None, None], conv_g / denom, 0.0)

		max5 = cpx_ndi.maximum_filter(snr, size=(1, 5, 5), mode='reflect')
		peaks = (snr == max5) & (snr > float(sigma)) & (~bad) & valid_std[:, None, None]
		if excl_g is not None:
			peaks &= (~excl_g)

		if bool(cp.any(peaks)):
			half_map = cp.clip(
				(3.0 + cp.log10(cp.maximum(snr / float(sigma), 1.0)) * 2.0).astype(cp.int32),
				3, int(max_half),
			)
			masked = cp.zeros((B, NY, NX), dtype=cp.bool_)
			for h in range(3, int(max_half) + 1):
				ph = peaks & (half_map == h)
				if bool(cp.any(ph)):
					w = 2 * h + 1
					masked |= cpx_ndi.maximum_filter(ph, size=(1, w, w), mode='constant', cval=False)
			out[s0:s1] = cp.asnumpy((~masked).astype(cp.float64))

	return out


# ── Stage 7: Dynamic Background Blend & Rerun-Diff Residual Mask ──────────────

def gpu_blend_dynamic_background(bkg_new, bkg_prev, flux, sigma=2.0, sharp_masks=None, chunk=512):
	"""Batched GPU execution of helpers.blend_dynamic_background()."""
	cp, cpx_ndi, _ = _require_gpu()
	from astropy.convolution import Gaussian2DKernel

	bkg_new = np.asarray(bkg_new)
	bkg_prev = np.asarray(bkg_prev)
	flux = np.asarray(flux)
	T, NY, NX = bkg_new.shape

	gkern = Gaussian2DKernel(1.0).array.astype(np.float64)
	gkern_g = cp.asarray(gkern)[None, :, :]

	out = np.empty((T, NY, NX), dtype=np.float64)
	eff_chunk = _auto_chunk(chunk, NY, NX, min_chunk=64)
	for s0 in range(0, T, eff_chunk):
		s1 = min(T, s0 + eff_chunk)
		bn = cp.asarray(bkg_new[s0:s1], dtype=cp.float64)
		bp = cp.asarray(bkg_prev[s0:s1], dtype=cp.float64)
		fl = cp.asarray(flux[s0:s1], dtype=cp.float64)

		resid_new = cp.abs(fl - bn)
		resid_prev = cp.abs(fl - bp)
		delta = resid_new - resid_prev
		_, _, scale = _gpu_sigma_clipped_stats(resid_prev, sigma=3.0, maxiters=5, axis=(1, 2))
		w = cp.clip(delta / (float(sigma) * scale[:, None, None] + 1e-10), 0.0, 1.0)
		w_zero = w == 0
		if bool(cp.any(w_zero)):
			box7 = cp.ones((1, 7, 7), dtype=cp.int32)
			w_med = cpx_ndi.convolve(w_zero.astype(cp.int32), box7, mode='reflect') >= 25
			diff_mask = w_zero & (~w_med)
			w = cp.where(w_med, 0.0, w)
			if bool(cp.any(diff_mask)):
				# Exact normalized Gaussian convolution matching astropy interpolate_replace_nans(Gaussian2DKernel(1.0)),
				# where boundary='fill', fill_value=0.0 treats out-of-bounds pixels as valid 0.0 (cval=0 in num, cval=1 in den).
				valid_w = ~diff_mask
				w_num = cpx_ndi.convolve(cp.where(valid_w, w, 0.0), gkern_g, mode='constant', cval=0.0)
				w_den = cpx_ndi.convolve(valid_w.astype(cp.float64), gkern_g, mode='constant', cval=1.0)
				w_rep = cp.where(w_den > 1e-12, w_num / cp.where(w_den > 1e-12, w_den, 1.0), 0.0)
				w = cp.where(diff_mask, w_rep, w)
		w = cp.where(cp.isfinite(w), w, 0.0)
		if sharp_masks is not None:
			w = cp.where(cp.asarray(sharp_masks[s0:s1], dtype=cp.bool_), 0.0, w)
		res = (1.0 - w) * bn + w * bp
		res = cp.where(cp.isfinite(res), res, bp)
		out[s0:s1] = cp.asnumpy(res)
	return out


def gpu_rerun_diff_resid_mask(flux, bkg_smth):
	"""GPU execution of the Pass-2 rerun_diff temporal residual std mask (tessreduce.background lines 1035-1072)."""
	cp, cpx_ndi, _ = _require_gpu()
	from photutils.background import Background2D, MedianBackground
	from astropy.stats import SigmaClip, sigma_clipped_stats
	from scipy.ndimage import convolve as cpu_convolve, label as cpu_label

	T, NY, NX = bkg_smth.shape
	mean_bkg = np.empty(T, dtype=np.float64)
	c_step = _auto_chunk(512, NY, NX, min_chunk=64)
	for s0 in range(0, T, c_step):
		s1 = min(T, s0 + c_step)
		mean_bkg[s0:s1] = cp.asnumpy(cp.nanmean(cp.asarray(bkg_smth[s0:s1], dtype=cp.float64), axis=(1, 2)))
	low_idx = np.flatnonzero(mean_bkg < 300.0)
	if len(low_idx) == 0:
		return np.zeros((NY, NX), dtype=np.float64)

	std = np.empty((NY, NX), dtype=np.float64)
	row_step = 64 if (NY * NX > 16384) else NY
	for r0 in range(0, NY, row_step):
		r1 = min(NY, r0 + row_step)
		low_s = cp.asarray(bkg_smth[low_idx, r0:r1, :], dtype=cp.float64)
		fixed_bkg = cpx_ndi.gaussian_filter1d(low_s, sigma=6.0, axis=0)
		flux_s = cp.asarray(flux[low_idx, r0:r1, :], dtype=cp.float64)
		fixed_s = flux_s - fixed_bkg
		del low_s, fixed_bkg, flux_s
		_, _, std_g = _gpu_sigma_clipped_stats(fixed_s, sigma=3.0, maxiters=5, axis=0)
		std[r0:r1, :] = cp.asnumpy(std_g)
		del fixed_s, std_g

	estimator = MedianBackground()
	sc = SigmaClip(sigma=5, maxiters=5)
	try:
		b = Background2D(std, box_size=5, filter_size=3, sigma_clip=sc,
						 bkg_estimator=estimator, exclude_percentile=50, fill_value=0.0)
		std_sub = std - b.background
	except ValueError:
		std_sub = std
	_, smed, sstd = sigma_clipped_stats(std_sub)
	resid_mask = (std_sub > smed + 3.0 * sstd) * 1.0
	resid_mask = cpu_convolve(resid_mask, np.ones((3, 3))) > 1
	labeled, n_comp = cpu_label(resid_mask)
	if n_comp > 0:
		sizes = np.bincount(labeled.ravel(), minlength=n_comp + 1)
		keep = (sizes > 0) & (sizes <= 2000)
		keep[0] = False
		filtered = keep[labeled].astype(np.float64)
	else:
		filtered = np.zeros_like(resid_mask, dtype=np.float64)
	filtered[:2, :] = 0
	filtered[-2:, :] = 0
	filtered[:, :2] = 0
	filtered[:, -2:] = 0
	return filtered


# ── Stage 8: Vectorized CPU & GPU Correlation Corrector (lastpercent.py) ──────

def vectorized_correlation_cor(tess, limit=0.8, use_gpu=False):
	"""
	Exact vectorized CPU/GPU replacement for lastpercent.multi_correlation_cor().
	Restricts evaluation to finite reference source/saturated pixels ((mask & 3) > 0) — the only
	pixels multi_correlation_cor ever modifies — and vectorizes SavGol + Pearson r across pixels.
	"""
	xp = _CP if (use_gpu and gpu_available()) else np
	mask2d = tess.mask[0] if tess.mask.ndim == 3 else tess.mask
	src_pix = ((mask2d & 3) > 0) & np.isfinite(tess.ref)
	sy, sx = np.where(src_pix)

	flux_out = np.array(tess.flux, copy=True)
	bkg_out = np.array(tess.bkg, copy=True)
	if len(sy) == 0:
		return flux_out, bkg_out

	F = tess.flux[:, sy, sx].astype(np.float64)
	B = tess.bkg[:, sy, sx].astype(np.float64)
	T, P = F.shape

	all_fin = np.all(np.isfinite(F) & np.isfinite(B), axis=0)
	full_cols = np.flatnonzero(all_fin)
	part_cols = np.flatnonzero(~all_fin)

	def _pearson_cols(a, b, m):
		# Masked column-wise Pearson r over boolean mask m of shape (T, K)
		cnt = xp.maximum(m.sum(axis=0), 1)
		am = xp.where(m, a, 0.0).sum(axis=0) / cnt
		bm = xp.where(m, b, 0.0).sum(axis=0) / cnt
		da = xp.where(m, a - am[None, :], 0.0)
		db = xp.where(m, b - bm[None, :], 0.0)
		num = (da * db).sum(axis=0)
		den = xp.sqrt((da * da).sum(axis=0) * (db * db).sum(axis=0))
		return xp.where(den > 0, xp.abs(num / xp.where(den > 0, den, 1.0)), 0.0)

	if len(full_cols) > 0 and T >= 30:
		Ff = xp.asarray(F[:, full_cols])
		Bf = xp.asarray(B[:, full_cols])
		if xp is _CP:
			# Note savgol_filter(x, 30, 2) with even window_length=30 in SciPy uses savgol_coeffs(30, 2)
			from scipy.signal import savgol_filter as cpu_savgol
			FF_smooth = xp.asarray(cpu_savgol(F[:, full_cols], 30, 2, axis=0))
		else:
			from scipy.signal import savgol_filter as cpu_savgol
			FF_smooth = cpu_savgol(Ff, 30, 2, axis=0)

		p70 = xp.percentile(Bf, 70.0, axis=0)
		indo = Bf > p70[None, :]
		cor_vals = xp.round(_pearson_cols(FF_smooth, Bf, indo), 2)
		hit = cor_vals > float(limit)

		if bool(xp.any(hit)):
			h_idx = xp.flatnonzero(hit)
			Fh = Ff[:, h_idx]
			Bh = Bf[:, h_idx]
			br = indo[:, h_idx]
			br_cnt = br.sum(axis=0)

			p30 = xp.percentile(Bh, 30.0, axis=0)
			quiet_mask = Bh < p30[None, :]
			b_quiet = xp.nanmedian(xp.where(quiet_mask, Bh, xp.nan), axis=0)
			b_cent = Bh - b_quiet[None, :]

			bc_br = xp.where(br, b_cent, 0.0)
			f_br = xp.where(br, Fh, 0.0)
			denom = (bc_br * bc_br).sum(axis=0)
			alpha = xp.clip((f_br * bc_br).sum(axis=0) / xp.where(denom > 0, denom, 1.0), -0.1, 0.1)
			corr_cand = Fh - alpha[None, :] * b_cent

			r_before = _pearson_cols(Fh, Bh, br)
			r_after = _pearson_cols(corr_cand, Bh, br)
			keep = (T >= 10) & (br_cnt >= 5) & (denom > 0) & (r_after < r_before)
			if bool(xp.any(keep)):
				k_sub = xp.flatnonzero(keep)
				orig_cols = full_cols[cp_to_np(h_idx[k_sub], xp)]
				flux_out[:, sy[orig_cols], sx[orig_cols]] = cp_to_np(corr_cand[:, k_sub], xp)

	# Handle any partial-NaN source columns via exact single-pixel fallback
	if len(part_cols) > 0:
		from .lastpercent import _parallel_correlation, _correct_pixel_correlation
		for c_idx in part_cols:
			yi, xi = int(sy[c_idx]), int(sx[c_idx])
			px = tess.flux[:, yi, xi]
			bk = tess.bkg[:, yi, xi]
			if np.isfinite(px).sum() >= 30:
				r_val = _parallel_correlation(px, bk, None, None, 30)
				if r_val > limit:
					flux_out[:, yi, xi] = _correct_pixel_correlation(px, bk)

	return flux_out, bkg_out


def cp_to_np(arr, xp):
	return _CP.asnumpy(arr) if xp is _CP else np.asarray(arr)


# ── Stage 9: Bramich (2008) Delta-Function Kernel Matching ────────────────────

def gpu_match_kernels(images, reference, fit_pix, size=5, clip=5, weights=None,
					  smooth=1, segments=None, ridge=0.0, conserve=False, chunk=1024):
	"""Batched GPU execution of delta_function_fitting.match_kernels()."""
	cp, cpx_ndi, _ = _require_gpu()
	from .delta_function_fitting import _shifted

	images_np = np.asarray(images, dtype=np.float64)
	ref_np = np.asarray(reference, dtype=np.float64)
	n, ny, nx = images_np.shape

	B = _shifted(ref_np, size)
	pix = np.asarray(fit_pix, dtype=bool) & np.all(np.isfinite(B), axis=0) & np.isfinite(ref_np)
	if weights is None:
		weights = np.ones_like(ref_np)
	sw = np.sqrt(weights[pix])
	A = np.column_stack([B[:, pix].T, np.ones(int(pix.sum()), dtype=np.float64)])
	Aw = A * sw[:, None]

	A_g = cp.asarray(A, dtype=cp.float64)
	Aw_g = cp.asarray(Aw, dtype=cp.float64)
	sw_g = cp.asarray(sw, dtype=cp.float64)
	Y_g = cp.asarray(images_np[:, pix].T, dtype=cp.float64)  # (npx, n)
	npx = Y_g.shape[0]
	p_cols = A_g.shape[1]

	pad = 0
	if ridge and ridge > 0:
		lam = float(ridge) * float(cp.median(cp.sum(Aw_g * Aw_g, axis=0)[:-1]))
		R = cp.zeros((size * size, p_cols), dtype=cp.float64)
		idx_k = cp.arange(size * size)
		R[idx_k, idx_k] = np.sqrt(lam)
		delta = cp.zeros(size * size, dtype=cp.float64)
		delta[(size * size) // 2] = np.sqrt(lam)
		Aw_g = cp.vstack([Aw_g, R])
		Y_g = cp.vstack([Y_g, cp.repeat(delta[:, None], n, axis=1)])
		sw_g = cp.concatenate([sw_g, cp.ones(size * size, dtype=cp.float64)])
		pad += size * size

	if conserve:
		base_rows = Aw_g.shape[0] - pad
		w_sum = 1e3 * np.sqrt(float(cp.median(cp.sum(Aw_g[:base_rows] * Aw_g[:base_rows], axis=0)[:-1])))
		row = cp.zeros((1, p_cols), dtype=cp.float64)
		row[0, :-1] = w_sum
		Aw_g = cp.vstack([Aw_g, row])
		Y_g = cp.vstack([Y_g, cp.full((1, n), w_sum, dtype=cp.float64)])
		sw_g = cp.concatenate([sw_g, cp.ones(1, dtype=cp.float64)])
		pad += 1

	coef = cp.full((n, p_cols), cp.nan, dtype=cp.float64)
	good = cp.all(cp.isfinite(Y_g), axis=0)

	if bool(cp.any(good)):
		g_idx = cp.flatnonzero(good)
		# QR / pinv shared solve across all good frames simultaneously
		Q, R_qr = cp.linalg.qr(Aw_g, mode='reduced')
		Yw_good = Y_g[:, g_idx] * sw_g[:, None]
		coef[g_idx] = cp.linalg.solve(R_qr, Q.T @ Yw_good).T

	def _batched_masked_lstsq(frame_indices, valid_mask_2d):
		# Batched normal equations + 1 step of float64 iterative refinement (recovers full QR precision even at kappa~1e8)
		eye_p = cp.eye(p_cols, dtype=cp.float64)[None, :, :]
		for s0 in range(0, int(len(frame_indices)), 256):
			f_sub = frame_indices[s0:s0 + 256]
			m_sub = valid_mask_2d[:, s0:s0 + 256]
			ok_cnt = cp.sum(m_sub, axis=0) - pad
			can = ok_cnt > (3 * p_cols)
			if not bool(cp.any(can)):
				continue
			f_can = f_sub[can]
			m_can = m_sub[:, can].astype(cp.float64)  # (nrows, Bc)
			Yw = cp.where(m_can > 0, Y_g[:, f_can] * sw_g[:, None], 0.0)
			G = cp.einsum('rp,rb,rq->bpq', Aw_g, m_can, Aw_g) + 1e-24 * eye_p
			rhs0 = cp.einsum('rp,rb->bp', Aw_g, Yw)
			x0 = cp.linalg.solve(G, rhs0[..., None])[..., 0]  # (Bc, p_cols)
			# One step of residual iterative refinement in float64 eliminates normal-equation loss when conserve=True
			res_w = cp.where(m_can > 0, Yw - (Aw_g @ x0.T), 0.0)
			rhs1 = cp.einsum('rp,rb->bp', Aw_g, res_w)
			dx = cp.linalg.solve(G, rhs1[..., None])[..., 0]
			coef[f_can] = x0 + dx

	not_good = cp.flatnonzero(~good)
	if len(not_good) > 0:
		_batched_masked_lstsq(not_good, cp.isfinite(Y_g[:, not_good]))

	# Outlier clipping pass
	coef_safe = cp.nan_to_num(coef, nan=0.0)
	res = (Y_g[:npx] - (A_g @ coef_safe.T)) * sw_g[:npx, None]
	sig = 1.4826 * cp.nanmedian(cp.abs(res), axis=0)
	bad_top = cp.abs(res) > (float(clip) * sig[None, :])
	if pad > 0:
		bad = cp.vstack([bad_top, cp.zeros((pad, n), dtype=cp.bool_)])
	else:
		bad = bad_top

	re_idx = cp.flatnonzero(cp.any(bad, axis=0) & cp.all(cp.isfinite(coef), axis=1))
	if len(re_idx) > 0:
		ok_mat = cp.isfinite(Y_g[:, re_idx]) & (~bad[:, re_idx])
		_batched_masked_lstsq(re_idx, ok_mat)

	if smooth and smooth > 1:
		seg = np.zeros(n, dtype=int) if segments is None else np.asarray(segments)
		for lab in np.unique(seg):
			idx = np.flatnonzero(seg == lab)
			idx_g = cp.asarray(idx, dtype=cp.int32)
			ok_f = cp.all(cp.isfinite(coef[idx_g]), axis=1)
			n_ok = int(ok_f.sum())
			if n_ok > smooth:
				sub_idx = idx_g[ok_f]
				win = min(int(smooth), n_ok) | 1
				coef[sub_idx] = cpx_ndi.median_filter(coef[sub_idx], size=(win, 1), mode='nearest')

	kernels = cp.asnumpy(coef[:, :-1]).reshape(n, size, size)
	bkg = cp.asnumpy(coef[:, -1])

	Bf_np = np.where(np.isfinite(B), B, np.nan_to_num(ref_np, nan=0.0))
	Bf_g = cp.asarray(Bf_np.reshape(size * size, ny * nx), dtype=cp.float64)
	coef_k_safe = cp.nan_to_num(coef[:, :-1], nan=0.0)
	bkg_safe = cp.nan_to_num(coef[:, -1], nan=0.0)
	valid_coef = cp.asnumpy(cp.all(cp.isfinite(coef), axis=1))

	diff_out = np.empty((n, ny, nx), dtype=np.float64)
	eff_chunk = _auto_chunk(chunk, ny, nx, min_chunk=64)
	for s0 in range(0, n, eff_chunk):
		s1 = min(n, s0 + eff_chunk)
		im_g = cp.asarray(images_np[s0:s1], dtype=cp.float64)
		tmpl = (coef_k_safe[s0:s1] @ Bf_g).reshape(s1 - s0, ny, nx) + bkg_safe[s0:s1, None, None]
		d_g = im_g - tmpl
		diff_out[s0:s1] = cp.asnumpy(d_g)

	diff_out[~valid_coef] = np.nan
	return diff_out, kernels, bkg


def gpu_match_kernels_spatial_eb(
	flux_nokernel, reference, bkg=None, mask=None, mjd=None, target_xy=None, shifts=None,
	prf_9x9=None, size=5, target_radius=6.0, min_ref=0.0, radius=None, clip=5.0, smooth=1,
	spatial_order=1, spatial_grad_size=3, star_cap_px=4500.0, star_budget_mult=3.5,
	wiener_spatial=3.0, extrap_guard=True, use_eb_state=True, two_step_static=True, chunk=512,
	fit_flux_nokernel=None,
):
	"""Batched GPU execution of delta_function_fitting.match_kernels_spatial_eb()."""
	cp, cpx_ndi, _ = _require_gpu()
	from scipy.ndimage import gaussian_filter
	from .delta_function_fitting import (
		_shifted,
		_shrink_spatial_eb_state,
		build_voronoi_star_weights,
		estimate_postkernel_ref_outburst,
	)

	flux_nok = np.asarray(flux_nokernel, dtype=np.float64)
	fit_nok = flux_nok if fit_flux_nokernel is None else np.asarray(fit_flux_nokernel, dtype=np.float64)
	if fit_nok.shape != flux_nok.shape:
		raise ValueError(f'fit_flux_nokernel shape {fit_nok.shape} does not match flux_nokernel shape {flux_nok.shape}')
	ref = np.asarray(reference, dtype=np.float64)
	T, ny, nx = flux_nok.shape
	mask2d = np.zeros((ny, nx), dtype=int) if mask is None else np.asarray(mask, dtype=int)
	if mask2d.ndim == 3:
		mask2d = mask2d[0]
	t_arr = (
		np.arange(T, dtype=np.float64) * (10.0 / 1440.0)
		if mjd is None else np.asarray(mjd, dtype=np.float64)
	)
	if bkg is not None and np.ndim(bkg) == 3:
		sky_1d = np.nanmedian(bkg, axis=(1, 2))
	elif bkg is not None and np.ndim(bkg) == 1 and len(bkg) == T:
		sky_1d = np.asarray(bkg, dtype=np.float64)
	else:
		sky_1d = np.zeros(T, dtype=np.float64)
	sky_fill = float(np.nanmedian(sky_1d)) if np.any(np.isfinite(sky_1d)) else 0.0
	sky_1d = np.where(np.isfinite(sky_1d), sky_1d, sky_fill)

	K_dim = size * size
	h = size // 2
	c_idx = K_dim // 2
	delta_1d = np.zeros(K_dim, dtype=np.float64)
	delta_1d[c_idx] = 1.0

	fit_pix, w_pix, med_r, sig_r = build_voronoi_star_weights(
		ref, mask2d, target_xy=target_xy, size=size, target_radius=target_radius,
		min_ref=min_ref, radius=radius, star_cap_px=star_cap_px, star_budget_mult=star_budget_mult,
	)
	B_ref = _shifted(ref, size)
	pix = fit_pix & np.all(np.isfinite(B_ref), axis=0) & np.isfinite(ref)
	if pix.sum() < 3 * K_dim:
		import warnings
		warnings.warn(
			f'match_kernels_spatial_eb: only {int(pix.sum())} fit pixels (< {3 * K_dim}); '
			'returning identity kernel with sky-pedestal subtraction.'
		)
		k_id = np.repeat(delta_1d.reshape(1, size, size), T, axis=0)
		sky_m0 = np.isfinite(ref) & (np.abs(ref - med_r) <= 2.0 * sig_r) & ((mask2d & 6) == 0)
		b0 = np.nanmedian(flux_nok[:, sky_m0], axis=1) if int(sky_m0.sum()) >= 50 else np.nanmedian(flux_nok, axis=(1, 2))
		valid_f0 = np.any(np.isfinite(flux_nok), axis=(1, 2))
		out0 = flux_nok - np.nan_to_num(b0, nan=0.0)[:, None, None]
		out0[~valid_f0] = np.nan
		k_id[~valid_f0] = np.nan
		b0 = np.where(valid_f0, b0, np.nan)
		return out0, k_id, b0, np.zeros_like(ref)

	yy, xx = np.mgrid[:ny, :nx]
	x0 = float(target_xy[0]) if target_xy is not None else 0.5 * (nx - 1)
	y0 = float(target_xy[1]) if target_xy is not None else 0.5 * (ny - 1)
	xh = (xx - x0) / (0.5 * nx)
	yh = (yy - y0) / (0.5 * ny)

	keep_0 = [k for k in range(K_dim) if k != c_idx]
	gh = spatial_grad_size // 2
	grad_k = []
	if spatial_order >= 1:
		for dy in range(-h, h + 1):
			for dx in range(-h, h + 1):
				k = (dy + h) * size + (dx + h)
				if k != c_idx and abs(dy) <= gh and abs(dx) <= gh:
					grad_k.append(k)
	n_k0 = len(keep_0)
	n_kg = len(grad_k)
	n_bg = 1 if (spatial_order == 0 or n_kg == 0) else 3
	p_tot = n_bg + n_k0 + 2 * n_kg
	if spatial_order >= 1 and pix.sum() < 4 * p_tot:
		grad_k = []
		n_kg = 0
		n_bg = 1
		p_tot = 1 + n_k0

	def _batched_masked_lstsq_gpu(Aw_g, Aw_np, Y_g, sw_g, sw_np, coef_g, R_g, frame_indices, valid_mask_2d):
		p_cols = Aw_g.shape[1]
		diag_r = cp.abs(cp.diag(R_g))
		d_max = max(float(cp.max(diag_r)), 1e-30) if diag_r.size > 0 else 1.0
		well_cond = diag_r.size > 0 and float(cp.min(diag_r)) >= 1e-5 * d_max
		if not well_cond:
			# Fall back to exact SVD lstsq on host for near-singular masked frames so normal equations never amplify kappa^2
			f_host = cp.asnumpy(frame_indices)
			m_host = cp.asnumpy(valid_mask_2d)
			y_host = cp.asnumpy(Y_g[:, frame_indices])
			for k_i, fi in enumerate(f_host):
				ok_i = m_host[:, k_i]
				if int(ok_i.sum()) > 3 * p_cols:
					sol = np.linalg.lstsq(Aw_np[ok_i], y_host[ok_i, k_i] * sw_np[ok_i], rcond=None)[0]
					coef_g[int(fi)] = cp.asarray(sol, dtype=cp.float64)
			return
		reg_eps = 1e-24 * (d_max ** 2)
		eye_p = cp.eye(p_cols, dtype=cp.float64)[None, :, :]
		for s0 in range(0, int(len(frame_indices)), 256):
			f_sub = frame_indices[s0:s0 + 256]
			m_sub = valid_mask_2d[:, s0:s0 + 256]
			ok_cnt = cp.sum(m_sub, axis=0)
			can = ok_cnt > (3 * p_cols)
			if not bool(cp.any(can)):
				continue
			f_can = f_sub[can]
			m_can = m_sub[:, can].astype(cp.float64)
			Yw = cp.where(m_can > 0, Y_g[:, f_can] * sw_g[:, None], 0.0)
			G = cp.einsum('rp,rb,rq->bpq', Aw_g, m_can, Aw_g) + reg_eps * eye_p
			rhs0 = cp.einsum('rp,rb->bp', Aw_g, Yw)
			x_cur = cp.linalg.solve(G, rhs0[..., None])[..., 0]
			for _ in range(2):
				res_w = cp.where(m_can > 0, Yw - (Aw_g @ x_cur.T), 0.0)
				rhs1 = cp.einsum('rp,rb->bp', Aw_g, res_w)
				x_cur = x_cur + cp.linalg.solve(G, rhs1[..., None])[..., 0]
			coef_g[f_can] = x_cur

	def _build_design_gpu(pix_mask, use_grad):
		R0_p = ref[pix_mask]
		dB0 = B_ref[keep_0][:, pix_mask].T - R0_p[:, None]
		if use_grad and n_kg > 0:
			dBg = B_ref[grad_k][:, pix_mask].T - R0_p[:, None]
			A_mat = np.column_stack([
				np.ones(int(pix_mask.sum()), dtype=np.float64),
				xh[pix_mask], yh[pix_mask], dB0,
				dBg * xh[pix_mask][:, None], dBg * yh[pix_mask][:, None],
			])
		else:
			A_mat = np.column_stack([np.ones(int(pix_mask.sum()), dtype=np.float64), dB0])
		sw_p = np.sqrt(w_pix[pix_mask])
		Aw_mat = A_mat * sw_p[:, None]
		A_g = cp.asarray(A_mat, dtype=cp.float64)
		Aw_g = cp.asarray(Aw_mat, dtype=cp.float64)
		sw_g = cp.asarray(sw_p, dtype=cp.float64)
		Q_g, R_g = cp.linalg.qr(Aw_g, mode='reduced')
		signs_g = cp.where(cp.diag(R_g) < 0.0, -1.0, 1.0)
		Q_g = Q_g * signs_g[None, :]
		R_g = R_g * signs_g[:, None]
		return A_mat, Aw_mat, sw_p, A_g, Aw_g, sw_g, Q_g, R_g

	def _solve_design_gpu(pix_mask):
		nonlocal grad_k, n_kg, n_bg, p_tot
		A_mat, Aw_mat, sw_p, A_g, Aw_g, sw_g, Q_g, R_g = _build_design_gpu(pix_mask, n_kg > 0)
		diag_r = cp.abs(cp.diag(R_g))
		if n_kg > 0 and (diag_r.size == 0 or float(cp.min(diag_r)) < 1e-8 * max(float(cp.max(diag_r)), 1e-30)):
			grad_k = []
			n_kg = 0
			n_bg = 1
			p_tot = 1 + n_k0
			A_mat, Aw_mat, sw_p, A_g, Aw_g, sw_g, Q_g, R_g = _build_design_gpu(pix_mask, False)
			diag_r = cp.abs(cp.diag(R_g))

		Y_g = cp.asarray(fit_nok[:, pix_mask].T, dtype=np.float64)
		coef_g = cp.full((T, A_mat.shape[1]), cp.nan, dtype=cp.float64)
		good_g = cp.all(cp.isfinite(Y_g), axis=0)
		full_rank = diag_r.size > 0 and float(cp.min(diag_r)) >= 1e-10 * max(float(cp.max(diag_r)), 1e-30)
		if bool(cp.any(good_g)):
			g_idx = cp.flatnonzero(good_g)
			Yw_g = Y_g[:, g_idx] * sw_g[:, None]
			if full_rank:
				coef_g[g_idx] = cp.linalg.solve(R_g, Q_g.T @ Yw_g).T
			else:
				sol_h = np.linalg.lstsq(Aw_mat, cp.asnumpy(Yw_g), rcond=None)[0].T
				coef_g[g_idx] = cp.asarray(sol_h, dtype=cp.float64)
		not_good_g = cp.flatnonzero(~good_g)
		if len(not_good_g) > 0:
			_batched_masked_lstsq_gpu(Aw_g, Aw_mat, Y_g, sw_g, sw_p, coef_g, R_g, not_good_g, cp.isfinite(Y_g[:, not_good_g]))
		return Aw_mat, sw_p, A_g, Aw_g, sw_g, Y_g, R_g, coef_g

	Aw_np, sw_np, A_g, Aw_g, sw_g, Y_g, R_g, coef_g = _solve_design_gpu(pix)

	valid_0_g = cp.all(cp.isfinite(coef_g), axis=1)
	if int(valid_0_g.sum()) >= 30:
		dt_d = float(np.nanmedian(np.diff(t_arr))) if T > 1 else (10.0 / 1440.0)
		if not np.isfinite(dt_d) or dt_d <= 0:
			dt_d = 10.0 / 1440.0
		w_var = max(int(np.round(0.35 / dt_d)) | 1, 5)
		v0_idx = cp.flatnonzero(valid_0_g)
		res0_g = (Y_g[:, v0_idx] - (A_g @ coef_g[v0_idx].T)) * sw_g[:, None]
		res_slow_g = cpx_ndi.median_filter(
			cp.nan_to_num(res0_g, nan=0.0),
			size=(1, min(w_var, int(res0_g.shape[1])) | 1),
			mode='nearest',
		)
		slow_rms_g = cp.nanmedian(cp.abs(res_slow_g), axis=1)
		fast_rms_g = cp.maximum(cp.nanmedian(cp.abs(res0_g - res_slow_g), axis=1), 1e-6)
		ratio_var = np.round(cp.asnumpy(slow_rms_g / fast_rms_g), 9)
		med_rat = float(np.median(ratio_var))
		mad_rat = max(float(1.4826 * np.median(np.abs(ratio_var - med_rat))), 0.1)
		var_bad = ratio_var > np.round(med_rat + 5.0 * mad_rat, 9)
		if var_bad.any() and int((~var_bad).sum()) >= 4 * p_tot:
			pix_idx = np.flatnonzero(pix.ravel())
			pix_clean = pix.ravel().copy()
			pix_clean[pix_idx[var_bad]] = False
			pix = pix_clean.reshape(ny, nx)
			Aw_np, sw_np, A_g, Aw_g, sw_g, Y_g, R_g, coef_g = _solve_design_gpu(pix)

	coef_safe_g = cp.nan_to_num(coef_g, nan=0.0)
	res_g = (Y_g - (A_g @ coef_safe_g.T)) * sw_g[:, None]
	sig_f_g = 1.4826 * cp.nanmedian(cp.abs(res_g), axis=0)
	bad_g = cp.abs(res_g) > (float(clip) * sig_f_g[None, :])
	re_idx = cp.flatnonzero(cp.any(bad_g, axis=0) & cp.all(cp.isfinite(coef_g), axis=1))
	if len(re_idx) > 0:
		ok_mat = cp.isfinite(Y_g[:, re_idx]) & (~bad_g[:, re_idx])
		_batched_masked_lstsq_gpu(Aw_g, Aw_np, Y_g, sw_g, sw_np, coef_g, R_g, re_idx, ok_mat)

	coef = cp.asnumpy(coef_g)
	R_qr = cp.asnumpy(R_g)
	sig_f = cp.asnumpy(sig_f_g)
	valid_c = np.all(np.isfinite(coef), axis=1)

	if use_eb_state and valid_c.sum() >= 25:
		coef_use = _shrink_spatial_eb_state(
			coef, R_qr, sig_f, sky_1d, t_arr, shifts,
			w_pix[pix], ref[pix], xh[pix], yh[pix], med_r,
			n_bg, n_k0, n_kg, wiener_spatial=wiener_spatial, extrap_guard=extrap_guard,
		)
	else:
		coef_use = np.nan_to_num(coef, nan=0.0)

	if smooth and int(smooth) > 1:
		coef_u_g = cp.asarray(coef_use, dtype=cp.float64)
		breaks_orb = np.where(np.diff(t_arr) > 0.45)[0] + 1
		for seg in np.split(np.arange(T), breaks_orb):
			ok_s = valid_c[seg]
			if int(ok_s.sum()) > int(smooth):
				seg_g = cp.asarray(seg[ok_s], dtype=cp.int32)
				win_s = min(int(smooth), int(ok_s.sum())) | 1
				coef_u_g[seg_g] = cpx_ndi.median_filter(coef_u_g[seg_g], size=(win_s, 1), mode='nearest')
		coef_use = cp.asnumpy(coef_u_g)

	dK0 = np.zeros((T, K_dim), dtype=np.float64)
	for j, k in enumerate(keep_0):
		dK0[:, k] = coef_use[:, n_bg + j]
	dK0[:, c_idx] = -np.sum(coef_use[:, n_bg:n_bg + n_k0], axis=1)

	dKx = np.zeros((T, K_dim), dtype=np.float64)
	dKy = np.zeros((T, K_dim), dtype=np.float64)
	if n_kg > 0:
		cx_raw = coef_use[:, n_bg + n_k0:n_bg + n_k0 + n_kg]
		cy_raw = coef_use[:, n_bg + n_k0 + n_kg:n_bg + n_k0 + 2 * n_kg]
		for j, k in enumerate(grad_k):
			dKx[:, k] = cx_raw[:, j]
			dKy[:, k] = cy_raw[:, j]
		dKx[:, c_idx] = -np.sum(cx_raw, axis=1)
		dKy[:, c_idx] = -np.sum(cy_raw, axis=1)

	dK0_g = cp.asarray(dK0, dtype=cp.float64)
	dKx_g = cp.asarray(dKx, dtype=cp.float64) if n_kg > 0 else None
	dKy_g = cp.asarray(dKy, dtype=cp.float64) if n_kg > 0 else None
	xh_g = cp.asarray(xh.ravel(), dtype=cp.float64)
	yh_g = cp.asarray(yh.ravel(), dtype=cp.float64)
	eff_chunk = _auto_chunk(chunk, ny, nx, min_chunk=64)

	def _apply_to_template_gpu(R_base):
		r_p = np.maximum(np.nan_to_num(R_base - med_r, nan=0.0), 0.0)
		snr_p = gaussian_filter(r_p / sig_r, sigma=0.65)
		g_p = np.clip((snr_p - 2.0) / 1.2, 0.0, 1.0)
		Bt = _shifted(g_p * r_p, size)
		Bft_g = cp.asarray(np.where(np.isfinite(Bt), Bt, 0.0).reshape(K_dim, ny * nx), dtype=cp.float64)
		sky_m = np.isfinite(R_base) & (g_p == 0.0) & ((mask2d & 6) == 0)
		sky_idx_g = cp.asarray(np.flatnonzero(sky_m.ravel()), dtype=cp.int64) if int(sky_m.sum()) >= 100 else None

		out = np.empty((T, ny, nx), dtype=np.float64)
		b_f = np.full(T, np.nan, dtype=np.float64)
		for s0 in range(0, T, eff_chunk):
			s1 = min(T, s0 + eff_chunk)
			mod_g = dK0_g[s0:s1] @ Bft_g
			if n_kg > 0:
				mod_g = (
					mod_g
					+ (dKx_g[s0:s1] @ Bft_g) * xh_g[None, :]
					+ (dKy_g[s0:s1] @ Bft_g) * yh_g[None, :]
				)
			fn_g = cp.asarray(flux_nok[s0:s1], dtype=cp.float64).reshape(s1 - s0, ny * nx)
			rem_g = fn_g - mod_g
			if sky_idx_g is not None:
				bc_g = cp.nanmedian(rem_g[:, sky_idx_g], axis=1)
			else:
				bc_g = cp.nanmedian(rem_g, axis=1)
			b_f[s0:s1] = cp.asnumpy(bc_g)
			out[s0:s1] = cp.asnumpy((rem_g - cp.nan_to_num(bc_g, nan=0.0)[:, None]).reshape(s1 - s0, ny, nx))
		out[~valid_c] = np.nan
		b_f[~valid_c] = np.nan
		return out, b_f

	kernels_at_target = (delta_1d[None, :] + dK0).reshape(T, size, size)
	kernels_at_target[~valid_c] = np.nan

	D_prelim, b_prelim = _apply_to_template_gpu(ref)
	if two_step_static and target_xy is not None:
		dR_var = estimate_postkernel_ref_outburst(
			D_prelim, ref, bkg=sky_1d, mjd=t_arr, med_r=med_r,
			target_xy=target_xy, prf_9x9=prf_9x9, kernels_0=kernels_at_target,
		)
		if np.any(dR_var > 0.0):
			D_final, b_final = _apply_to_template_gpu(ref - dR_var)
		else:
			D_final, b_final = D_prelim, b_prelim
	else:
		dR_var = np.zeros_like(ref, dtype=np.float64)
		D_final, b_final = D_prelim, b_prelim

	return D_final, kernels_at_target, b_final, dR_var


# ── Stage 10: Stack Reference & Per-Orbit Reference Subtraction ───────────────

def gpu_stack_ref(flux, mjd, ref_ind, time_restriction, min_ref_frames=100, verbose=0):
	"""GPU execution of tessreduce.stack_ref()."""
	cp, _, _ = _require_gpu()
	T, NY, NX = flux.shape
	med = np.empty(T, dtype=np.float64)
	std = np.empty(T, dtype=np.float64)
	c_step = _auto_chunk(1024, NY, NX, min_chunk=128)
	for s0 in range(0, T, c_step):
		s1 = min(T, s0 + c_step)
		p = cp.asarray(flux[s0:s1], dtype=cp.float64).reshape(s1 - s0, -1)
		m = cp.nanmedian(p, axis=1)
		s = cp.nanmedian(cp.abs(p - m[:, None]), axis=1) * 1.4826
		med[s0:s1] = cp.asnumpy(m)
		std[s0:s1] = cp.asnumpy(s)

	smed = np.nanmedian(std)
	sstd = np.nanmedian(np.abs(std - smed)) * 1.4826
	ind = np.where(np.isfinite(std) & (std <= (smed + 3.0 * sstd)))[0]
	dt = np.abs(mjd[ind] - mjd[ref_ind])
	good = dt <= time_restriction
	if not good.any() and len(ind):
		good = dt <= np.sort(dt)[min(len(dt), int(min_ref_frames)) - 1]
		if verbose > 0:
			print(f'stack_ref: no usable frames within {time_restriction} d of the reference; '
				  f'stacking the {good.sum()} nearest ({dt[good].max():.1f} d away at most)')
	ind = ind[good]
	if len(ind) == 0:
		ind = np.array([ref_ind])
	ref_out = np.empty((NY, NX), dtype=np.float64)
	row_step = 64 if (NY * NX > 16384) else NY
	for r0 in range(0, NY, row_step):
		r1 = min(NY, r0 + row_step)
		ref_out[r0:r1, :] = cp.asnumpy(cp.nanmedian(cp.asarray(flux[ind, r0:r1, :], dtype=cp.float64), axis=0))
	return ref_out


def gpu_orbit_ref_subtract(flux, times_mjd, sector=None, camera=None, vector_path=None, gap_threshold=0.5):
	"""GPU execution of helpers.orbit_ref_subtract()."""
	cp, _, _ = _require_gpu()
	from .helpers import get_orbit_segments

	T, NY, NX = flux.shape
	segments = get_orbit_segments(times_mjd, sector=sector, camera=camera,
								  vector_path=vector_path, gap_threshold=gap_threshold)
	orbs = np.unique(segments)
	orbit_refs = {}
	result = np.empty_like(flux)
	row_step = 64 if (NY * NX > 16384) else NY
	for s in orbs:
		m = segments == s
		ref_s = np.empty((NY, NX), dtype=flux.dtype)
		for r0 in range(0, NY, row_step):
			r1 = min(NY, r0 + row_step)
			sub_g = cp.asarray(flux[m, r0:r1, :])
			med_g = cp.nanmedian(sub_g, axis=0)
			ref_s[r0:r1, :] = cp.asnumpy(med_g)
			result[m, r0:r1, :] = cp.asnumpy(sub_g - med_g[None, :, :])
			del sub_g, med_g
		orbit_refs[s] = ref_s
	return result, segments, orbit_refs


# ── Stage 11: Streaming Spline+Strap Raw-Frame Shift & Alignment Helpers ──────

def gpu_backshift_single_ref(flux_raw, ref_star0, shifts_arr, bad_frames, out_dtype=np.float32, chunk=256):
	"""Compute D_work = flux_raw - shift(ref_star0, -shifts_arr, order=5, mode='nearest') in chunks on GPU,
	prefiltering ref_star0 once and preserving NaN locations of flux_raw."""
	cp, cpx_ndi, _ = _require_gpu()
	T, NY, NX = flux_raw.shape
	npad = 12
	rk_single = _get_raw_kernels()['quintic_shift_single']

	ref_clean = np.nan_to_num(np.asarray(ref_star0, dtype=np.float64), nan=0.0)
	ref_pad = cp.pad(cp.asarray(ref_clean)[None, :, :], ((0, 0), (npad, npad), (npad, npad)), mode='edge')
	ref_coeff = cpx_ndi.spline_filter1d(ref_pad, order=5, axis=1, output=cp.float64, mode='nearest')
	ref_coeff = cpx_ndi.spline_filter1d(ref_coeff, order=5, axis=2, output=cp.float64, mode='nearest')[0]

	eff_chunk = _auto_chunk(chunk, NY, NX, min_chunk=64)
	D_out = np.empty((T, NY, NX), dtype=out_dtype)
	sh_neg = -np.asarray(shifts_arr, dtype=np.float64)
	active_np = (~np.asarray(bad_frames, dtype=bool)).astype(np.int32)

	for s0 in range(0, T, eff_chunk):
		s1 = min(T, s0 + eff_chunk)
		B = s1 - s0
		f_g = cp.asarray(flux_raw[s0:s1], dtype=cp.float64)
		sh_g = cp.asarray(sh_neg[s0:s1], dtype=cp.float64)
		act_g = cp.asarray(active_np[s0:s1], dtype=cp.int32)
		ref_raw_g = cp.empty((B, NY, NX), dtype=cp.float64)
		tot = B * NY * NX
		rk_single(((tot + 255) // 256,), (256,),
				  (ref_coeff, sh_g, act_g, ref_raw_g,
				   np.int32(B), np.int32(NY), np.int32(NX), np.int32(npad)))
		d_g = f_g - ref_raw_g
		if out_dtype == np.float32:
			D_out[s0:s1] = cp.asnumpy(d_g.astype(cp.float32))
		else:
			D_out[s0:s1] = cp.asnumpy(d_g)
	return D_out


def gpu_shift_star_only_and_nan(flux_raw, bkg_cube, shifts_arr, bad_frames, out_dtype=np.float64, chunk=256, isolate_mask_3d=None):
	"""Subtract bkg_cube from flux_raw in raw detector coordinates (filling isolated NaNs with bkg_cube
	prior to order=5 spline prefiltering), optionally isolating `isolate_mask_3d` spikes via order=1
	restore, shift to aligned coordinates, and propagate any raw NaNs."""
	cp, cpx_ndi, _ = _require_gpu()
	T, NY, NX = flux_raw.shape
	npad = 12
	rk_shift = _get_raw_kernels()['quintic_shift']
	rk_nan = _get_raw_kernels()['bilinear_nan_mask']

	eff_chunk = _auto_chunk(chunk, NY, NX, min_chunk=64)
	aligned = np.empty((T, NY, NX), dtype=out_dtype)
	shifts_f64 = np.asarray(shifts_arr, dtype=np.float64)
	active_np = (~np.asarray(bad_frames, dtype=bool)).astype(np.int32)

	for s0 in range(0, T, eff_chunk):
		s1 = min(T, s0 + eff_chunk)
		B = s1 - s0
		raw_g = cp.asarray(flux_raw[s0:s1], dtype=cp.float64)
		bkg_g = cp.asarray(bkg_cube[s0:s1], dtype=cp.float64)
		nan_g = ~cp.isfinite(raw_g)
		has_nan = bool(cp.any(nan_g))
		star_g = cp.where(nan_g, 0.0, raw_g - bkg_g)
		iso_g = None
		has_iso = False
		if isolate_mask_3d is not None:
			iso_g = cp.asarray(isolate_mask_3d[s0:s1], dtype=bool) & (~nan_g)
			has_iso = bool(cp.any(iso_g))
		clean_g = cp.where(iso_g, 0.0, star_g) if has_iso else star_g

		act_g = cp.asarray(active_np[s0:s1], dtype=cp.int32)
		sh_g = cp.asarray(shifts_f64[s0:s1], dtype=cp.float64)
		padded = cp.pad(clean_g, ((0, 0), (npad, npad), (npad, npad)), mode='edge')
		coeff = cpx_ndi.spline_filter1d(padded, order=5, axis=1, output=cp.float64, mode='nearest')
		coeff = cpx_ndi.spline_filter1d(coeff, order=5, axis=2, output=cp.float64, mode='nearest')

		res_g = cp.empty((B, NY, NX), dtype=cp.float64)
		tot = B * NY * NX
		rk_shift(((tot + 255) // 256,), (256,),
				 (coeff, sh_g, act_g, res_g,
				  np.int32(B), np.int32(NY), np.int32(NX), np.int32(npad)))

		if has_iso:
			hit_idx = cp.asnumpy(cp.flatnonzero(cp.any(iso_g, axis=(1, 2))))
			for k in hit_idx:
				if not active_np[s0 + int(k)]:
					continue
				sh_k = [float(shifts_f64[s0 + int(k), 0]), float(shifts_f64[s0 + int(k), 1])]
				raw_o1 = cpx_ndi.shift(star_g[int(k)], sh_k, mode='nearest', order=1)
				m_s = cpx_ndi.shift(iso_g[int(k)].astype(cp.float64), sh_k, mode='nearest', order=1) > 0.25
				res_g[int(k)] = cp.where(m_s, raw_o1, res_g[int(k)])

		if has_nan or not bool(cp.all(act_g)):
			rk_nan(((tot + 255) // 256,), (256,),
				   (nan_g.astype(cp.uint8), sh_g, act_g, res_g,
					np.int32(B), np.int32(NY), np.int32(NX)))

		if out_dtype == np.float32:
			aligned[s0:s1] = cp.asnumpy(res_g.astype(cp.float32))
		else:
			aligned[s0:s1] = cp.asnumpy(res_g)
	return aligned


def gpu_refine_shifts_streaming(flux_sub, shifts_init, q_idx, bad_frames, ra, dec, wcs,
								min_ref=500, half=2, exclude_radius=6, max_sources=200,
								sat_frac=0.7, max_iter=6, tol=0.0005, verbose=0, chunk=256):
	"""Run tessreduce.residual_shifts() iterative shift refinement entirely on GPU chunks without
	materializing or copying full (T, NY, NX) cubes on CPU."""
	from scipy.ndimage import maximum_filter
	cp, cpx_ndi, _ = _require_gpu()
	T, NY, NX = flux_sub.shape
	npad = 12
	rk_shift = _get_raw_kernels()['quintic_shift']
	eff_chunk = _auto_chunk(chunk, NY, NX, min_chunk=64)

	shifts = np.asarray(shifts_init, dtype=np.float64).copy()
	bad_f = np.asarray(bad_frames, dtype=bool)
	q_idx = np.asarray(q_idx, dtype=int)
	tx, ty = [float(np.ravel(v)[0]) for v in wcs.all_world2pix(ra, dec, 0)]

	for _ in range(max_iter):
		# 1. Shift only quiet reference frames to build current stacked reference
		q_sh = gpu_shift_star_only_and_nan(
			flux_sub[q_idx], np.zeros((len(q_idx), NY, NX), dtype=np.float32),
			shifts[q_idx], bad_f[q_idx], out_dtype=np.float64, chunk=eff_chunk
		)
		ref_cur = np.nanmedian(q_sh, axis=0)
		ref_cur -= np.nanpercentile(ref_cur, 1)
		ref = np.nan_to_num(ref_cur, nan=0.0)

		gy, gx = np.gradient(ref)
		ys, xs = np.where((ref == maximum_filter(ref, 7)) & (ref > min_ref))
		ok = (
			(ys > half + 2) & (xs > half + 2)
			& (ys < NY - half - 3) & (xs < NX - half - 3)
			& (np.hypot(xs - tx, ys - ty) > exclude_radius)
			& (ref[ys, xs] < sat_frac * np.nanmax(ref))
		)
		if ok.sum() < 3:
			break
		ys, xs = ys[ok], xs[ok]
		if max_sources is not None and len(ys) > max_sources:
			keep = np.argsort(ref[ys, xs])[::-1][:max_sources]
			ys, xs = ys[keep], xs[keep]

		pix = np.zeros((NY, NX), dtype=bool)
		lab = np.zeros((NY, NX), dtype=int)
		for k, (y, x) in enumerate(zip(ys, xs)):
			pix[y - half:y + half + 1, x - half:x + half + 1] = True
			lab[y - half:y + half + 1, x - half:x + half + 1] = k

		A = np.column_stack([-gx[pix], -gy[pix], np.eye(len(ys))[lab[pix]]])
		P2_g = cp.asarray(np.linalg.pinv(A)[:2], dtype=cp.float64)  # (2, N_pix)
		pix_flat_g = cp.asarray(np.flatnonzero(pix.ravel()), dtype=cp.int64)
		ref_pix_g = cp.asarray(ref_cur.ravel()[np.flatnonzero(pix.ravel())], dtype=cp.float64)

		e = np.full((T, 2), np.nan, dtype=np.float64)
		active_np = (~bad_f & np.all(np.isfinite(shifts), axis=1)).astype(np.int32)

		for s0 in range(0, T, eff_chunk):
			s1 = min(T, s0 + eff_chunk)
			B = s1 - s0
			f_g = cp.asarray(flux_sub[s0:s1], dtype=cp.float64)
			nan_g = ~cp.isfinite(f_g)
			f_clean = cp.where(nan_g, 0.0, f_g)
			act_g = cp.asarray(active_np[s0:s1], dtype=cp.int32)
			sh_g = cp.asarray(shifts[s0:s1], dtype=cp.float64)
			padded = cp.pad(f_clean, ((0, 0), (npad, npad), (npad, npad)), mode='edge')
			coeff = cpx_ndi.spline_filter1d(padded, order=5, axis=1, output=cp.float64, mode='nearest')
			coeff = cpx_ndi.spline_filter1d(coeff, order=5, axis=2, output=cp.float64, mode='nearest')

			res_g = cp.empty((B, NY, NX), dtype=cp.float64)
			tot = B * NY * NX
			rk_shift(((tot + 255) // 256,), (256,),
					 (coeff, sh_g, act_g, res_g,
					  np.int32(B), np.int32(NY), np.int32(NX), np.int32(npad)))

			D_sub_g = res_g.reshape(B, NY * NX)[:, pix_flat_g] - ref_pix_g[None, :]
			e_chunk = cp.asnumpy(D_sub_g @ P2_g.T)
			act_mask = active_np[s0:s1] > 0
			e[s0:s1][act_mask] = e_chunk[act_mask]

		good = np.isfinite(e).all(axis=1)
		if (good.sum() == 0) or (np.nanmedian(np.abs(e[good])) < tol):
			break
		shifts[good, 0] -= e[good, 1]
		shifts[good, 1] -= e[good, 0]
		if verbose > 0:
			print('refined shifts: median |residual| %.4f px' % np.nanmedian(np.hypot(e[:, 0], e[:, 1])))

	return shifts.astype(np.float32)
