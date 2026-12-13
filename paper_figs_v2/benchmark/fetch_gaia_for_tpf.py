"""Query and cache the Gaia source catalogue covering a TPF FITS footprint to a pinned CSV file."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

from paper_figs_v2.benchmark.bench_gpu_vs_cpu import ensure_gaia_csv  # noqa: E402


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('tpf', help='Path to TPF FITS file')
	ap.add_argument('out_csv', help='Destination Gaia CSV file')
	args = ap.parse_args()
	out = ensure_gaia_csv(args.out_csv, args.tpf)
	print(f'Saved Gaia catalogue to {out} ({os.path.getsize(out) / 1024:.1f} KB)')


if __name__ == '__main__':
	main()
