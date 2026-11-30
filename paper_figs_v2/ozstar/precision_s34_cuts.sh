#!/bin/bash
# Precision vs TESS magnitude for every TIC star in four TESSELLATE cuts of Sector 34 Cam 2 CCD 3 (38, 45, 46, 47),
# from the existing TESSELLATE reductions, with the published TESS-SPOC and QLP light curves measured identically.
#SBATCH --job-name=precision-sector34-four-cuts-photometry
#SBATCH --output=/fred/oz335/rridden/precision_test/%x_%A_%a.out
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=12G
#SBATCH --time=0:15:00
#SBATCH --account=oz335
# sizing: cut 46 (13520 stars) took 5:45 on 64 cpus with 8.2 GB peak (job 19474226); cut 47 has 18348 stars
# -> ~7.8 min, plus reading the published light curves; 15 min and 12 GB
export PYTHONUNBUFFERED=1
export PYTHONPATH=/fred/oz335/rridden/code/tessreduce
cd /fred/oz335/rridden/precision_test
CUTS=(38 45 46 47)
c=${CUTS[$SLURM_ARRAY_TASK_ID]}
/home/rridden/miniconda3/bin/python3 -u precision_cut.py 34 2 3 $c tic_s34_cam2_ccd3_cut$c.csv precision_s34_cam2_ccd3_cut${c}_pub.csv all s34_published
