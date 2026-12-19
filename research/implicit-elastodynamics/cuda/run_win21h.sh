#!/bin/bash
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build7
for rep in 1 2; do
  echo "HOST dc3_32_$rep $(date +%H:%M:%S) load $(cut -d " " -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  if DIFF_VBD_IMPLICIT_TRACE=1 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res 32 --out wh_dc3_32_$rep.jsonl > wh_dc3_32_$rep.log 2>&1; then echo RUN_OK dc3_32_$rep $(date +%H:%M); else echo RUN_FAIL dc3_32_$rep $(date +%H:%M); fi
done
echo DONE $(date +%H:%M)
echo "HOST dc3_16_h $(date +%H:%M:%S)"
if DIFF_VBD_IMPLICIT_TRACE=1 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res 16 --out wh_dc3_16_1.jsonl > wh_dc3_16_1.log 2>&1; then echo RUN_OK dc3_16_h $(date +%H:%M); else echo RUN_FAIL dc3_16_h $(date +%H:%M); fi
echo DONE2 $(date +%H:%M)
