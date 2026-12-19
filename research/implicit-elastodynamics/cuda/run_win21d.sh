#!/bin/bash
# after run_win21t: rebuild tri.cu (tri_pchol shared-memory guard) into tri_build7, then the device timing rows
cd ~/nedo-runs/suite/implicit/cuda
until grep -q DONE win21t.out; do sleep 20; done
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21 PYTHONPATH=../src5/src
NVCC=~/nedo-runs/suite/implicit/src/.venv/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc
if ../src/.venv/bin/python -m diff_vbd.solver.implicit.gpu --nvcc $NVCC --out ~/nedo-runs/suite/implicit/tri_build7 > build7.log 2>&1; then echo BUILD_OK; else echo BUILD_FAIL; exit 1; fi
export DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build7
for rep in 1 2; do for r in 16 32; do
  echo "HOST dc3_${r}_$rep $(date +%H:%M:%S) load $(cut -d " " -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  if DIFF_VBD_IMPLICIT_TRACE=1 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res $r --out we_dc3_${r}_$rep.jsonl > we_dc3_${r}_$rep.log 2>&1; then echo RUN_OK dc3_${r}_$rep $(date +%H:%M); else echo RUN_FAIL dc3_${r}_$rep $(date +%H:%M); fi
done; done
echo DONE $(date +%H:%M)
