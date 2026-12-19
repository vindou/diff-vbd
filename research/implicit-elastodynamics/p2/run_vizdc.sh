# gyroid trilinear render bundle with the surface from dual contouring of SDF data (arXiv 2604.00157); not a timing run.
# Waits for the P2 queue (run_pinv.sh) to finish, then reuses the newton_mk res 64 render for the right panel.
[ "$1" = now ] || until grep -q PV_N40_32_DONE ~/nedo-runs/suite/implicit/p2/pinv.log; do sleep 60; done
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8
U="nice -n 10 $HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
B=~/nedo-runs/viz/bundles; R=~/nedo-runs/viz/renders
$U contact_study.py --scene gyroid --kind trilinear --res 16 --out viz/vizdc.jsonl --dump $B/vdc --viz-mesh dc \
  && echo "BUNDLE_DC gyroid" || { echo "BUNDLE_DC_FAILED"; exit 1; }
(cd ~/nedo-runs/viz/src && nice -n 10 ../env/bin/python -m research.viz.render $B/vdc_gyroid_trilinear_16.npz --mode anim \
   --out $R --set color_by=single --azimuth 35 --elevation 25 > $R/vdc_gyroid_trilinear_16.render.log 2>&1) \
  && echo "RENDERED dc" || { echo "RENDER_FAILED dc"; exit 1; }
cd $R && sh ~/nedo-runs/viz/side.sh vdc_gyroid_trilinear_16.mp4 v_gyroid_newton_mk_64.mp4 \
  "Trilinear SDF basis: h = 1/16, 3,211 nodes" "newton_mk tets: res 64, 104,672 nodes" side_gyroid_dc_labelled \
  || echo "SIDE_FAILED dc"
echo VIZDC_ALL_DONE
