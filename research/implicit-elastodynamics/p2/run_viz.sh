# render bundles + side-by-side videos (not timing runs; overlaps the P2 timing queue on this host)
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build
export XLA_PYTHON_CLIENT_PREALLOCATE=false
U="nice -n 10 $HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
B=~/nedo-runs/viz/bundles; R=~/nedo-runs/viz/renders
FF=$(~/nedo-runs/viz/env/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
render() {  # bundle stem, azimuth, elevation
  (cd ~/nedo-runs/viz/src && nice -n 10 ../env/bin/python -m research.viz.render $B/$1.npz --mode anim --out $R \
     --set color_by=single --azimuth $2 --elevation $3 > $R/$1.render.log 2>&1 && echo "RENDERED $1" || echo "RENDER_FAILED $1")
}
pair() {  # scene, tri res, mk res, azimuth, elevation
  $U contact_study.py --scene $1 --kind trilinear --res $2 --out viz/viz.jsonl --dump $B/v; echo "BUNDLE_TRI $1"
  $U contact_study.py --scene $1 --kind newton_mk --res $3 --out viz/viz.jsonl --dump $B/v; echo "BUNDLE_MK $1"
  render v_$1_trilinear_$2 $4 $5; render v_$1_newton_mk_$3 $4 $5
  $FF -y -loglevel error -i $R/v_$1_trilinear_$2.mp4 -i $R/v_$1_newton_mk_$3.mp4 -filter_complex hstack=inputs=2 \
     -c:v libx264 -pix_fmt yuv420p $R/side_$1.mp4 && echo "SIDE_DONE $1" || echo "SIDE_FAILED $1"
}
pair bowl 4 8 35 25
pair gyroid 16 64 35 25
echo VIZ_ALL_DONE
