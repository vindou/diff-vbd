"""cProfile of a few bowl/gyroid steps with GpuProblem (or the JAX Problem with --jax)."""
import cProfile, pstats, sys
sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/p2")
import contact_study as cs  # noqa
from diff_vbd.solver.implicit.gpu import make_gpu_problem  # noqa
scene, res = sys.argv[1], int(sys.argv[2])
if "--jax" not in sys.argv:
    cs.Problem = make_gpu_problem()
cs.STEPS = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 15
pr = cProfile.Profile()
pr.enable()
cs.run_trilinear(scene, res, 1e-8)
pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(22)
