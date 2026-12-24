"""Watch a run for foreign load: python3 guard.py PID OUT. Every second, until PID exits, sample
- CPU used by processes outside PID's tree (cores, from /proc/stat minus the tree's jiffies), and
- GPU compute apps whose pid is outside the tree.
Writes one JSON line to OUT: mean and max foreign cores, foreign GPU samples, samples."""
import json, os, subprocess, sys, time

root, out = int(sys.argv[1]), sys.argv[2]
hz = os.sysconf("SC_CLK_TCK")


def tree():
    kids = {}
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                f = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
                kids.setdefault(int(f[1]), []).append(int(p))
            except OSError:
                pass
    seen, todo = set(), [root]
    while todo:
        q = todo.pop(); seen.add(q); todo += kids.get(q, [])
    return seen


def jiffies(pids):
    t = 0
    for p in pids:
        try:
            f = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
            t += int(f[11]) + int(f[12]) + int(f[13]) + int(f[14])  # own + reaped children (short-lived ptxas etc.)
        except OSError:
            pass
    return t


def busy():
    f = [int(x) for x in open("/proc/stat").readline().split()[1:]]
    return sum(f) - f[3] - f[4]


samples, gpu_foreign, cores = 0, 0, []
pids = tree(); b0, j0, t0 = busy(), jiffies(pids), time.time()
while os.path.exists(f"/proc/{root}"):
    time.sleep(1.0)
    pids = tree(); b1, j1, t1 = busy(), jiffies(pids), time.time()
    if j1 < j0 or not os.path.exists(f"/proc/{root}"):  # a process of the tree exited: its time left the sum
        b0, j0, t0 = b1, j1, t1
        continue
    cores.append(max(0.0, ((b1 - b0) - (j1 - j0)) / hz / (t1 - t0)))
    b0, j0, t0 = b1, j1, t1
    try:
        g = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10).stdout.split()
        gpu_foreign += any(int(x) not in pids for x in g)
    except Exception:
        pass
    samples += 1
mean = sum(cores) / max(len(cores), 1)
open(out, "w").write(json.dumps(dict(samples=samples, foreign_cores_mean=mean, foreign_cores_max=max(cores, default=0.0),
                                     foreign_gpu_samples=gpu_foreign)) + "\n")
