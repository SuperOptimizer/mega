"""compare.py A.tsv B.tsv ...: paired CER comparison of render arms (score.py --lines outputs) on the lines every arm covers,
with a 95% bootstrap interval over lines for each arm's CER minus the first arm's (negative = more legible than the first)."""
import sys, csv, numpy as np
D = [{(r[0], r[1], r[2]): (int(r[3]), int(r[4])) for r in csv.reader(open(f), delimiter="\t")} for f in sys.argv[1:]]
K = sorted(set.intersection(*[set(d) for d in D])); n = np.array([D[0][k][0] for k in K], float)
E = [np.array([d[k][1] for k in K], float) for d in D]; rng = np.random.default_rng(0); B = rng.integers(0, len(K), (2000, len(K)))
print(f"{len(K)} common lines, {int(n.sum())} letters")
for f, e in zip(sys.argv[1:], E):
    d = (e[B].sum(1) - E[0][B].sum(1)) / n[B].sum(1)
    print(f"{f:40s} CER {e.sum() / n.sum():.3f}  vs first {e.sum() / n.sum() - E[0].sum() / n.sum():+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
