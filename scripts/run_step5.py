import sys, os, time
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "src"), os.path.join(here, "..", "src")]
import jit_cpdp as j, validate as v
APACHE, D4J, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(OUT, exist_ok=True)
t = time.time(); log = lambda m: print(m, round(time.time() - t), flush=True)
d4j = v.load_d4j(D4J)
j.run(d4j, log=log).to_csv(os.path.join(OUT, "raw_results_d4j_within.csv"), index=False)
v.cross_dataset(j.load_apachejit(APACHE), d4j, log=log).to_csv(os.path.join(OUT, "raw_results_cross_dataset.csv"), index=False)
print("finished", round(time.time() - t), flush=True)
