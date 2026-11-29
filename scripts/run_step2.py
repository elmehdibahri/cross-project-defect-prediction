import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import jit_cpdp as j
DATA, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
t = time.time()
df = j.load_apachejit(DATA)
j.run(df, log=lambda m: print(m, flush=True)).to_csv(os.path.join(OUT, "raw_results_apachejit.csv"), index=False)
print("finished in", round(time.time() - t), "s", flush=True)
