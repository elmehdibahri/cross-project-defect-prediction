import sys, os, time
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "src"), os.path.join(here, "..", "src")]
import jit_cpdp as j, explain as e
DATA, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
t = time.time()
imp, dirs, cons = e.run(j.load_apachejit(DATA), log=lambda m: print(m, round(time.time() - t), flush=True))
imp.to_csv(os.path.join(OUT, "shap_importance.csv"), index=False)
dirs.to_csv(os.path.join(OUT, "shap_direction.csv"), index=False)
cons.to_csv(os.path.join(OUT, "shap_consistency.csv"), index=False)
print("finished", round(time.time() - t), flush=True)
