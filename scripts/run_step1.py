import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import cpdp
R = sys.argv[1]; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
for name, fam in (("PROMISE", cpdp.load_promise(os.path.join(R, "PROMISE_CK"))),
                  ("NASA", cpdp.load_nasa(os.path.join(R, "NASA_cleaned", "D'")))):
    t = time.time()
    df = cpdp.run_family(fam, name, log=lambda m: print(m, flush=True))
    df.to_csv(os.path.join(OUT, f"raw_results_{name.lower()}.csv"), index=False)
    print(name, "finished in", round(time.time() - t), "s", flush=True)
