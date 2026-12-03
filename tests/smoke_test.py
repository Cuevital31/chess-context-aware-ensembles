"""
smoke_test.py — runs the complete experiment + analysis code path end-to-end on a
small SYNTHETIC dataset (tests/make_synthetic_master.py) in a temporary directory.

It checks that every script used for the paper runs and writes its outputs. It does
NOT reproduce any number of the paper (the data are synthetic).

  python tests/smoke_test.py            # ~5-15 min on a laptop
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
PY = sys.executable


def run(args, env):
    print("$", " ".join(args), flush=True)
    r = subprocess.run([PY] + args, cwd=SRC, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"FAILED: {' '.join(args)}")
    return r.stdout


def main():
    tmp = tempfile.mkdtemp(prefix="cce_smoke_")
    env = dict(os.environ)
    env.update({
        "CCE_FEATURES_DIR": os.path.join(tmp, "features"),
        "CCE_CACHE_DIR": os.path.join(tmp, "cache"),
        "CCE_RESULTS_DIR": os.path.join(tmp, "results"),
        "CCE_ANALYSIS_DIR": os.path.join(tmp, "analysis"),
    })
    subprocess.run([PY, os.path.join(HERE, "make_synthetic_master.py"), "--out", env["CCE_FEATURES_DIR"]], check=True)
    run(["dbws_common.py"], env)
    bands = ["1700-2200", "2201-2700", "2700+"]
    for b in bands:
        run(["dbws_cv.py", "--band", b, "--label", "y_cp300", "--features", "paper", "--split", "player_purged", "--n-inner", "2"], env)
        run(["dbws_cv.py", "--band", b, "--split", "player_purged_inner", "--n-inner", "2"], env)
    b = "1700-2200"
    for lab, fs, sp in [("y_wp", "paper", "player_purged"), ("y_cp300", "hist", "player_purged"),
                        ("y_cp300", "blind", "player_purged"), ("y_wp", "full", "player_purged"),
                        ("y_cp300", "paper", "player"), ("y_cp300", "paper", "game")]:
        run(["dbws_cv.py", "--band", b, "--label", lab, "--features", fs, "--split", sp, "--n-inner", "2"], env)
    run(["dbws_analyze.py", "--B", "20"], env)
    run(["criticality_check.py", "--B", "20"], env)
    run(["robust_bootstrap.py", "--B", "20"], env)
    run(["inner_purge_compare.py"], env)

    # checks
    res = os.listdir(env["CCE_RESULTS_DIR"])
    n_json = sum(f.endswith(".json") for f in res)
    assert n_json == 12, n_json
    for f in res:
        if f.endswith(".json"):
            j = json.load(open(os.path.join(env["CCE_RESULTS_DIR"], f)))
            for m in ["STACK", "STACK_CTX", "DBWS", "A3", "A3_STACK"]:
                auc = j["pooled"][m]["auc"]
                assert 0.0 <= auc <= 1.0, (f, m, auc)
    out = env["CCE_ANALYSIS_DIR"]
    for f in ["RESULTS_SUMMARY.md", "criticality.json", "robust_bootstrap.json", "inner_purge.json",
              os.path.join("tables", "main_y_cp300_paper.tex"), os.path.join("tables", "criticality.tex"),
              os.path.join("tables", "robust_bootstrap.tex")]:
        assert os.path.exists(os.path.join(out, f)), f
    print(f"\nSMOKE TEST PASSED ({n_json} runs, outputs in {tmp})")


if __name__ == "__main__":
    main()
