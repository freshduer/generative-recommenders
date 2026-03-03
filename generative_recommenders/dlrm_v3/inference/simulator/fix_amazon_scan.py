"""
fix_amazon_scan.py — Fix Amazon Reviews 2023 user key mismatch
New format uses 'user_id' instead of 'reviewerID'
Usage: python fix_amazon_scan.py --base ~/data
"""
import os, json, argparse
from pathlib import Path
from collections import defaultdict
from multiprocessing import Pool, cpu_count
import numpy as np

def count_chunk(args):
    path, start, end = args
    user_c, item_c = defaultdict(int), defaultdict(int)
    # Try both old and new key names
    U_KEYS = ["user_id", "reviewerID"]
    I_KEYS = ["parent_asin", "asin"]
    with open(path, "rb") as f:
        f.seek(start)
        if start != 0: f.readline()
        pos = f.tell()
        while pos < end:
            line = f.readline()
            if not line: break
            pos = f.tell()
            try:
                obj = json.loads(line)
                uid = next((str(obj[k]) for k in U_KEYS if k in obj), None)
                iid = next((str(obj[k]) for k in I_KEYS if k in obj), None)
                if uid: user_c[uid] += 1
                if iid: item_c[iid] += 1
            except: pass
    return dict(user_c), dict(item_c)

def scan_file(path, n_workers=8):
    size = os.path.getsize(path)
    csz  = size // n_workers
    chunks = [(str(path), i*csz, (i+1)*csz if i<n_workers-1 else size)
              for i in range(n_workers)]
    with Pool(n_workers) as pool:
        results = pool.map(count_chunk, chunks)
    U, I = defaultdict(int), defaultdict(int)
    for u, i in results:
        for k,v in u.items(): U[k] += v
        for k,v in i.items(): I[k] += v
    return U, I

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="~/data")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    base = Path(args.base).expanduser() / "amazon-reviews"

    files = sorted(base.glob("*.jsonl"))
    print(f"Scanning {len(files)} files with fixed key detection...\n")

    # peek first line to confirm keys
    with open(files[0]) as f:
        sample = json.loads(f.readline())
    print(f"Sample keys in {files[0].name}: {list(sample.keys())[:8]}")
    print()

    U_all, I_all = defaultdict(int), defaultdict(int)
    for fpath in files:
        mb = os.path.getsize(fpath)/1e6
        print(f"  {fpath.name} ({mb:.0f} MB)...", end=" ", flush=True)
        u, i = scan_file(fpath, args.workers)
        for k,v in u.items(): U_all[k] += v
        for k,v in i.items(): I_all[k] += v
        print(f"users={len(u):,}  items={len(i):,}")

    u_arr = np.array(list(U_all.values()))
    i_arr = np.array(list(I_all.values()))

    # Zipf alpha
    i_s  = np.sort(i_arr)[::-1]
    r    = np.arange(1, len(i_s)+1)
    mask = i_s > 0
    alpha = float(-np.polyfit(np.log(r[mask]), np.log(i_s[mask]), 1)[0])
    top10 = float(i_s[:int(len(i_s)*0.1)].sum() / i_s.sum() * 100)

    print(f"\n  [amazon-reviews — FIXED]")
    print(f"    users={len(u_arr):,}  items={len(i_arr):,}"
          f"  interactions={int(u_arr.sum()):,}")
    print(f"    per-user  mean={u_arr.mean():.1f}  median={np.median(u_arr):.0f}"
          f"  p90={np.percentile(u_arr,90):.0f}"
          f"  p99={np.percentile(u_arr,99):.0f}  max={u_arr.max()}")
    print(f"    Zipf α={alpha:.3f}  top-10% items → {top10:.1f}% accesses")

    out = {"n_users": int(len(u_arr)), "n_items": int(len(i_arr)),
           "n_interactions": int(u_arr.sum()),
           "median_seq": float(np.median(u_arr)),
           "p99_seq": float(np.percentile(u_arr,99)),
           "zipf_alpha": alpha, "top10pct": top10}
    Path("data").mkdir(exist_ok=True)
    with open("data/amazon_stats_fixed.json","w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved → data/amazon_stats_fixed.json")
    print(f"\n  UPDATE amazon_config.yaml:")
    print(f"    n_users: {len(u_arr):,}")
    print(f"    item_zipf_alpha: {alpha:.3f}")

if __name__ == "__main__":
    main()