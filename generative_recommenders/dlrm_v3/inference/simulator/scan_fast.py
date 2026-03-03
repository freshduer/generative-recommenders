"""
Fast Dataset Scanner — uses multiprocessing + direct field extraction
Much faster than pandas for large JSONL files
Usage: python scan_fast.py --base ~/data
"""
import os, json, argparse, subprocess
from pathlib import Path
from collections import defaultdict
from multiprocessing import Pool, cpu_count
import numpy as np

# ── fast line counter ──────────────────────────
def wc_l(path):
    r = subprocess.run(["wc", "-l", str(path)], capture_output=True, text=True)
    return int(r.stdout.strip().split()[0])

# ── process one chunk of lines ─────────────────
def count_chunk(args):
    path, start, end, u_key, i_key = args
    user_c, item_c = defaultdict(int), defaultdict(int)
    with open(path, "rb") as f:
        f.seek(start)
        if start != 0:
            f.readline()  # skip partial line
        pos = f.tell()
        while pos < end:
            line = f.readline()
            if not line:
                break
            pos = f.tell()
            try:
                obj = json.loads(line)
                uid = str(obj.get(u_key, ""))
                iid = str(obj.get(i_key, ""))
                if uid: user_c[uid] += 1
                if iid: item_c[iid] += 1
            except:
                pass
    return dict(user_c), dict(item_c)

def merge(results):
    U, I = defaultdict(int), defaultdict(int)
    for u, i in results:
        for k,v in u.items(): U[k] += v
        for k,v in i.items(): I[k] += v
    return U, I

def scan_jsonl_fast(path, u_key, i_key, n_workers=None):
    if n_workers is None:
        n_workers = min(cpu_count(), 8)
    size = os.path.getsize(path)
    chunk_size = size // n_workers
    chunks = []
    for i in range(n_workers):
        start = i * chunk_size
        end   = start + chunk_size if i < n_workers - 1 else size
        chunks.append((str(path), start, end, u_key, i_key))
    with Pool(n_workers) as pool:
        results = pool.map(count_chunk, chunks)
    return merge(results)

def scan_csv_fast(path, u_key, i_key, n_workers=None):
    """Use pandas but only load 2 columns"""
    import pandas as pd
    user_c, item_c = defaultdict(int), defaultdict(int)
    for chunk in pd.read_csv(path, usecols=[u_key, i_key],
                             chunksize=500_000, on_bad_lines="skip"):
        for uid in chunk[u_key].astype(str): user_c[uid] += 1
        for iid in chunk[i_key].astype(str): item_c[iid] += 1
    return user_c, item_c

def compute_stats(name, user_c, item_c):
    u = np.array(list(user_c.values()))
    i = np.array(list(item_c.values()))
    n_total = int(u.sum())
    def pct(a, p): return float(np.percentile(a, p))
    # Zipf alpha via log-log regression
    i_s = np.sort(i)[::-1]
    r   = np.arange(1, len(i_s)+1)
    mask = i_s > 0
    alpha = float(-np.polyfit(np.log(r[mask]), np.log(i_s[mask]), 1)[0])
    top10 = float(i_s[:max(1,int(len(i_s)*0.1))].sum() / i_s.sum() * 100)
    print(f"\n  [{name}]")
    print(f"    users={len(u):,}  items={len(i):,}  interactions={n_total:,}")
    print(f"    per-user  mean={u.mean():.1f}  median={np.median(u):.0f}"
          f"  p90={pct(u,90):.0f}  p99={pct(u,99):.0f}  max={u.max()}")
    print(f"    Zipf α={alpha:.3f}  top-10% items → {top10:.1f}% accesses")
    gap = max(0, 10_000 - np.median(u))
    if gap > 0:
        print(f"    ⚠ median seq={np.median(u):.0f}, need ~{10000/max(np.median(u),1):.0f}× scale to reach 10k")
    return {"dataset": name, "n_users": len(u), "n_items": len(i),
            "n_interactions": n_total,
            "median_seq": float(np.median(u)), "p99_seq": pct(u,99),
            "zipf_alpha": alpha, "top10pct": top10}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="~/data")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    base = Path(args.base).expanduser()
    W    = args.workers
    all_stats = {}

    # ── Amazon Reviews ──────────────────────────
    print("\n── Amazon Reviews ──────────────────────────")
    folder = base / "amazon-reviews"
    files  = sorted(folder.glob("*.jsonl"))
    print(f"  Files: {[f.name for f in files]}")
    print(f"  Using {W} workers — scanning in parallel per file...")
    U_all, I_all = defaultdict(int), defaultdict(int)
    for f in files:
        mb = os.path.getsize(f) / 1e6
        print(f"  scanning {f.name} ({mb:.0f} MB)...", end=" ", flush=True)
        u, i = scan_jsonl_fast(f, "reviewerID", "parent_asin", W)
        if not u:  # try alternate key
            u, i = scan_jsonl_fast(f, "reviewerID", "asin", W)
        for k,v in u.items(): U_all[k] += v
        for k,v in i.items(): I_all[k] += v
        print(f"done  (+{len(u):,} users, +{len(i):,} items)")
    if U_all:
        all_stats["amazon"] = compute_stats("amazon-reviews", U_all, I_all)

    # ── KuaiRand-27K ────────────────────────────
    print("\n── KuaiRand-27K ────────────────────────────")
    folder = base / "KuaiRand-27K"
    csvs   = sorted(folder.glob("**/*.csv"))
    print(f"  Files: {[f.name for f in csvs[:6]]}")
    U_all, I_all = defaultdict(int), defaultdict(int)
    for f in csvs:
        import pandas as pd
        try:
            head = pd.read_csv(f, nrows=2)
            cols = list(head.columns)
            u_k = next((k for k in ["user_id","userId","uid"] if k in cols), None)
            i_k = next((k for k in ["video_id","item_id","photo_id","itemId"] if k in cols), None)
            if not u_k or not i_k:
                print(f"  skip {f.name} cols={cols[:6]}")
                continue
            mb = os.path.getsize(f)/1e6
            print(f"  scanning {f.name} ({mb:.0f} MB) [{u_k}/{i_k}]...", end=" ", flush=True)
            u, i = scan_csv_fast(f, u_k, i_k)
            for k,v in u.items(): U_all[k] += v
            for k,v in i.items(): I_all[k] += v
            print(f"done")
        except Exception as e:
            print(f"  error {f.name}: {e}")
    if U_all:
        all_stats["kuairand"] = compute_stats("KuaiRand-27K", U_all, I_all)

    # ── MovieLens-20M ────────────────────────────
    print("\n── MovieLens-20M ────────────────────────────")
    folder = base / "ml-20m"
    rat    = folder / "ratings.csv"
    if rat.exists():
        mb = os.path.getsize(rat)/1e6
        print(f"  scanning ratings.csv ({mb:.0f} MB)...", end=" ", flush=True)
        u, i = scan_csv_fast(rat, "userId", "movieId")
        print("done")
        all_stats["ml20m"] = compute_stats("ml-20m", u, i)
    else:
        print(f"  ratings.csv not found in {folder}")

    # ── Save ─────────────────────────────────────
    out = Path("data"); out.mkdir(exist_ok=True)
    with open(out / "dataset_stats.json", "w") as f:
        json.dump(all_stats, f, indent=2)

    print("\n" + "═"*52)
    print("  SYNTHESIS CONFIG (copy into trace_config.yaml)")
    print("═"*52)
    total_users = sum(s["n_users"] for s in all_stats.values())
    max_items   = max(s["n_items"]  for s in all_stats.values()) if all_stats else 0
    alphas = [s["zipf_alpha"] for s in all_stats.values() if 0.5 < s["zipf_alpha"] < 3.0]
    alpha_use = float(np.mean(alphas)) if alphas else 1.2
    print(f"  n_users:          {total_users:,}   (merged across datasets)")
    print(f"  n_items:          {max_items:,}   (max across datasets)")
    print(f"  zipf_alpha:       {alpha_use:.3f}  (empirical mean)")
    print(f"  seq_len_hot:      Uniform(8000, 15000)")
    print(f"  seq_len_cold:     LogNormal(mu=6.2, sigma=0.9)  # median≈493")
    print(f"  hot_user_pct:     0.10   # 10% users → 70% requests")
    print(f"  emb_tables:       8")
    print(f"  emb_dim:          512")
    print(f"\n  ✓ Saved → data/dataset_stats.json")
    print(f"  → Send me this output, then I'll give you Prompt 2 (trace synthesis)")

if __name__ == "__main__":
    main()