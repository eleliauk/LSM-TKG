import gc, json, sys, time, tracemalloc
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "online_replay"))
sys.path.insert(0, str(ROOT / "core"))

from data_loader import ICEWS14Dataset
from eval_icews_online_replay import percentile
from eval_v24_p0_fixes import AlignedInPlaceDynaMem, _build_fallback_order
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks

ds = ICEWS14Dataset(ROOT / "data" / "gdelt")
hist = ds.train + ds.valid
budget = max(1, int(len(hist) * 0.05))
pre_by_t = ds.group_by_time(hist)
test_by_t = ds.group_by_time(ds.test)
filter_idx = build_time_filter_index(ds.test)
deg = Counter(q.s for q in hist)
all_hist_subjects = set(deg.keys())
tail_subjects = {s for s, d in deg.items() if d <= 10}
fb_order = _build_fallback_order(ds)

out = {}
for ck in ("decay", "count"):
    gc.collect()
    # Pass 1: zero-overhead exact E2E timing + accuracy (hwm=1.05 lazy compaction)
    m = AlignedInPlaceDynaMem(
        ds.num_entities, tau_sr=120.0, tau_s=80.0, tau_inv=80.0,
        max_edges=budget, evict_mode="twotier_decay" if ck == "decay" else "twotier_count",
        min_per_subj=3, adaptive_kmin=True, hot_window=60, hot_cap_ratio=0.35,
        cold_key=ck, hwm_ratio=1.05,
    )
    for t, dq in pre_by_t:
        m.ingest_raw(dq, update_fallback=False)
        m.enforce_budget(t)
    m.fallback_order = fb_order
    ranks_all, ranks_tail, lats = [], [], []
    q_s = w_s = c_s = 0.0
    trig = 0
    for t, dq in test_by_t:
        qcache = {}
        for q in dq:
            key = (q.s, q.r)
            if key not in qcache:
                t0 = time.perf_counter_ns()
                qcache[key] = m.score_query(q.s, q.r, t)
                dt = time.perf_counter_ns() - t0
                lats.append(dt / 1000.0)
                q_s += dt * 1e-9
            rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], fb_order)
            ranks_all.append(rk)
            if q.s in tail_subjects:
                ranks_tail.append(rk)
        tw = time.perf_counter()
        m.ingest_raw(dq, update_fallback=False)
        w_s += time.perf_counter() - tw
        ev = m.enforce_budget(t)
        if ev > 0:
            c_s += ev / 1000.0
            trig += 1
    end_cov = m.subject_coverage(all_hist_subjects)
    sa, st = summarize_ranks(ranks_all), summarize_ranks(ranks_tail)
    del m
    gc.collect()

    # Pass 2: tracemalloc peak Python heap over full lifecycle (hwm=1.05 -> fast!)
    tracemalloc.start()
    m2 = AlignedInPlaceDynaMem(
        ds.num_entities, tau_sr=120.0, tau_s=80.0, tau_inv=80.0,
        max_edges=budget, evict_mode="twotier_decay" if ck == "decay" else "twotier_count",
        min_per_subj=3, adaptive_kmin=True, hot_window=60, hot_cap_ratio=0.35,
        cold_key=ck, hwm_ratio=1.05,
    )
    for t, dq in pre_by_t:
        m2.ingest_raw(dq, update_fallback=False)
        m2.enforce_budget(t)
    for t, dq in test_by_t[:30]:
        m2.ingest_raw(dq, update_fallback=False)
        m2.enforce_budget(t)
    gc.collect()
    steady_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del m2
    gc.collect()

    out[ck] = {
        "all_mrr": round(sa["mrr"], 4), "tail_mrr": round(st["mrr"], 4),
        "end_subj_cov_pct": round(end_cov, 2), "p95_us": round(percentile(lats, 95.0), 1),
        "query_test_s": round(q_s, 2), "write_test_s": round(w_s, 2), "evict_test_s": round(c_s, 2),
        "e2e_test_s": round(q_s + w_s + c_s, 2), "evict_triggers": trig,
        "steady_heap_mb": round(steady_b / 1048576.0, 1), "peak_heap_mb": round(peak_b / 1048576.0, 1),
    }
    print(f"[GDELT 5% hwm1.05 {ck}] {out[ck]}", flush=True)

p = ROOT / "results" / "online_replay" / "v24_gdelt_hwm105_report.json"
p.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Saved", p, flush=True)
