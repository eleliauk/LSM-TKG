"""
GPU-Ready vLLM Evaluation Script for Two-Tier LSM-TKG (supports 100% FULL test set or stratified subset).
Compatible with any OpenAI-compatible local vLLM server (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, etc.)
and remote APIs. Features per-arm JSONL checkpointing/resume and paired Bootstrap 95% CI.

Example (on RTX 4090 with vLLM running on port 8000):
  python eval_vllm_gpu.py --dataset icews14 --model Qwen/Qwen2.5-7B-Instruct --max-queries 0 --workers 48
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from data_loader import ICEWS14Dataset, Quad
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks
from eval_p1_system_controls import TrackedCompactedBackbone
from fast_backbone import RecencyBackbone
from llm_utils import _apply_closed_rerank, _parse_ranking, call_model_json

SYS_COMPACT_RERANK = (
    "You are a Temporal Knowledge Graph Forecasting expert.\n"
    "Given a query (Subject, Relation, ?, t), historical evidence (either raw chronological events, "
    "or Two-Tier LSM memory with L0 exact recent trajectory and L1 compacted long-term intensity "
    "[mass=..., last=...d]), and 20 candidate object entities [1]..[20], rerank the candidates by "
    "likelihood of being the true object at time t.\n"
    "Output strictly valid JSON: {\"ranking\": [int, int, ...]} listing 1-based candidate indices "
    "from most likely to least likely (at least top 10)."
)


def paired_bootstrap_ci(
    ranks_a: List[int], ranks_b: List[int], n_boot: int = 1000, seed: int = 42
) -> Dict[str, float]:
    """Paired bootstrap 95% CI for MRR(a) - MRR(b) and Hits@1(a) - Hits@1(b)."""
    n = len(ranks_a)
    if n == 0:
        return {"mrr_diff": 0.0, "mrr_ci_lo": 0.0, "mrr_ci_hi": 0.0, "h1_diff": 0.0, "h1_ci_lo": 0.0, "h1_ci_hi": 0.0}
    rr_diff = [(1.0 / a) - (1.0 / b) for a, b in zip(ranks_a, ranks_b)]
    h1_diff = [(1.0 if a == 1 else 0.0) - (1.0 if b == 1 else 0.0) for a, b in zip(ranks_a, ranks_b)]
    rng = random.Random(seed)
    boot_mrr, boot_h1 = [], []
    for _ in range(n_boot):
        s_mrr = 0.0
        s_h1 = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            s_mrr += rr_diff[idx]
            s_h1 += h1_diff[idx]
        boot_mrr.append(s_mrr / n)
        boot_h1.append(s_h1 / n)
    boot_mrr.sort()
    boot_h1.sort()
    return {
        "mrr_diff": round(sum(rr_diff) / n, 4),
        "mrr_ci_lo": round(boot_mrr[int(0.025 * n_boot)], 4),
        "mrr_ci_hi": round(boot_mrr[int(0.975 * n_boot)], 4),
        "h1_diff": round(sum(h1_diff) / n, 4),
        "h1_ci_lo": round(boot_h1[int(0.025 * n_boot)], 4),
        "h1_ci_hi": round(boot_h1[int(0.975 * n_boot)], 4),
    }


def extract_l1_lines(
    ds: ICEWS14Dataset,
    cb: TrackedCompactedBackbone,
    s_to_ro: Dict[int, Set[Tuple[int, int]]],
    s: int,
    r: int,
    t: int,
    cset: Set[int],
    max_lines: int,
) -> str:
    items = []
    for r_ev, o in s_to_ro.get(s, set()):
        val = cb.sr_state.get((s, r_ev), {}).get(o)
        if val is None:
            continue
        lt, m = val
        dt = t - lt
        if dt <= 0:
            continue
        eff = m * math.exp(-dt / cb.tau_sr)
        is_exact = (r_ev == r)
        if not is_exact and o not in cset:
            continue
        items.append(
            (
                eff * (2.5 if is_exact else 1.0),
                f"({ds.id2ent[s]}, {ds.id2rel[r_ev]}, {ds.id2ent[o]}) [mass={eff:.2f}, last={dt}d]",
            )
        )
    items.sort(key=lambda x: -x[0])
    return "\n".join(line for _, line in items[:max_lines]) or "(None)"


def build_snapshots(
    ds: ICEWS14Dataset,
    max_queries: int,
    k: int = 20,
    hot_window: int = 14,
) -> Tuple[List[Dict[str, Any]], Any, Dict[int, int]]:
    """Build strict tau < t query snapshots for all 5 arms."""
    bb_raw = RecencyBackbone(ds.num_entities)
    bb_raw.ingest(ds.train, update_fallback=True)
    bb_raw.ingest(ds.valid, update_fallback=False)

    t_test_start = min(q.t for q in ds.test)
    raw_pretest = len(ds.train) + len(ds.valid)
    budget_20 = max(1, int(raw_pretest * 0.20))

    # 1. Full lossless L1 store
    cb_full = TrackedCompactedBackbone(ds.num_entities, track_counts=False)
    cb_full.ingest(ds.train, update_fallback=True)
    cb_full.ingest(ds.valid, update_fallback=False)

    # 2. Global 20% L1 store (ablation: no per-subject quota)
    cb_glob20 = TrackedCompactedBackbone(ds.num_entities, track_counts=False)
    cb_glob20.ingest(ds.train, update_fallback=True)
    cb_glob20.ingest(ds.valid, update_fallback=False)
    cb_glob20.prune_per_subject_mass(budget_20, t_test_start, min_per_subj=0)

    # 3. Two-Tier LSM 20% Per-Subject Quota + Decoupled CountEvict (our upgraded L1!)
    cb_lsm_tmp = TrackedCompactedBackbone(ds.num_entities, track_counts=False)
    cb_lsm_tmp.ingest(ds.train, update_fallback=True)
    cb_lsm_tmp.ingest(ds.valid, update_fallback=False)
    q_sr, q_s, q_o = cb_lsm_tmp.prune_per_subject_mass(budget_20, t_test_start, min_per_subj=3)
    del cb_lsm_tmp

    cb_20 = TrackedCompactedBackbone(ds.num_entities, track_counts=True)
    cb_20.ingest(ds.train, update_fallback=True)
    cb_20.ingest(ds.valid, update_fallback=False)
    cb_20.prune_by_fixed_quota(q_sr, q_s, q_o, mode="count_only")

    def build_s_to_ro(cb: TrackedCompactedBackbone) -> Dict[int, Set[Tuple[int, int]]]:
        m: Dict[int, Set[Tuple[int, int]]] = defaultdict(set)
        for (s_k, r_k), d in cb.sr_state.items():
            for o_k in d:
                m[s_k].add((r_k, o_k))
        return m

    s_to_ro_full = build_s_to_ro(cb_full)
    s_to_ro_glob20 = build_s_to_ro(cb_glob20)
    s_to_ro_20 = build_s_to_ro(cb_20)

    subj_events: Dict[int, List[Quad]] = defaultdict(list)
    sr_events: Dict[Tuple[int, int], List[Quad]] = defaultdict(list)
    for q in ds.train + ds.valid:
        subj_events[q.s].append(q)
        sr_events[(q.s, q.r)].append(q)

    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)
    fallback_sorted = [e for e, _ in sorted(bb_raw.fallback_order.items(), key=lambda kv: kv[1])]

    # Compute per-day sampling budget if max_queries > 0
    total_unique = sum(len({(q.s, q.r) for q in dq}) for _, dq in test_by_t)
    per_day_cap = None
    if max_queries > 0 and max_queries < total_unique:
        per_day_cap = max(1, math.ceil(max_queries / len(test_by_t)))

    rng = random.Random(2026)
    snapshots: List[Dict[str, Any]] = []

    def pad_top_k(scores: Dict[int, float]) -> List[int]:
        cands = [e for e, _ in bb_raw.top_k(scores, k=k)]
        if len(cands) < k:
            cset = set(cands)
            for e in fallback_sorted:
                if e not in cset:
                    cands.append(e)
                    cset.add(e)
                    if len(cands) == k:
                        break
        return cands

    for t, day_quads in test_by_t:
        by_sr: Dict[Tuple[int, int], List[Quad]] = defaultdict(list)
        for q in day_quads:
            by_sr[(q.s, q.r)].append(q)

        keys = sorted(by_sr.keys())
        if per_day_cap is not None and len(keys) > per_day_cap:
            rng.shuffle(keys)
            keys = keys[:per_day_cap]

        for s, r in keys:
            base_sc = bb_raw.score_query(s, r, t)
            cands = pad_top_k(base_sc)
            cset = set(cands)

            # Raw-40
            raw_sr = [e for e in sr_events.get((s, r), []) if e.t < t][-15:]
            raw_s = [e for e in subj_events.get(s, [])[-80:] if e.t < t and e.o in cset][-30:]
            seen_q = set()
            raw_merged = []
            for ev in sorted(raw_sr + raw_s, key=lambda e: e.t):
                if ev not in seen_q:
                    seen_q.add(ev)
                    raw_merged.append(ev)
            raw_hist_str = "\n".join(
                f"[t-{t - e.t}d] ({ds.id2ent[e.s]}, {ds.id2rel[e.r]}, {ds.id2ent[e.o]})"
                for e in raw_merged[-40:]
            ) or "(None)"

            # L0 Hot Trajectory (last hot_window days, exact chronological order, up to 8 events)
            hot_evs = [
                e for e in subj_events.get(s, [])[-80:]
                if 0 < (t - e.t) <= hot_window and (e.r == r or e.o in cset)
            ][-8:]
            l0_str = "\n".join(
                f"[t-{t - e.t}d] ({ds.id2ent[e.s]}, {ds.id2rel[e.r]}, {ds.id2ent[e.o]})"
                for e in hot_evs
            ) or f"(No events in last {hot_window}d)"

            # Adaptive slot budget: total 18 lines = |L0| + |L1| so sparse L0 never starves L1!
            l1_slots = max(8, 18 - len(hot_evs))
            flat_str = extract_l1_lines(ds, cb_full, s_to_ro_full, s, r, t, cset, max_lines=18)
            glob20_str = extract_l1_lines(ds, cb_glob20, s_to_ro_glob20, s, r, t, cset, max_lines=18)
            l1_nat_str = extract_l1_lines(ds, cb_full, s_to_ro_full, s, r, t, cset, max_lines=l1_slots)
            l1_20_str = extract_l1_lines(ds, cb_20, s_to_ro_20, s, r, t, cset, max_lines=l1_slots)
            cand_lines = "\n".join(f"[{i+1}] {ds.id2ent[e]}" for i, e in enumerate(cands))
            q_hdr = f"Query: ({ds.id2ent[s]}, {ds.id2rel[r]}, ?, t={t})\n\n"

            prompts = {
                "raw40": f"{q_hdr}Historical Events (Raw Log, up to 40):\n{raw_hist_str}\n\nCandidates:\n{cand_lines}",
                "flat": f"{q_hdr}Compacted Historical Summary (L1 Only):\n{flat_str}\n\nCandidates:\n{cand_lines}",
                "global20": f"{q_hdr}Compacted Historical Summary (Global Top-20%):\n{glob20_str}\n\nCandidates:\n{cand_lines}",
                "twotier_adapt_nat": (
                    f"{q_hdr}L0 Recent Exact Trajectory (last {hot_window}d):\n{l0_str}\n\n"
                    f"L1 Long-Term Compacted Memory (Natural):\n{l1_nat_str}\n\nCandidates:\n{cand_lines}"
                ),
                "twotier_adapt_20": (
                    f"{q_hdr}L0 Recent Exact Trajectory (last {hot_window}d):\n{l0_str}\n\n"
                    f"L1 Long-Term Compacted Memory (20% Per-Subject Quota):\n{l1_20_str}\n\nCandidates:\n{cand_lines}"
                ),
            }

            snapshots.append({
                "qid": f"{t}_{s}_{r}",
                "t": t,
                "s": s,
                "r": r,
                "true_objs": [q.o for q in by_sr[(s, r)]],
                "base_scores": base_sc,
                "cands": cands,
                "prompts": prompts,
            })

        # Online test-day ingestion strictly AFTER scoring day t
        bb_raw.ingest(day_quads, update_fallback=False)
        cb_full.ingest(day_quads, update_fallback=False)
        cb_glob20.ingest(day_quads, update_fallback=False)
        cb_20.ingest(day_quads, update_fallback=False)
        for q in day_quads:
            subj_events[q.s].append(q)
            sr_events[(q.s, q.r)].append(q)
            s_to_ro_full[q.s].add((q.r, q.o))
            s_to_ro_glob20[q.s].add((q.r, q.o))
            s_to_ro_20[q.s].add((q.r, q.o))

    if max_queries > 0 and len(snapshots) > max_queries:
        snapshots = snapshots[:max_queries]

    return snapshots, filter_idx, bb_raw.fallback_order


def run_arm_with_cache(
    arm: str,
    snapshots: List[Dict[str, Any]],
    cache_path: Path,
    api_key: str,
    base_url: str,
    model: str,
    max_workers: int,
    k: int = 20,
) -> Dict[str, Dict[str, Any]]:
    """Run one arm concurrently with automatic JSONL checkpointing & resume."""
    done: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("ok"):
                    done[rec["qid"]] = rec
            except json.JSONDecodeError:
                continue

    todo = [sn for sn in snapshots if sn["qid"] not in done]
    print(f"  [{arm}] total={len(snapshots)}, cached={len(done)}, todo={len(todo)}", flush=True)
    if not todo:
        return done

    def _call(sn: Dict[str, Any]) -> Dict[str, Any]:
        parsed, meta = call_model_json(
            api_key=api_key,
            base_url=base_url,
            model=model,
            system_prompt=SYS_COMPACT_RERANK,
            user_prompt=sn["prompts"][arm],
            max_tokens=256,
            timeout=120,
            retries=3,
        )
        ranking = _parse_ranking(parsed, k)
        return {
            "qid": sn["qid"],
            "ranking": ranking,
            "ok": bool(meta.get("ok")) and len(ranking) > 0,
            "prompt_tokens": meta.get("prompt_tokens", 0),
            "completion_tokens": meta.get("completion_tokens", 0),
            "latency_ms": meta.get("latency_ms", 0.0),
        }

    t0 = time.perf_counter()
    completed = 0
    with cache_path.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_call, sn) for sn in todo]
            for fut in as_completed(futs):
                rec = fut.result()
                done[rec["qid"]] = rec
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                completed += 1
                if completed % 250 == 0 or completed == len(todo):
                    fout.flush()
                    el = time.perf_counter() - t0
                    print(
                        f"    [{arm}] {completed}/{len(todo)} ({completed/max(el,1e-6):.1f} q/s, {el:.1f}s)",
                        flush=True,
                    )
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="icews14", choices=["icews14", "icews18", "icews0515"])
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--max-queries", type=int, default=0, help="0 = 100% FULL test set")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--hot-window", type=int, default=14)
    parser.add_argument("--arms", default="raw40,flat,global20,twotier_adapt_nat,twotier_adapt_20")
    args = parser.parse_args()

    t_all = time.perf_counter()
    mvp_dir = Path(__file__).resolve().parent.parent
    runs_dir = mvp_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    model_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    ds = ICEWS14Dataset(mvp_dir / "data" / args.dataset)
    print(f"Building strict tau < t snapshots for {args.dataset.upper()} (max_queries={args.max_queries})...", flush=True)
    snapshots, filter_idx, fallback_order = build_snapshots(ds, args.max_queries, k=20, hot_window=args.hot_window)
    n_facts = sum(len(sn["true_objs"]) for sn in snapshots)
    print(f"Prepared {len(snapshots)} unique queries ({n_facts} test facts).", flush=True)

    # Base ranks
    base_ranks: List[int] = []
    for sn in snapshots:
        for o_true in sn["true_objs"]:
            base_ranks.append(
                compute_filtered_rank(sn["base_scores"], o_true, filter_idx[(sn["s"], sn["r"], sn["t"])], fallback_order)
            )
    base_summary = {k: round(v, 4) if isinstance(v, float) else v for k, v in summarize_ranks(base_ranks).items()}

    def _apply_rrf_fusion(base_scores: Dict[int, float], cands: List[int], ranking: List[int], alpha: float = 0.5) -> Dict[int, float]:
        if not ranking:
            return dict(base_scores)
        out = dict(base_scores)
        cand_set = set(cands)
        outside_max = max((sc for e, sc in base_scores.items() if e not in cand_set), default=0.0)
        llm_pos = {cands[cid - 1]: pos for pos, cid in enumerate(ranking, start=1)}
        fused = []
        for b_pos, e in enumerate(cands, start=1):
            l_pos = llm_pos.get(e, len(cands) + 5)
            sc_f = 1.0 / (b_pos + 5.0) + alpha / (l_pos + 5.0)
            fused.append((e, sc_f))
        fused.sort(key=lambda kv: -kv[1])
        n = len(fused)
        for idx, (e, _) in enumerate(fused):
            out[e] = outside_max + 1.0 + (n - idx) * 0.01
        return out

    arm_ranks: Dict[str, List[int]] = {}
    arm_fused_ranks: Dict[str, List[int]] = {}
    arm_reports: Dict[str, Any] = {}

    for arm in arms:
        cache_path = runs_dir / f"vllm_cache_{args.dataset}_{model_slug}_{args.max_queries}_{arm}.jsonl"
        res_map = run_arm_with_cache(
            arm, snapshots, cache_path, args.api_key, args.base_url, args.model, args.workers
        )
        ranks: List[int] = []
        fused_ranks: List[int] = []
        ptoks, lats = [], []
        ok_cnt = 0
        corr, reg = 0, 0
        f_corr, f_reg = 0, 0
        idx_fact = 0
        for sn in snapshots:
            rec = res_map.get(sn["qid"], {})
            ranking = rec.get("ranking") or []
            if rec.get("ok"):
                ok_cnt += 1
            ptoks.append(rec.get("prompt_tokens", 0))
            lats.append(rec.get("latency_ms", 0.0))
            sc = _apply_closed_rerank(sn["base_scores"], sn["cands"], ranking) if ranking else sn["base_scores"]
            sc_f = _apply_rrf_fusion(sn["base_scores"], sn["cands"], ranking, alpha=0.5) if ranking else sn["base_scores"]
            for o_true in sn["true_objs"]:
                rk = compute_filtered_rank(sc, o_true, filter_idx[(sn["s"], sn["r"], sn["t"])], fallback_order)
                rk_f = compute_filtered_rank(sc_f, o_true, filter_idx[(sn["s"], sn["r"], sn["t"])], fallback_order)
                ranks.append(rk)
                fused_ranks.append(rk_f)
                b_rk = base_ranks[idx_fact]
                if b_rk > 1 and rk == 1:
                    corr += 1
                elif b_rk == 1 and rk > 1:
                    reg += 1
                if b_rk > 1 and rk_f == 1:
                    f_corr += 1
                elif b_rk == 1 and rk_f > 1:
                    f_reg += 1
                idx_fact += 1
        arm_ranks[arm] = ranks
        arm_fused_ranks[arm] = fused_ranks
        lats.sort()
        s = summarize_ranks(ranks)
        sf = summarize_ranks(fused_ranks)
        arm_reports[arm] = {
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()},
            "fused_rrf": {
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in sf.items()},
                "corrections_h1": f_corr,
                "regressions_h1": f_reg,
                "net_h1": f_corr - f_reg,
                "vs_base_bootstrap95": paired_bootstrap_ci(fused_ranks, base_ranks),
            },
            "parse_rate_pct": round(100.0 * ok_cnt / max(len(snapshots), 1), 2),
            "avg_prompt_tokens": round(sum(ptoks) / max(len(ptoks), 1), 1),
            "p50_ms": round(lats[int(0.50 * len(lats))], 1) if lats else 0.0,
            "p95_ms": round(lats[int(0.95 * len(lats))], 1) if lats else 0.0,
            "corrections_h1": corr,
            "regressions_h1": reg,
            "net_h1": corr - reg,
            "vs_base_bootstrap95": paired_bootstrap_ci(ranks, base_ranks),
        }

    # Add vs_raw40 bootstrap CI if raw40 was run
    if "raw40" in arm_ranks:
        for arm in arms:
            if arm != "raw40":
                arm_reports[arm]["vs_raw40_bootstrap95"] = paired_bootstrap_ci(arm_ranks[arm], arm_ranks["raw40"])
                arm_reports[arm]["fused_rrf"]["vs_raw40_bootstrap95"] = paired_bootstrap_ci(
                    arm_fused_ranks[arm], arm_fused_ranks["raw40"]
                )

    report = {
        "dataset": args.dataset,
        "model": args.model,
        "n_queries": len(snapshots),
        "n_facts": n_facts,
        "base": base_summary,
        "arms": arm_reports,
        "wall_sec": round(time.perf_counter() - t_all, 1),
    }
    out_path = runs_dir / f"vllm_{args.dataset}_{model_slug}_{args.max_queries}_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
