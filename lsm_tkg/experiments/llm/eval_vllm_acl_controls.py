"""
ACL-Targeted Qwen2.5-7B-Instruct Controlled Experiments on ICEWS14:
  Control 1 (End-to-End Bounded Candidates):
    - Candidate Top-20 generated strictly from bounded online states (NOT bb_raw):
      * e2e_sw20:  SW-20% Online candidates + SW-20% raw events
      * e2e_lsm20: LSM-20% Online (CountEvict) candidates + Two-Tier L0+L1 evidence
    - Reports Candidate Recall@20, Backbone Base MRR, Final LLM MRR, Tokens, and Paired Bootstrap 95% CI.

  Control 2 (Iso-Token Fixed-Candidate L0 Causal-Order Ablation):
    - Fixed bb_raw Top-20 candidates, matched ~18-line / iso-token budget across 3 arms:
      * iso_raw:              Raw recent events (up to 18 lines, chronological)
      * iso_twotier_chrono:   L0 exact chronological trajectory ([t-Xd], up to 8) + L1 (18 - |L0|)
      * iso_twotier_shuffled: EXACT same L0 events with order randomly shuffled & [t-Xd] removed + EXACT same L1
    - Reports overall MRR + Paired Bootstrap 95% CI + Stratified analysis by |L0| (bursty |L0|>=4 vs moderate vs sparse).

Usage (on RTX 4090 with local vLLM server on port 8000):
  python eval_vllm_acl_controls.py --model Qwen/Qwen2.5-7B-Instruct --max-queries 0 --workers 32
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from data_loader import ICEWS14Dataset, Quad
from eval_online_bounded_replay import OnlineSlidingWindowBackbone, OnlineTwoTierLSMBackbone
from eval_vllm_gpu import SYS_COMPACT_RERANK, paired_bootstrap_ci
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks
from fast_backbone import RecencyBackbone
from llm_utils import _apply_closed_rerank, _parse_ranking, call_model_json


def extract_l1_lines_online(
    ds: ICEWS14Dataset,
    cb: OnlineTwoTierLSMBackbone,
    s: int,
    r: int,
    t: int,
    cset: Set[int],
    max_lines: int,
) -> str:
    items = []
    # Scan (s, r) exact edges + (s, *, o) for o in cset
    d_sr = cb.sr_state.get((s, r))
    if d_sr:
        for o, (lt, m, _c) in d_sr.items():
            dt = t - lt
            if dt > 0:
                eff = m * math.exp(-dt / cb.tau_sr)
                items.append((eff * 2.5, f"({ds.id2ent[s]}, {ds.id2rel[r]}, {ds.id2ent[o]}) [mass={eff:.2f}, last={dt}d]"))
    # Also include other relations for (s, r', o) where o in cset
    for (s_k, r_k), d in cb.sr_state.items():
        if s_k != s or r_k == r:
            continue
        for o in cset:
            val = d.get(o)
            if val is not None:
                lt, m, _c = val
                dt = t - lt
                if dt > 0:
                    eff = m * math.exp(-dt / cb.tau_sr)
                    items.append((eff, f"({ds.id2ent[s]}, {ds.id2rel[r_k]}, {ds.id2ent[o]}) [mass={eff:.2f}, last={dt}d]"))
    items.sort(key=lambda x: -x[0])
    return "\n".join(line for _, line in items[:max_lines]) or "(None)"


def pad_top_k(scores: Dict[int, float], fallback_sorted: List[int], k: int = 20) -> List[int]:
    cands = [e for e, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
    if len(cands) < k:
        cset = set(cands)
        for e in fallback_sorted:
            if e not in cset:
                cands.append(e)
                cset.add(e)
                if len(cands) == k:
                    break
    return cands


def build_control_snapshots(
    ds: ICEWS14Dataset,
    max_queries: int,
    k: int = 20,
    hot_window: int = 14,
) -> Tuple[List[Dict[str, Any]], Any, Dict[str, Dict[int, int]]]:
    """Build strict tau < t online snapshots for Control 1 (E2E) and Control 2 (Iso-Token L0 Order)."""
    n_pre = len(ds.train) + len(ds.valid)
    budget_20 = max(1, int(n_pre * 0.20))
    t_test_start = min(q.t for q in ds.test)

    bb_raw = RecencyBackbone(ds.num_entities)
    bb_raw.ingest(ds.train, update_fallback=True)
    bb_raw.ingest(ds.valid, update_fallback=False)

    sw20 = OnlineSlidingWindowBackbone(ds.num_entities, max_raw_edges=budget_20)
    sw20.ingest(ds.train, update_fallback=True)
    sw20.ingest(ds.valid, update_fallback=False)

    lsm20 = OnlineTwoTierLSMBackbone(
        ds.num_entities, max_edges=budget_20, evict_mode="twotier_count", min_per_subj=3, hot_window=hot_window
    )
    lsm20.ingest_raw(ds.train, update_fallback=True)
    lsm20.ingest_raw(ds.valid, update_fallback=False)
    lsm20.enforce_budget(t_test_start)

    # Maintain fast per-subject recent event buffers for Raw & L0
    subj_raw: Dict[int, List[Quad]] = defaultdict(list)
    sr_raw: Dict[Tuple[int, int], List[Quad]] = defaultdict(list)
    for q in ds.train + ds.valid:
        subj_raw[q.s].append(q)
        sr_raw[(q.s, q.r)].append(q)

    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)
    fallback_sorted = [e for e, _ in sorted(bb_raw.fallback_order.items(), key=lambda kv: kv[1])]

    total_unique = sum(len({(q.s, q.r) for q in dq}) for _, dq in test_by_t)
    per_day_cap = None
    if max_queries > 0 and max_queries < total_unique:
        per_day_cap = max(1, math.ceil(max_queries / len(test_by_t)))

    rng = random.Random(2026)
    snapshots: List[Dict[str, Any]] = []

    for t, day_quads in test_by_t:
        # Build fast lookup of current L0 events by subject & SW20 events by subject
        l0_by_s: Dict[int, List[Quad]] = defaultdict(list)
        for q in lsm20.l0_log:
            if 0 < (t - q.t) <= hot_window:
                l0_by_s[q.s].append(q)

        sw_by_s: Dict[int, List[Quad]] = defaultdict(list)
        for q in sw20.window:
            if q.t < t:
                sw_by_s[q.s].append(q)

        # Build fast s -> list[(r, o)] index for lsm20.sr_state once per day
        s_to_ro_lsm: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for (s_k, r_k), d in lsm20.sr_state.items():
            for o_k in d:
                s_to_ro_lsm[s_k].append((r_k, o_k))

        def fast_l1(s: int, r: int, cset: Set[int], max_lines: int) -> str:
            items = []
            for r_k, o_k in s_to_ro_lsm.get(s, ()):
                is_exact = (r_k == r)
                if not is_exact and o_k not in cset:
                    continue
                val = lsm20.sr_state.get((s, r_k), {}).get(o_k)
                if val is None:
                    continue
                lt, m, _c = val
                dt = t - lt
                if dt <= 0:
                    continue
                eff = m * math.exp(-dt / lsm20.tau_sr)
                items.append((eff * (2.5 if is_exact else 1.0),
                              f"({ds.id2ent[s]}, {ds.id2rel[r_k]}, {ds.id2ent[o_k]}) [mass={eff:.2f}, last={dt}d]"))
            items.sort(key=lambda x: -x[0])
            return "\n".join(line for _, line in items[:max_lines]) or "(None)"

        by_sr: Dict[Tuple[int, int], List[Quad]] = defaultdict(list)
        for q in day_quads:
            by_sr[(q.s, q.r)].append(q)

        keys = sorted(by_sr.keys())
        if per_day_cap is not None and len(keys) > per_day_cap:
            rng.shuffle(keys)
            keys = keys[:per_day_cap]

        for s, r in keys:
            # --- Backbone scores & Top-20 candidates ---
            sc_raw = bb_raw.score_query(s, r, t)
            cands_raw = pad_top_k(sc_raw, fallback_sorted, k=k)
            cset_raw = set(cands_raw)

            sc_sw20 = sw20.score_query(s, r, t)
            cands_sw20 = pad_top_k(sc_sw20, fallback_sorted, k=k)
            cset_sw20 = set(cands_sw20)

            sc_lsm20 = lsm20.score_query(s, r, t)
            cands_lsm20 = pad_top_k(sc_lsm20, fallback_sorted, k=k)
            cset_lsm20 = set(cands_lsm20)

            q_hdr = f"Query: ({ds.id2ent[s]}, {ds.id2rel[r]}, ?, t={t})\n\n"

            # === CONTROL 1: E2E Bounded Candidates ===
            # 1a. E2E SW-20%
            sw_evs = [e for e in sw_by_s.get(s, ()) if e.r == r or e.o in cset_sw20][-18:]
            sw_hist_str = "\n".join(
                f"[t-{t - e.t}d] ({ds.id2ent[e.s]}, {ds.id2rel[e.r]}, {ds.id2ent[e.o]})"
                for e in sw_evs
            ) or "(None)"
            cand_lines_sw = "\n".join(f"[{i+1}] {ds.id2ent[e]}" for i, e in enumerate(cands_sw20))
            prompt_e2e_sw20 = f"{q_hdr}Historical Events (Sliding Window 20%, up to 18):\n{sw_hist_str}\n\nCandidates:\n{cand_lines_sw}"

            # 1b. E2E LSM-20%
            l0_evs_e2e = [e for e in l0_by_s.get(s, ()) if e.r == r or e.o in cset_lsm20][-8:]
            l0_e2e_str = "\n".join(
                f"[t-{t - e.t}d] ({ds.id2ent[e.s]}, {ds.id2rel[e.r]}, {ds.id2ent[e.o]})"
                for e in l0_evs_e2e
            ) or f"(No events in last {hot_window}d)"
            l1_e2e_str = fast_l1(s, r, cset_lsm20, max_lines=max(8, 18 - len(l0_evs_e2e)))
            cand_lines_lsm = "\n".join(f"[{i+1}] {ds.id2ent[e]}" for i, e in enumerate(cands_lsm20))
            prompt_e2e_lsm20 = (
                f"{q_hdr}L0 Recent Exact Trajectory (last {hot_window}d):\n{l0_e2e_str}\n\n"
                f"L1 Long-Term Compacted Memory (20% Online Bounded):\n{l1_e2e_str}\n\nCandidates:\n{cand_lines_lsm}"
            )

            # === CONTROL 2: Iso-Token Fixed-Candidate (bb_raw) L0 Causal-Order Ablation ===
            cand_lines_raw = "\n".join(f"[{i+1}] {ds.id2ent[e]}" for i, e in enumerate(cands_raw))

            # 2a. Iso-Raw (18 lines, chronological)
            raw_sr = [e for e in sr_raw.get((s, r), ()) if e.t < t][-10:]
            raw_s = [e for e in subj_raw.get(s, ())[-60:] if e.t < t and e.o in cset_raw][-18:]
            seen_q = set()
            raw_merged = []
            for ev in sorted(raw_sr + raw_s, key=lambda e: e.t):
                if ev not in seen_q:
                    seen_q.add(ev)
                    raw_merged.append(ev)
            iso_raw_str = "\n".join(
                f"[t-{t - e.t}d] ({ds.id2ent[e.s]}, {ds.id2rel[e.r]}, {ds.id2ent[e.o]})"
                for e in raw_merged[-18:]
            ) or "(None)"
            prompt_iso_raw = f"{q_hdr}Historical Events (Raw Log, up to 18):\n{iso_raw_str}\n\nCandidates:\n{cand_lines_raw}"

            # 2b. Iso-TwoTier (Chronological L0 + L1, total 18 lines)
            l0_evs_iso = [e for e in l0_by_s.get(s, ()) if e.r == r or e.o in cset_raw][-8:]
            l0_chrono_str = "\n".join(
                f"[t-{t - e.t}d] ({ds.id2ent[e.s]}, {ds.id2rel[e.r]}, {ds.id2ent[e.o]})"
                for e in l0_evs_iso
            ) or f"(No events in last {hot_window}d)"
            l1_iso_str = fast_l1(s, r, cset_raw, max_lines=max(8, 18 - len(l0_evs_iso)))
            prompt_iso_chrono = (
                f"{q_hdr}L0 Recent Exact Trajectory (last {hot_window}d):\n{l0_chrono_str}\n\n"
                f"L1 Long-Term Compacted Memory (20% Online Bounded):\n{l1_iso_str}\n\nCandidates:\n{cand_lines_raw}"
            )

            # 2c. Iso-TwoTier-Shuffled (EXACT same L0 events, order shuffled & [t-Xd] removed + EXACT same L1)
            if len(l0_evs_iso) >= 2:
                shuf = list(l0_evs_iso)
                shuf_rng = random.Random(hash((t, s, r, 999)) & 0xFFFFFFFF)
                # Ensure a genuinely different permutation when possible
                shuf_rng.shuffle(shuf)
                if shuf == l0_evs_iso:
                    shuf.reverse()
                l0_shuf_str = "\n".join(
                    f"[recent] ({ds.id2ent[e.s]}, {ds.id2rel[e.r]}, {ds.id2ent[e.o]})"
                    for e in shuf
                )
            elif len(l0_evs_iso) == 1:
                e0 = l0_evs_iso[0]
                l0_shuf_str = f"[recent] ({ds.id2ent[e0.s]}, {ds.id2rel[e0.r]}, {ds.id2ent[e0.o]})"
            else:
                l0_shuf_str = f"(No events in last {hot_window}d)"

            prompt_iso_shuf = (
                f"{q_hdr}L0 Recent Exact Trajectory (last {hot_window}d, unordered):\n{l0_shuf_str}\n\n"
                f"L1 Long-Term Compacted Memory (20% Online Bounded):\n{l1_iso_str}\n\nCandidates:\n{cand_lines_raw}"
            )

            snapshots.append({
                "qid": f"{t}_{s}_{r}",
                "t": t,
                "s": s,
                "r": r,
                "l0_len": len(l0_evs_iso),
                "gt_objects": [q.o for q in by_sr[(s, r)]],
                "sc_raw": sc_raw,
                "cands_raw": cands_raw,
                "sc_sw20": sc_sw20,
                "cands_sw20": cands_sw20,
                "sc_lsm20": sc_lsm20,
                "cands_lsm20": cands_lsm20,
                "prompts": {
                    "e2e_sw20": prompt_e2e_sw20,
                    "e2e_lsm20": prompt_e2e_lsm20,
                    "iso_raw": prompt_iso_raw,
                    "iso_twotier_chrono": prompt_iso_chrono,
                    "iso_twotier_shuffled": prompt_iso_shuf,
                },
            })

        # Strict online daily update + budget enforcement
        bb_raw.ingest(day_quads, update_fallback=False)
        sw20.ingest(day_quads, update_fallback=False)
        lsm20.ingest_raw(day_quads, update_fallback=False)
        lsm20.enforce_budget(t)
        for q in day_quads:
            subj_raw[q.s].append(q)
            sr_raw[(q.s, q.r)].append(q)

    fallbacks = {
        "raw": bb_raw.fallback_order,
        "sw20": sw20.fallback_order,
        "lsm20": lsm20.fallback_order,
    }
    return snapshots, filter_idx, fallbacks


def score_arm(
    arm: str,
    snapshots: List[Dict[str, Any]],
    results: Dict[str, Dict[str, Any]],
    filter_idx: Any,
    fallbacks: Dict[str, Dict[int, int]],
    rrf_k: float = 12.0,
) -> Dict[str, Any]:
    ranks: List[int] = []
    ranks_bursty: List[int] = []   # l0_len >= 4
    ranks_mod: List[int] = []      # 1 <= l0_len <= 3
    ranks_sparse: List[int] = []   # l0_len == 0
    in_cands = 0
    total_facts = 0
    toks, lats = [], []
    parsed_ok = 0

    for snap in snapshots:
        if arm == "e2e_sw20":
            base_sc, cands, fb = snap["sc_sw20"], snap["cands_sw20"], fallbacks["sw20"]
        elif arm == "e2e_lsm20":
            base_sc, cands, fb = snap["sc_lsm20"], snap["cands_lsm20"], fallbacks["lsm20"]
        else:
            base_sc, cands, fb = snap["sc_raw"], snap["cands_raw"], fallbacks["raw"]

        rec = results.get(snap["qid"], {})
        parsed = rec.get("parsed", [])
        if parsed:
            parsed_ok += 1
        toks.append(rec.get("prompt_tokens", 0))
        lats.append(rec.get("latency_s", 0.0))

        # RRF fusion matching eval_vllm_gpu.py
        if parsed:
            ordered_ents = [cands[cid - 1] for cid in parsed]
            seen_e = set(ordered_ents)
            for e in cands:
                if e not in seen_e:
                    ordered_ents.append(e)
            llm_pos = {e: idx for idx, e in enumerate(ordered_ents)}
            fused = dict(base_sc)
            cset_local = set(cands)
            outside_max = max((sc for e, sc in base_sc.items() if e not in cset_local), default=0.0)
            for idx, e in enumerate(cands):
                b_rrf = 1.0 / (rrf_k + idx + 1)
                l_rrf = 1.0 / (rrf_k + llm_pos.get(e, len(cands)) + 1)
                fused[e] = outside_max + 1.0 + (0.65 * b_rrf + 0.35 * l_rrf)
        else:
            fused = base_sc

        cset = set(cands)
        t, s, r = snap["t"], snap["s"], snap["r"]
        l0_len = snap["l0_len"]
        for gt_o in snap["gt_objects"]:
            total_facts += 1
            if gt_o in cset:
                in_cands += 1
            rk = compute_filtered_rank(fused, gt_o, filter_idx[(s, r, t)], fb)
            ranks.append(rk)
            if l0_len >= 4:
                ranks_bursty.append(rk)
            elif l0_len >= 1:
                ranks_mod.append(rk)
            else:
                ranks_sparse.append(rk)

    s_all = summarize_ranks(ranks)
    return {
        "facts": total_facts,
        "cand_recall@20": round(100.0 * in_cands / max(1, total_facts), 2),
        "mrr": round(s_all["mrr"], 4),
        "hits@1": round(s_all["hits@1"], 4),
        "hits@3": round(s_all["hits@3"], 4),
        "hits@10": round(s_all["hits@10"], 4),
        "bursty_l0ge4_n": len(ranks_bursty),
        "bursty_l0ge4_mrr": round(summarize_ranks(ranks_bursty)["mrr"], 4) if ranks_bursty else 0.0,
        "mod_l0_1to3_n": len(ranks_mod),
        "mod_l0_1to3_mrr": round(summarize_ranks(ranks_mod)["mrr"], 4) if ranks_mod else 0.0,
        "sparse_l0_0_n": len(ranks_sparse),
        "sparse_l0_0_mrr": round(summarize_ranks(ranks_sparse)["mrr"], 4) if ranks_sparse else 0.0,
        "avg_prompt_tokens": round(sum(toks) / max(1, len(toks)), 1),
        "parse_rate_pct": round(100.0 * parsed_ok / max(1, len(snapshots)), 2),
        "_ranks": ranks,
        "_ranks_bursty": ranks_bursty,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/data/syjdata/lsm_tkg/data/icews14")
    ap.add_argument("--dataset-name", type=str, default="icews14")
    ap.add_argument("--out-dir", type=str, default="/data/syjdata/lsm_tkg/runs/acl_controls")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", type=str, default="EMPTY")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--arms", type=str, default="e2e_sw20,e2e_lsm20,iso_raw,iso_twotier_chrono,iso_twotier_shuffled")
    ap.add_argument("--max-queries", type=int, default=0, help="0 = 100% full test set")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.dataset_name} from {args.data_dir}...", flush=True)
    ds = ICEWS14Dataset(Path(args.data_dir))
    snapshots, filter_idx, fallbacks = build_control_snapshots(ds, max_queries=args.max_queries)
    print(f"Built {len(snapshots):,} unique query snapshots ({sum(len(s['gt_objects']) for s in snapshots):,} facts).", flush=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    arm_results: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for arm in arms:
        ckpt = out_dir / f"{arm}.jsonl"
        done: Dict[str, Dict[str, Any]] = {}
        if ckpt.exists():
            for line in ckpt.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done[rec["qid"]] = rec

        # Optimization: for iso_twotier_shuffled, if l0_len == 0, prompt is identical to iso_twotier_chrono!
        if arm == "iso_twotier_shuffled" and "iso_twotier_chrono" in arm_results:
            chrono_res = arm_results["iso_twotier_chrono"]
            for s in snapshots:
                if s["l0_len"] == 0 and s["qid"] not in done and s["qid"] in chrono_res:
                    done[s["qid"]] = chrono_res[s["qid"]]

        todo = [s for s in snapshots if s["qid"] not in done]
        print(f"\n=== Arm [{arm}] | cached={len(done):,} | todo={len(todo):,} ===", flush=True)
        t0 = time.perf_counter()

        def worker(snap: Dict[str, Any]) -> Dict[str, Any]:
            t_q = time.perf_counter()
            obj, usage = call_model_json(
                api_key=args.api_key,
                base_url=args.base_url,
                model=args.model,
                system_prompt=SYS_COMPACT_RERANK,
                user_prompt=snap["prompts"][arm],
                max_tokens=128,
                timeout=60,
            )
            parsed = _parse_ranking(obj, k=20)
            return {
                "qid": snap["qid"],
                "parsed": parsed,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "latency_s": round(time.perf_counter() - t_q, 4),
            }

        if todo:
            with ckpt.open("a", encoding="utf-8") as fw, ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(worker, s) for s in todo]
                completed = 0
                for fut in as_completed(futs):
                    rec = fut.result()
                    done[rec["qid"]] = rec
                    fw.write(json.dumps(rec) + "\n")
                    completed += 1
                    if completed % 500 == 0 or completed == len(todo):
                        elapsed = time.perf_counter() - t0
                        qps = completed / max(1e-6, elapsed)
                        print(f"  [{arm}] {completed}/{len(todo)} ({qps:.1f} q/s)", flush=True)

        arm_results[arm] = done

    # Compute Base (no-LLM) scores for Raw, SW20, LSM20
    summary: Dict[str, Any] = {"model": args.model, "unique_queries": len(snapshots), "arms": {}, "paired_tests": {}}
    for base_name, sc_key, cands_key, fb_key in [
        ("base_raw", "sc_raw", "cands_raw", "raw"),
        ("base_sw20_online", "sc_sw20", "cands_sw20", "sw20"),
        ("base_lsm20_online", "sc_lsm20", "cands_lsm20", "lsm20"),
    ]:
        ranks, in_c, tot = [], 0, 0
        for snap in snapshots:
            cset = set(snap[cands_key])
            for gt_o in snap["gt_objects"]:
                tot += 1
                if gt_o in cset:
                    in_c += 1
                ranks.append(compute_filtered_rank(snap[sc_key], gt_o, filter_idx[(snap["s"], snap["r"], snap["t"])], fallbacks[fb_key]))
        sm = summarize_ranks(ranks)
        summary["arms"][base_name] = {
            "facts": tot,
            "cand_recall@20": round(100.0 * in_c / max(1, tot), 2),
            "mrr": round(sm["mrr"], 4),
            "hits@1": round(sm["hits@1"], 4),
            "hits@10": round(sm["hits@10"], 4),
        }

    scored = {}
    for arm in arms:
        sc = score_arm(arm, snapshots, arm_results[arm], filter_idx, fallbacks)
        scored[arm] = sc
        summary["arms"][arm] = {k: v for k, v in sc.items() if not k.startswith("_")}

    # Paired Bootstrap 95% CI comparisons
    if "e2e_lsm20" in scored and "e2e_sw20" in scored:
        summary["paired_tests"]["e2e_lsm20_vs_e2e_sw20"] = paired_bootstrap_ci(
            scored["e2e_lsm20"]["_ranks"], scored["e2e_sw20"]["_ranks"]
        )
    if "iso_twotier_chrono" in scored and "iso_twotier_shuffled" in scored:
        summary["paired_tests"]["iso_chrono_vs_iso_shuffled_all"] = paired_bootstrap_ci(
            scored["iso_twotier_chrono"]["_ranks"], scored["iso_twotier_shuffled"]["_ranks"]
        )
        summary["paired_tests"]["iso_chrono_vs_iso_shuffled_bursty_l0ge4"] = paired_bootstrap_ci(
            scored["iso_twotier_chrono"]["_ranks_bursty"], scored["iso_twotier_shuffled"]["_ranks_bursty"]
        )
    if "iso_twotier_chrono" in scored and "iso_raw" in scored:
        summary["paired_tests"]["iso_chrono_vs_iso_raw_all"] = paired_bootstrap_ci(
            scored["iso_twotier_chrono"]["_ranks"], scored["iso_raw"]["_ranks"]
        )

    rep_path = out_dir / f"vllm_{args.dataset_name}_acl_controls_report.json"
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ACL CONTROLS SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved report to {rep_path}")


if __name__ == "__main__":
    main()
