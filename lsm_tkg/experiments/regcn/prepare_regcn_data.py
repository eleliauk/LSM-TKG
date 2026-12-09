"""
Export LSM-TKG compacted graphs into 100% official Lee-zix/RE-GCN directory format:
  stat.txt, entity2id.txt, relation2id.txt, train.txt, valid.txt, test.txt
Creates 4 variants per dataset (raw_100pct, lsm_natural, lsm_20pct_countevict, sw_20pct)
under mvp/regcn_data/<dataset>_<variant>/ so official RE-GCN runs with ZERO code edits.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from data_loader import ICEWS14Dataset, Quad
from eval_p1_system_controls import TrackedCompactedBackbone


def write_regcn_dir(
    dst: Path,
    ds: ICEWS14Dataset,
    train_quads: List[Quad],
    valid_quads: List[Quad],
    test_quads: List[Quad],
) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "stat.txt").write_text(f"{ds.num_entities}\t{ds.num_relations}\t0\n", encoding="utf-8")
    (dst / "entity2id.txt").write_text(
        "".join(f"{name}\t{eid}\n" for eid, name in enumerate(ds.id2ent)), encoding="utf-8"
    )
    (dst / "relation2id.txt").write_text(
        "".join(f"{name}\t{rid}\n" for rid, name in enumerate(ds.id2rel)), encoding="utf-8"
    )
    for fname, quads in (("train.txt", train_quads), ("valid.txt", valid_quads), ("test.txt", test_quads)):
        sorted_q = sorted(quads, key=lambda q: (q.t, q.s, q.r, q.o))
        lines = [f"{q.s}\t{q.r}\t{q.o}\t{q.t}\t0\n" for q in sorted_q]
        (dst / fname).write_text("".join(lines), encoding="utf-8")


def cb_to_split_quads(cb: TrackedCompactedBackbone, max_train_t: int) -> Tuple[List[Quad], List[Quad]]:
    tr, va = [], []
    for (s, r), d in cb.sr_state.items():
        for o, (lt, _m) in d.items():
            q = Quad(s=s, r=r, o=o, t=lt)
            if lt <= max_train_t:
                tr.append(q)
            else:
                va.append(q)
    return tr, va


def export_dataset(mvp_dir: Path, name: str) -> None:
    ds = ICEWS14Dataset(mvp_dir / "data" / name)
    out_root = mvp_dir / "regcn_data"
    hist = ds.train + ds.valid
    n_hist = len(hist)
    max_train_t = max(q.t for q in ds.train)
    t_test_start = min(q.t for q in ds.test)
    budget_20 = max(1, int(n_hist * 0.20))

    # 1. Raw 100%
    write_regcn_dir(out_root / f"{name}_raw_100pct", ds, ds.train, ds.valid, ds.test)

    # 2. LSM Natural Lossless
    cb_nat = TrackedCompactedBackbone(ds.num_entities, track_counts=False)
    cb_nat.ingest(ds.train, update_fallback=True)
    cb_nat.ingest(ds.valid, update_fallback=False)
    tr_nat, va_nat = cb_to_split_quads(cb_nat, max_train_t)
    write_regcn_dir(out_root / f"{name}_lsm_natural", ds, tr_nat, va_nat, ds.test)

    # 3. LSM 20% Per-Subject Quota + Decoupled CountEvict
    q_sr, q_s, q_o = cb_nat.prune_per_subject_mass(budget_20, t_test_start, min_per_subj=3)
    cb_20 = TrackedCompactedBackbone(ds.num_entities, track_counts=True)
    cb_20.ingest(ds.train, update_fallback=True)
    cb_20.ingest(ds.valid, update_fallback=False)
    cb_20.prune_by_fixed_quota(q_sr, q_s, q_o, mode="count_only")
    tr_20, va_20 = cb_to_split_quads(cb_20, max_train_t)
    write_regcn_dir(out_root / f"{name}_lsm_20pct_countevict", ds, tr_20, va_20, ds.test)

    # 4. Sliding Window 20%
    sw_sub = hist[-budget_20:]
    tr_sw = [q for q in sw_sub if q.t <= max_train_t]
    va_sw = [q for q in sw_sub if q.t > max_train_t]
    write_regcn_dir(out_root / f"{name}_sw_20pct", ds, tr_sw, va_sw, ds.test)

    print(
        f"[{name.upper()}] raw={n_hist} | lsm_nat={len(tr_nat)+len(va_nat)} ({100*(len(tr_nat)+len(va_nat))/n_hist:.1f}%) "
        f"| lsm_20={len(tr_20)+len(va_20)} ({100*(len(tr_20)+len(va_20))/n_hist:.1f}%) "
        f"| sw_20={len(tr_sw)+len(va_sw)} ({100*(len(tr_sw)+len(va_sw))/n_hist:.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    for ds_name in ("icews14", "icews18"):
        export_dataset(root, ds_name)
