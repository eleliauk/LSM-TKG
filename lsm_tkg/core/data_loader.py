"""Strict streaming data loader for ICEWS14 (supports TLogic JSON & txt formats, zero dependencies)."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Quad:
    s: int
    r: int
    o: int
    t: int  # normalized integer day index


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _load_id_map(data_dir: Path, stem: str) -> Tuple[Dict[int, str], Dict[str, int], str]:
    json_path = data_dir / f"{stem}.json"
    txt_path = data_dir / f"{stem}.txt"
    if json_path.exists():
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        id2name = {int(v): str(k).strip() for k, v in raw.items()}
        name2id = {str(k).strip(): int(v) for k, v in raw.items()}
        return id2name, name2id, json_path.name
    id2name = {}
    name2id = {}
    with txt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                parts = line.rsplit(" ", 1)
            a, b = parts[0].strip(), parts[1].strip()
            if b.isdigit() and not a.isdigit():
                idx, name = int(b), a
            elif a.isdigit() and not b.isdigit():
                idx, name = int(a), b
            else:
                idx, name = int(b), a
            id2name[idx] = name
            name2id[name] = idx
    return id2name, name2id, txt_path.name


def _parse_time(raw: str, date_origin: List[datetime | None]) -> int:
    raw = raw.strip()
    if raw.isdigit():
        return int(raw)
    dt = datetime.strptime(raw[:10], "%Y-%m-%d")
    if date_origin[0] is None:
        date_origin[0] = dt
    return (dt - date_origin[0]).days


def _load_quads(
    path: Path,
    ent2id: Dict[str, int],
    rel2id: Dict[str, int],
    ts2id: Dict[str, int],
    date_origin: List[datetime | None],
) -> List[Quad]:
    quads: List[Quad] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                parts = line.split()
            s_raw, r_raw, o_raw, t_raw = parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3].strip()
            s = int(s_raw) if s_raw.isdigit() else ent2id[s_raw]
            r = int(r_raw) if r_raw.isdigit() else rel2id[r_raw]
            o = int(o_raw) if o_raw.isdigit() else ent2id[o_raw]
            if t_raw in ts2id:
                t = ts2id[t_raw]
            else:
                t = _parse_time(t_raw, date_origin)
            quads.append(Quad(s=s, r=r, o=o, t=t))
    return quads


class ICEWS14Dataset:
    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.id2ent, self.ent2id, ent_file = _load_id_map(self.data_dir, "entity2id")
        self.id2rel, self.rel2id, rel_file = _load_id_map(self.data_dir, "relation2id")
        ts_path = self.data_dir / "ts2id.json"
        ts2id: Dict[str, int] = (
            {str(k): int(v) for k, v in json.loads(ts_path.read_text(encoding="utf-8")).items()}
            if ts_path.exists()
            else {}
        )

        date_origin: List[datetime | None] = [None]
        train_raw = _load_quads(self.data_dir / "train.txt", self.ent2id, self.rel2id, ts2id, date_origin)
        valid_raw = _load_quads(self.data_dir / "valid.txt", self.ent2id, self.rel2id, ts2id, date_origin)
        test_raw = _load_quads(self.data_dir / "test.txt", self.ent2id, self.rel2id, ts2id, date_origin)

        all_ts = sorted({q.t for q in train_raw + valid_raw + test_raw})
        diffs = [b - a for a, b in zip(all_ts, all_ts[1:]) if b > a]
        self.time_step = min(diffs) if diffs else 1
        t_min = all_ts[0]

        def norm(qs: List[Quad]) -> List[Quad]:
            return [Quad(q.s, q.r, q.o, (q.t - t_min) // self.time_step) for q in qs]

        self.train = norm(train_raw)
        self.valid = norm(valid_raw)
        self.test = norm(test_raw)

        self.num_entities = max(
            max(self.id2ent.keys()) + 1,
            max(max(q.s, q.o) for q in self.train + self.valid + self.test) + 1,
        )
        self.num_relations = max(
            max(self.id2rel.keys()) + 1,
            max(q.r for q in self.train + self.valid + self.test) + 1,
        )

        max_train_t = max(q.t for q in self.train)
        min_valid_t = min(q.t for q in self.valid)
        max_valid_t = max(q.t for q in self.valid)
        min_test_t = min(q.t for q in self.test)
        assert max_train_t < min_valid_t, f"Temporal overlap train({max_train_t}) >= valid({min_valid_t})"
        assert max_valid_t < min_test_t, f"Temporal overlap valid({max_valid_t}) >= test({min_test_t})"

        self.hashes = {
            name: _sha256(self.data_dir / name)
            for name in ["train.txt", "valid.txt", "test.txt", ent_file, rel_file]
        }

    def group_by_time(self, quads: List[Quad]) -> List[Tuple[int, List[Quad]]]:
        buckets: Dict[int, List[Quad]] = defaultdict(list)
        for q in quads:
            buckets[q.t].append(q)
        return sorted(buckets.items(), key=lambda x: x[0])

    def summary(self) -> Dict[str, object]:
        return {
            "num_entities": self.num_entities,
            "num_relations": self.num_relations,
            "raw_time_step": self.time_step,
            "train": {"count": len(self.train), "t_min": min(q.t for q in self.train), "t_max": max(q.t for q in self.train)},
            "valid": {"count": len(self.valid), "t_min": min(q.t for q in self.valid), "t_max": max(q.t for q in self.valid)},
            "test": {"count": len(self.test), "t_min": min(q.t for q in self.test), "t_max": max(q.t for q in self.test)},
            "hashes": self.hashes,
        }
