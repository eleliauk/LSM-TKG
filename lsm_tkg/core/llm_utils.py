"""Shared LLM JSON calling and closed-candidate rerank helpers for LSM-TKG."""
from __future__ import annotations

import json
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


def _parse_ranking(parsed: Dict[str, Any] | None, k: int) -> List[int]:
    if not parsed or not isinstance(parsed.get("ranking"), list):
        return []
    seen = set()
    out = []
    for x in parsed["ranking"]:
        try:
            idx = int(x)
        except (TypeError, ValueError):
            continue
        if 1 <= idx <= k and idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def _apply_closed_rerank(
    base_scores: Dict[int, float],
    cands: List[int],
    cand_new_order: List[int],
) -> Dict[int, float]:
    """
    Strictly preserve scores of entities outside `cands`, and reorder `cands`
    inside a band strictly above all outside entities so outside entities never move.
    """
    if not cand_new_order:
        return dict(base_scores)
    out = dict(base_scores)
    cand_set = set(cands)
    outside_max = max((sc for e, sc in base_scores.items() if e not in cand_set), default=0.0)
    ordered_ents = [cands[cid - 1] for cid in cand_new_order]
    seen = set(ordered_ents)
    for e in cands:
        if e not in seen:
            ordered_ents.append(e)
    n = len(ordered_ents)
    for idx, e in enumerate(ordered_ents):
        out[e] = outside_max + 1.0 + (n - idx) * 0.01
    return out


def call_model_json(
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    timeout: int = 120,
    retries: int = 3,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    last_err = ""
    for attempt in range(retries):
        t0 = time.perf_counter()
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            lat_ms = (time.perf_counter() - t0) * 1000.0
            msg = body["choices"][0]["message"]
            content = msg.get("content") or ""
            usage = body.get("usage", {})
            comp_details = usage.get("completion_tokens_details") or {}
            meta = {
                "latency_ms": round(lat_ms, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "reasoning_tokens": comp_details.get("reasoning_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
                "ok": True,
            }
            try:
                return json.loads(content), meta
            except json.JSONDecodeError:
                meta["ok"] = False
                meta["error"] = f"json_parse_error: {content[:80]}"
                return None, meta
        except Exception as e:
            last_err = str(e)
            time.sleep(1.5 * (attempt + 1))

    return None, {
        "latency_ms": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "ok": False,
        "error": last_err,
    }
