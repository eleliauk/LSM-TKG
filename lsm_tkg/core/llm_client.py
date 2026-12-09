"""Minimal zero-dependency OpenAI-compatible LLM client (reads mvp/.env)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_env(env_path: Path | None = None) -> Dict[str, str]:
    path = env_path or (Path(__file__).resolve().parent.parent / ".env")
    cfg: Dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    for k in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL"):
        if k in os.environ:
            cfg[k] = os.environ[k]
    return cfg


class DeepSeekClient:
    def __init__(self, env_path: Path | None = None, timeout: int = 45) -> None:
        cfg = load_env(env_path)
        self.api_key = cfg["DEEPSEEK_API_KEY"]
        self.base_url = cfg.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
        self.model = cfg.get("DEEPSEEK_MODEL", "deepseek-chat")
        self.timeout = timeout

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 300,
        retries: int = 3,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        last_err = ""
        for attempt in range(retries):
            t0 = time.perf_counter()
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                latency_ms = (time.perf_counter() - t0) * 1000.0
                content = body["choices"][0]["message"]["content"]
                usage = body.get("usage", {})
                meta = {
                    "latency_ms": round(latency_ms, 1),
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "ok": True,
                }
                try:
                    parsed = json.loads(content)
                    return parsed, meta
                except json.JSONDecodeError:
                    meta["ok"] = False
                    meta["error"] = f"json_parse_error: {content[:120]}"
                    return None, meta
            except (urllib.error.URLError, TimeoutError, Exception) as e:
                last_err = str(e)
                time.sleep(1.5 * (attempt + 1))

        return None, {"latency_ms": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "ok": False, "error": last_err}
