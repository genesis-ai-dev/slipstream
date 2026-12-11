"""Persistent Node WASM bridge for FastNat and FastIso."""

from __future__ import annotations

import json
import os
import subprocess
from typing import Any, Dict, List, Sequence, Tuple

_SCRIPTS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
_SCORE_CANDIDATES = [
    os.path.join(_SCRIPTS_ROOT, "shunt_diffusion", "score_fast.mjs"),
    os.path.join(_SCRIPTS_ROOT, "score_fast.mjs"),
]
SCORE_FAST_MJS = next((p for p in _SCORE_CANDIDATES if os.path.exists(p)), _SCORE_CANDIDATES[0])


class FastBridgeSession:
    """Keeps one Node process alive per language support set for sub-ms WASM calls."""

    def __init__(
        self,
        support_sources: Sequence[str],
        support_targets: Sequence[str],
        node_bin: str = "node",
    ) -> None:
        self._proc = subprocess.Popen(
            [node_bin, SCORE_FAST_MJS],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        pairs = [
            {"source": s, "target": t}
            for s, t in zip(support_sources, support_targets)
            if s.strip() and t.strip()
        ]
        resp = self._call(
            {
                "cmd": "init",
                "support_targets": list(support_targets),
                "support_pairs": pairs,
            }
        )
        self.init_info = resp

    def _call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self._proc.poll() is not None:
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"FastBridge Node process exited early: {stderr}")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Empty response from FastBridge: {stderr}")
        resp = json.loads(line)
        if not resp.get("ok", False):
            raise RuntimeError(f"FastBridge error: {resp.get('error', 'unknown')}")
        return resp

    def shunt_feedback(
        self, sources: Sequence[str], clean_drafts: Sequence[str]
    ) -> Dict[str, Any]:
        return self._call(
            {
                "cmd": "shunt_feedback",
                "sources": list(sources),
                "drafts": list(clean_drafts),
            }
        )

    def score_candidates(
        self,
        sources: Sequence[str],
        candidates_per_verse: Sequence[Sequence[str]],
        *,
        iso_weight: float = 0.45,
        stitch: bool = True,
        glossary_swap: bool = True,
    ) -> List[Dict[str, Any]]:
        resp = self._call(
            {
                "cmd": "score_candidates",
                "sources": list(sources),
                "candidates_per_verse": [list(c) for c in candidates_per_verse],
                "iso_weight": float(iso_weight),
                "stitch": bool(stitch),
                "glossary_swap": bool(glossary_swap),
            }
        )
        return resp["verses"]

    def score_window3(
        self, triplets: Sequence[Tuple[Sequence[str], Sequence[str]]]
    ) -> List[float]:
        resp = self._call(
            {
                "cmd": "score_window3",
                "triplets": [
                    {"sources": list(s), "drafts": list(d)} for s, d in triplets
                ],
            }
        )
        return [float(x) for x in resp["scores"]]

    def eval_drafts(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        resp = self._call({"cmd": "eval_drafts", "items": items})
        return resp["results"]

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._call({"cmd": "close"})
            except Exception:
                pass
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    def __enter__(self) -> "FastBridgeSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
