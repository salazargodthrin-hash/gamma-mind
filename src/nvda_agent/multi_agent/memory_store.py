"""MemoryStore — disk persistence for AnalysisMemory.

Sessions are stored as JSON files at:
    {base_dir}/{TICKER.upper()}/{session_id}.json

Default location: ~/.nvda_agent/sessions/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from nvda_agent.multi_agent.schemas.memory import AnalysisMemory


class MemoryStore:
    """Persist and retrieve AnalysisMemory objects on disk."""

    DEFAULT_DIR: Path = Path.home() / ".nvda_agent" / "sessions"

    def __init__(self, base_dir: "Path | str | None" = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else self.DEFAULT_DIR

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def save(self, memory: AnalysisMemory) -> Path:
        """Write session to disk. Returns the file path."""
        path = self._session_path(memory.ticker, memory.session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(memory.to_json(), encoding="utf-8")
        return path

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def load(self, ticker: str, session_id: str) -> AnalysisMemory:
        """Load a specific session by ticker + session_id.

        Raises FileNotFoundError if the session does not exist.
        """
        path = self._session_path(ticker, session_id)
        if not path.exists():
            raise FileNotFoundError(f"Session not found: {path}")
        return AnalysisMemory.from_json(path.read_text(encoding="utf-8"))

    def load_latest(self, ticker: str) -> Optional[AnalysisMemory]:
        """Load the most recently modified session for *ticker*.

        Returns None if no sessions exist for that ticker.
        """
        ticker_dir = self.base_dir / ticker.upper()
        if not ticker_dir.exists():
            return None
        files = sorted(
            ticker_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not files:
            return None
        return AnalysisMemory.from_json(files[0].read_text(encoding="utf-8"))

    def list_sessions(self, ticker: Optional[str] = None) -> list[dict]:
        """Return lightweight metadata for stored sessions.

        Each entry is a dict with keys:
            ticker, session_id, created_at, updated_at, bias, confidence

        Uses json.loads (not full Pydantic deserialisation) for speed.
        Silently skips unreadable/malformed files.
        """
        if ticker is not None:
            dirs: list[Path] = [self.base_dir / ticker.upper()]
        else:
            dirs = list(self.base_dir.glob("*/")) if self.base_dir.exists() else []

        result: list[dict] = []
        for ticker_dir in dirs:
            if not ticker_dir.is_dir():
                continue
            for path in ticker_dir.glob("*.json"):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    continue
                bias: Optional[str] = None
                confidence: Optional[float] = None
                sv = data.get("synthesized_view")
                if isinstance(sv, dict):
                    bias = sv.get("bias")
                    confidence = sv.get("confidence")
                result.append(
                    {
                        "ticker": data.get("ticker", ticker_dir.name),
                        "session_id": data.get("session_id", path.stem),
                        "created_at": data.get("created_at"),
                        "updated_at": data.get("updated_at"),
                        "bias": bias,
                        "confidence": confidence,
                    }
                )
        return result

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete(self, ticker: str, session_id: str) -> bool:
        """Delete a session file. Returns True if deleted, False if not found."""
        path = self._session_path(ticker, session_id)
        if path.exists():
            path.unlink()
            return True
        return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _session_path(self, ticker: str, session_id: str) -> Path:
        return self.base_dir / ticker.upper() / f"{session_id}.json"
