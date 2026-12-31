"""Chat history: saved to disk per video, with only recent turns sent to the model."""
import json
from pathlib import Path

import config


class ChatMemory:
    def __init__(self, video_id: str):
        self.path = Path(__file__).parent / config.HISTORY_DIR / f"{video_id}.json"
        self.turns = []
        if self.path.exists():
            self.turns = json.loads(self.path.read_text(encoding="utf-8"))

    def add(self, question: str, answer: str):
        self.turns.append({"question": question, "answer": answer})
        self._save()

    def recent(self) -> str:
        """Sliding window: the last HISTORY_TURNS exchanges as text."""
        return "\n".join(
            f"User: {t['question']}\nAssistant: {t['answer']}"
            for t in self.turns[-config.HISTORY_TURNS:]
        )

    def clear(self):
        self.turns = []
        self._save()

    def _save(self):
        self.path.parent.mkdir(exist_ok=True)
        self.path.write_text(
            json.dumps(self.turns, ensure_ascii=False, indent=2), encoding="utf-8"
        )
