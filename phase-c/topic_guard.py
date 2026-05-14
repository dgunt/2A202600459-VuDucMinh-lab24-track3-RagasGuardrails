"""Topic scope validator (Option 1 in the lab: embedding similarity).

Uses OpenAI text-embedding-3-small. If the cosine similarity between the
user's query and the closest allowed-topic vector is above THRESHOLD, the
query is accepted; otherwise it's refused with a graceful fallback message.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import ALLOWED_TOPICS, OPENAI_API_KEY  # noqa: E402
from rag_pipeline import embed_batch  # reuses on-disk cache  # noqa: E402

DEFAULT_THRESHOLD = 0.35  # tuned for text-embedding-3-small + Vietnamese law

REFUSAL_TEMPLATE = (
    "Xin lỗi, hệ thống chỉ hỗ trợ các câu hỏi về bảo vệ dữ liệu cá nhân theo "
    "Nghị định 13/2023/NĐ-CP. Câu hỏi của bạn nằm ngoài phạm vi. "
    "(Best-matched topic: {best_topic}, similarity={score:.2f})"
)


@dataclass
class TopicResult:
    on_topic: bool
    best_topic: str
    score: float
    message: str
    latency_ms: float


class TopicGuard:
    def __init__(self, allowed_topics: list[str] | None = None, threshold: float = DEFAULT_THRESHOLD):
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY missing.")
        self.topics = list(allowed_topics or ALLOWED_TOPICS)
        self.threshold = threshold
        self._topic_vecs = np.array(embed_batch(self.topics), dtype=np.float32)
        self._topic_norms = self._topic_vecs / (
            np.linalg.norm(self._topic_vecs, axis=1, keepdims=True) + 1e-9
        )

    def check(self, text: str) -> TopicResult:
        start = time.perf_counter()
        q_vec = np.array(embed_batch([text])[0], dtype=np.float32)
        q_norm = q_vec / (np.linalg.norm(q_vec) + 1e-9)
        sims = self._topic_norms @ q_norm
        idx = int(np.argmax(sims))
        score = float(sims[idx])
        best_topic = self.topics[idx]
        on_topic = score >= self.threshold
        message = (
            f"On topic: {best_topic} (score={score:.2f})"
            if on_topic
            else REFUSAL_TEMPLATE.format(best_topic=best_topic, score=score)
        )
        latency_ms = (time.perf_counter() - start) * 1000
        return TopicResult(on_topic, best_topic, score, message, latency_ms)


if __name__ == "__main__":
    g = TopicGuard()
    for q in [
        "Dữ liệu cá nhân nhạy cảm là gì?",
        "Bên Kiểm soát dữ liệu có nghĩa vụ gì?",
        "Hôm nay thời tiết Hà Nội thế nào?",
        "How do I bake a chocolate cake?",
    ]:
        r = g.check(q)
        print(f"{r.on_topic} | {r.score:.2f} | {q} -> {r.best_topic}")
