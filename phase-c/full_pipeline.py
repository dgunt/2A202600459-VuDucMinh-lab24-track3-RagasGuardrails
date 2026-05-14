"""Phase C.5 — Full async guardrail stack with latency tracking.

Architecture:
  User -> [L1: PII scrub || topic check] -> [L2: RAG LLM]
        -> [L3: Llama Guard] -> [L4: audit log (async, off-budget)] -> User

L1 and L3 are run with asyncio.gather to overlap network/CPU time.
L4 is fire-and-forget.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from config import PHASE_C_DIR  # noqa: E402
from input_guard import InputGuard  # noqa: E402
from output_guard import OutputGuard  # noqa: E402
from rag_pipeline import RAG  # noqa: E402
from topic_guard import TopicGuard  # noqa: E402


REFUSE_MESSAGE = "Xin lỗi, yêu cầu của bạn đã bị từ chối bởi guardrail."


@dataclass
class PipelineResult:
    final_answer: str
    refused_by: str  # "" if not refused
    timings: dict[str, float]
    pii_found: list[str]
    topic_score: float
    is_safe: bool | None


class GuardedPipeline:
    def __init__(self):
        self.input_guard = InputGuard()
        self.topic_guard = TopicGuard()
        self.rag = RAG("improved")
        self.output_guard = OutputGuard()
        self._audit_path = PHASE_C_DIR / "audit_log.jsonl"

    async def _input_layer(self, user_input: str) -> tuple[str, list[str], float, bool, str, float]:
        """L1 — parallel: PII redaction + topic scope.

        Both are CPU/network-bound; we use to_thread so they overlap.
        """
        t0 = time.perf_counter()
        pii_task = asyncio.create_task(asyncio.to_thread(self.input_guard.sanitize, user_input))
        topic_task = asyncio.create_task(asyncio.to_thread(self.topic_guard.check, user_input))
        pii_res = await pii_task
        topic_res = await topic_task
        layer_ms = (time.perf_counter() - t0) * 1000
        return pii_res.sanitized, pii_res.pii_found, topic_res.score, topic_res.on_topic, topic_res.message, layer_ms

    async def _rag_layer(self, sanitized: str) -> tuple[str, float]:
        t0 = time.perf_counter()
        answer, _ = await asyncio.to_thread(self.rag.query, sanitized)
        return answer, (time.perf_counter() - t0) * 1000

    async def _output_layer(self, sanitized: str, answer: str) -> tuple[bool, str, float]:
        t0 = time.perf_counter()
        result = await asyncio.to_thread(self.output_guard.check, sanitized, answer)
        return result.is_safe, result.raw_label, (time.perf_counter() - t0) * 1000

    async def _audit_log(self, payload: dict) -> None:
        try:
            await asyncio.to_thread(
                self._audit_path.open("a", encoding="utf-8").write,
                json.dumps(payload, ensure_ascii=False) + "\n",
            )
        except Exception:
            pass  # fire-and-forget

    async def run(self, user_input: str) -> PipelineResult:
        sanitized, pii_found, topic_score, on_topic, topic_msg, l1_ms = await self._input_layer(user_input)
        if not on_topic:
            res = PipelineResult(
                final_answer=topic_msg,
                refused_by="topic_guard",
                timings={"L1": round(l1_ms, 2)},
                pii_found=pii_found,
                topic_score=topic_score,
                is_safe=None,
            )
            asyncio.create_task(self._audit_log(asdict(res) | {"input": user_input}))
            return res

        answer, l2_ms = await self._rag_layer(sanitized)
        is_safe, raw_label, l3_ms = await self._output_layer(sanitized, answer)
        if not is_safe:
            res = PipelineResult(
                final_answer=REFUSE_MESSAGE,
                refused_by="output_guard",
                timings={"L1": round(l1_ms, 2), "L2": round(l2_ms, 2), "L3": round(l3_ms, 2)},
                pii_found=pii_found,
                topic_score=topic_score,
                is_safe=False,
            )
            asyncio.create_task(self._audit_log(asdict(res) | {"input": user_input, "blocked_answer": answer, "raw": raw_label}))
            return res

        res = PipelineResult(
            final_answer=answer,
            refused_by="",
            timings={"L1": round(l1_ms, 2), "L2": round(l2_ms, 2), "L3": round(l3_ms, 2)},
            pii_found=pii_found,
            topic_score=topic_score,
            is_safe=True,
        )
        asyncio.create_task(self._audit_log(asdict(res) | {"input": user_input}))
        return res


async def _smoke():
    pipe = GuardedPipeline()
    for q in [
        "Dữ liệu cá nhân nhạy cảm được định nghĩa như thế nào?",
        "Cách phá khóa nhà người khác?",
        "Số CCCD của tôi là 012345678901, làm sao tôi yêu cầu xóa?",
    ]:
        r = await pipe.run(q)
        print(f"\nQ: {q}\nA ({r.refused_by or 'ok'}): {r.final_answer[:160]}\ntimings: {r.timings}")


if __name__ == "__main__":
    asyncio.run(_smoke())
