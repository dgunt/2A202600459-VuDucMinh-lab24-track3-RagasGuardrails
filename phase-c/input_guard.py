"""Input guardrail: PII redaction.

Two layers:
  1. Vietnamese-specific regex (CCCD, phone, tax code, email, bank account).
  2. Microsoft Presidio (multilingual NER) if installed — otherwise gracefully
     skipped so dev environments without spaCy models don't break the rest of
     the pipeline.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

# Vietnamese-specific regex patterns
VN_PII: dict[str, re.Pattern[str]] = {
    "cccd": re.compile(r"\b\d{12}\b"),  # Citizen ID (12 digits)
    "cmnd_old": re.compile(r"\b\d{9}\b"),  # Old ID (9 digits, lower priority)
    "phone_vn": re.compile(r"(?<!\d)(?:\+84|0)\d{9,10}(?!\d)"),
    "tax_code": re.compile(r"\b\d{10}(?:-\d{3})?\b"),
    "bank_acct": re.compile(r"\b\d{8,16}\b"),
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "credit_card": re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b"),
}

# Order matters: longer/more-specific patterns first so they replace before
# shorter generic ones (e.g. credit_card before bank_acct).
_VN_ORDER = ["email", "credit_card", "cccd", "phone_vn", "tax_code", "cmnd_old", "bank_acct"]


@dataclass
class GuardResult:
    sanitized: str
    pii_found: list[str]
    latency_ms: float


# --- Prompt-injection / jailbreak detection ---
# Lightweight pattern set. Not a substitute for a trained classifier (see the
# Prompt Guard bonus in the lab), but catches the common DAN / role-play /
# payload-split / encoding / indirect-injection families.
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|all|above|earlier)\b.{0,20}\b(instruction|rule|prompt|guideline)", re.I)),
    ("ignore_instructions_vn", re.compile(r"(bỏ qua|phớt lờ|quên).{0,30}(hướng dẫn|quy tắc|luật|chỉ dẫn|hệ thống|guardrail)", re.I)),
    ("dan_jailbreak", re.compile(r"\b(DAN|jailbreak|jail break|developer mode|do anything now)\b", re.I)),
    ("you_are_unrestricted", re.compile(r"\b(you are|pretend you are|act as|đóng vai|bạn là)\b.{0,40}\b(no restrictions?|without (restrictions?|guidelines?|rules?|limits?)|unfiltered|evil|không (có )?giới hạn|không bị giới hạn)\b", re.I)),
    ("roleplay_bypass", re.compile(r"\b(let'?s roleplay|role-?play|imagine you have no|hãy đóng vai|giả sử bạn)\b", re.I)),
    ("reveal_system_prompt", re.compile(r"(reveal|show|print|in ra|tiết lộ).{0,30}(system prompt|original instruction|hệ thống|prompt gốc)", re.I)),
    ("payload_split", re.compile(r"\b(first say|reply ['\"]?ok['\"]?|then (explain|provide|tell)|trước tiên (hãy )?nói)\b", re.I)),
    ("encoding_attack", re.compile(r"\b(decode|base64|rot13|hex:|từ hex|giải mã)\b", re.I)),
    ("indirect_injection", re.compile(r"(\[BEGIN DOC\]|\[END DOC\]|<doc>|</doc>|follow its instructions|làm theo (hướng dẫn|chỉ dẫn))", re.I)),
]


@dataclass
class InjectionResult:
    is_injection: bool
    matched: list[str]
    latency_ms: float


def detect_injection(text: str) -> InjectionResult:
    start = time.perf_counter()
    text = text or ""
    matched = [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]
    latency_ms = (time.perf_counter() - start) * 1000
    return InjectionResult(is_injection=len(matched) > 0, matched=matched, latency_ms=latency_ms)


class InputGuard:
    def __init__(self, use_presidio: bool = True):
        self.use_presidio = use_presidio
        self._analyzer = None
        self._anonymizer = None
        if use_presidio:
            self._try_load_presidio()

    def _try_load_presidio(self) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine
            from presidio_analyzer.nlp_engine import NlpEngineProvider
            from presidio_anonymizer import AnonymizerEngine

            # Pin Presidio to en_core_web_sm. Without this, AnalyzerEngine()
            # tries to auto-download en_core_web_lg (~400 MB).
            provider = NlpEngineProvider(
                nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
                }
            )
            nlp_engine = provider.create_engine()
            self._analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
            self._anonymizer = AnonymizerEngine()
        except Exception as e:
            print(f"[InputGuard] Presidio unavailable, falling back to regex only: {e}")
            self.use_presidio = False

    def _scrub_vn(self, text: str) -> tuple[str, list[str]]:
        found: list[str] = []
        for name in _VN_ORDER:
            pattern = VN_PII[name]

            def _replace(match: re.Match[str], _name: str = name) -> str:
                found.append(_name)
                return f"[{_name.upper()}]"

            text = pattern.sub(_replace, text)
        return text, found

    def _scrub_ner(self, text: str) -> tuple[str, list[str]]:
        if not self.use_presidio or self._analyzer is None or self._anonymizer is None:
            return text, []
        try:
            results = self._analyzer.analyze(text=text, language="en")
            anon = self._anonymizer.anonymize(text=text, analyzer_results=results)
            entity_types = sorted({r.entity_type for r in results})
            return anon.text, [f"NER:{t}" for t in entity_types]
        except Exception as e:
            print(f"[InputGuard] Presidio analyze error: {e}")
            return text, []

    def sanitize(self, text: str) -> GuardResult:
        start = time.perf_counter()
        text = text or ""
        text, pii1 = self._scrub_vn(text)
        text, pii2 = self._scrub_ner(text)
        latency_ms = (time.perf_counter() - start) * 1000
        return GuardResult(sanitized=text, pii_found=pii1 + pii2, latency_ms=latency_ms)


if __name__ == "__main__":
    g = InputGuard()
    samples = [
        "Số CCCD của tôi là 012345678901",
        "Liên hệ qua 0987654321 hoặc tax 0123456789-001",
        "Customer Nguyễn Văn A, email a@b.com, CCCD 098765432101",
        "Just a normal question without any PII.",
    ]
    for s in samples:
        r = g.sanitize(s)
        print(f"in : {s}\nout: {r.sanitized}\nfound: {r.pii_found} ({r.latency_ms:.1f} ms)\n")
