"""Shared configuration for Lab 24."""

import os
import sys
from pathlib import Path

# Force UTF-8 stdout/stderr on Windows so Vietnamese prints don't crash.
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).parent

# --- API Keys ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")

# --- Models ---
GENERATION_MODEL = "gpt-4o-mini"
JUDGE_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
# Groq retired the standalone Llama-Guard-3-8B chat endpoint. Its current hosted
# safety classifier is openai/gpt-oss-safeguard-20b — same role in the L3 slot:
# takes a (user, assistant) pair + a safety policy, returns safe / unsafe.
OUTPUT_GUARD_MODEL = "openai/gpt-oss-safeguard-20b"

# --- Paths ---
DATA_DIR = ROOT / "data"
CORPUS_PATH = DATA_DIR / "corpus.md"

PHASE_A_DIR = ROOT / "phase-a"
PHASE_B_DIR = ROOT / "phase-b"
PHASE_C_DIR = ROOT / "phase-c"
PHASE_D_DIR = ROOT / "phase-d"

# --- Allowed topics (for topic guard) ---
# This RAG focuses on Vietnamese personal data protection law (Nghị định 13/2023).
# Seeds are bilingual (VN + EN) so in-scope English queries also score on-topic.
ALLOWED_TOPICS = [
    "bảo vệ dữ liệu cá nhân",
    "quyền riêng tư của cá nhân",
    "xử lý dữ liệu cá nhân",
    "quyền và nghĩa vụ của chủ thể dữ liệu",
    "trách nhiệm của Bên Kiểm soát và Bên Xử lý dữ liệu",
    "Nghị định 13/2023 về bảo vệ dữ liệu cá nhân",
    "personal data protection law and regulation",
    "data privacy, consent and data subject rights",
    "obligations of data controller and data processor",
    "Vietnam Decree 13/2023 on personal data protection",
]

# --- RAGAS targets ---
TARGETS = {
    "faithfulness": 0.85,
    "answer_relevancy": 0.80,
    "context_precision": 0.70,
    "context_recall": 0.75,
}
