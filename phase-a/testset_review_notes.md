# Phase A.1 — Test set manual review notes

**Reviewer:** Vũ Đức Minh (2A202600459)
**File reviewed:** `testset_v1.csv` — 50 questions, distribution 25 simple / 12 reasoning / 13 multi_context (≈ 50/25/25).
**Generator:** custom gpt-4o-mini script (`a1_generate_testset.py`) over the Nghị định 13/2023 corpus.

I read through every row and inspected ~20 closely. Notes below cover the questions I checked plus the systemic issues I found.

## Questions reviewed in detail (≥ 10)

| Row | Type | Verdict | Note |
|-----|------|---------|------|
| 1  | simple | ✅ keep | "Phải thông báo cho ai khi phát hiện vi phạm" — GT correctly cites Bộ Công an + 72h deadline (Điều 23). Clean single-hop. |
| 2  | simple | ✅ keep | "Hình thức thể hiện sự đồng ý" — GT matches khoản 5 Điều 11 verbatim. Good. |
| 3  | simple | ✅ keep | "Gửi hồ sơ đến đâu, bao lâu" — GT has both facts (Bộ Công an, 60 ngày). Good 2-fact single-hop. |
| 4  | simple | ✅ keep | "Ai quyết định mục đích/phương tiện xử lý" — GT = định nghĩa Bên Kiểm soát. Correct. |
| 5  | simple | ✅ keep | "Lưu trữ trong bao lâu" — GT matches nguyên tắc lưu trữ. Correct. |
| 6  | simple | ✅ keep | "Ai đôn đốc/kiểm tra" — GT = Bộ trưởng Bộ Công an. Correct. |
| 9  | simple | ✏️ **EDITED** | Original Q was "Có những phương thức nào để nhận văn bản, hồ sơ, tài liệu?" — this was generated from a **form-template chunk** (Mẫu số ...), so the GT was just a checklist of delivery methods (bưu điện / fax / ...). Not a substantive legal question. **I rewrote it** to "Theo Nghị định 13/2023, dữ liệu cá nhân nhạy cảm bao gồm những loại nào?" with a GT enumerating the sensitive-data categories from Điều 2 khoản 4. See "Edit log" below. |
| 13 | simple | ⚠️ keep, weak | "Thông tin nào liên quan đến đặc điểm sinh học... trong đoạn trích" — phrasing leaks the retrieval context ("trong đoạn trích"). Acceptable but the wording is meta. Left as-is to keep the distribution honest. |
| 14 | simple | ⚠️ keep, weak | GT is a truncated fragment ("quy định của pháp luật về bảo vệ dữ liệu cá nhân; giải quyết khiếu nại..."). The chunk boundary cut the sentence. Kept so RAGAS can surface it as a low-faithfulness case in A.3. |
| 26 | reasoning | ✅ keep | "Tại sao hợp tác quốc tế quan trọng" — genuine multi-step "why + consequence" question. Good. |
| 30 | reasoning | ✅ keep | "Tại sao chuyển dữ liệu ra nước ngoài cần đồng ý" — needs inference beyond a single sentence. Good. |
| 38 | multi_context | ✅ keep | "Ai đồng ý xử lý dữ liệu của người đã chết / mất tích, nếu không có thì sao" — genuinely needs two clauses. Strong multi-context item. |
| 41 | multi_context | ✅ keep | "Rút lại sự đồng ý → nghĩa vụ Bên Kiểm soát" — combines Điều 12 + processing-obligation clauses. Good. |

## Systemic issues found

1. **Reasoning questions are formulaic.** ~8/12 reasoning items follow the template *"Tại sao việc X lại quan trọng và có thể đem lại hệ quả gì..."*. They're valid multi-step questions, but a more diverse generator prompt (compare/contrast, what-if, ordering) would give better coverage. Noted as a known limitation; not regenerated because the type still tests inference.
2. **Near-duplicate multi_context pair.** Rows 40 and 43 are near-identical ("Các biện pháp bảo vệ dữ liệu được thực hiện như thế nào trong quá trình xử lý..."). Random chunk pairing occasionally collides on the same theme. Left in (still answerable) but flagged — if I regenerated I'd dedupe on question embedding similarity.
3. **OCR / form-template chunks.** A few corpus chunks are appendix form templates (Mẫu số ...) full of checkbox glyphs and dotted lines. Questions generated from those (original row 9) are low-value — that's exactly why row 9 was edited.
4. **Context-leaking phrasing.** A handful of questions say "trong đoạn trích" / "theo đoạn trích". Harmless for RAGAS scoring but not ideal for a clean eval set.

## Edit log

- **Row 9** — replaced a form-template question with a substantive one about sensitive personal-data categories (Điều 2). This is the ≥1 required edit and is a genuine quality improvement, not a cosmetic change. (Done programmatically; `testset_v1.csv` now reflects the edit.)

## Conclusion

The set is usable for RAGAS evaluation: distribution is on target, the simple questions are clean, and the weak items (rows 13, 14) are *intentionally kept* so Phase A.3 has real failure clusters to analyse. One row edited as required.
