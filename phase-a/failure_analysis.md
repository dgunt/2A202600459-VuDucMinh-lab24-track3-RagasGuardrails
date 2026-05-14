# Phase A.3 — Failure Cluster Analysis

## Bottom 10 Questions by Average RAGAS Score

| # | Question | Type | F | AR | CP | CR | Avg |
|---|---|---|---|---|---|---|---|
| 1 | Có những phương thức nào để nhận dữ liệu cá nhân? | simple | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 | Chủ thể dữ liệu có quyền gì liên quan đến việc xử lý và lưu trữ dữ liệu cá nhân của mình, và Bên Kiểm soát dữ liệu cá nh | multi_context | 0.00 | 0.00 | 0.83 | 0.00 | 0.21 |
| 3 | Ai là người đôn đốc và kiểm tra việc thực hiện Nghị định về bảo vệ dữ liệu cá nhân? | simple | 1.00 | 0.00 | 0.00 | 0.00 | 0.25 |
| 4 | Tại sao việc xây dựng cơ chế hợp tác quốc tế trong bảo vệ dữ liệu cá nhân lại quan trọng và có thể đem lại hệ quả gì cho | reasoning | 0.00 | 0.00 | 0.83 | 0.50 | 0.33 |
| 5 | Thông tin nào liên quan đến đặc điểm sinh học của cá nhân được đề cập trong đoạn trích? | simple | 0.00 | 0.00 | 1.00 | 0.50 | 0.37 |
| 6 | Các quy định về yêu cầu cung cấp dữ liệu cá nhân và nguồn tài chính để thực hiện bảo vệ dữ liệu cá nhân có mối liên hệ n | multi_context | 0.00 | 0.00 | 0.83 | 0.67 | 0.37 |
| 7 | Ai là đối tượng được chỉ đạo thực hiện bảo vệ dữ liệu cá nhân theo Nghị định này? | simple | 1.00 | 0.53 | 0.00 | 0.00 | 0.38 |
| 8 | Tại sao việc xác định người đại diện hoặc người giám hộ là cần thiết trong quá trình yêu cầu cung cấp dữ liệu cá nhân, v | reasoning | 0.00 | 0.00 | 1.00 | 0.67 | 0.42 |
| 9 | Tại sao việc yêu cầu cung cấp dữ liệu cá nhân cần phải được thực hiện một cách chính xác và có lý do rõ ràng, và điều nà | reasoning | 0.00 | 0.00 | 1.00 | 0.67 | 0.42 |
| 10 | Tại sao việc bảo vệ dữ liệu cá nhân lại cần thiết theo các quy định trong nghị định, và các biện pháp bảo vệ này có thể  | reasoning | 0.00 | 0.00 | 1.00 | 0.67 | 0.42 |

## Clusters Identified

### Cluster C1: Retrieval Failure

**Pattern:** Context precision is high but the answer is 'Không tìm thấy thông tin'.

**Example question IDs:** [1, 2, 3, 4, 5, 6, 8, 9, 10]

**Root cause:** The retrieval system is providing relevant context, but the generation model is not utilizing it effectively, leading to overly cautious responses.

**Proposed fix:** Modify the system prompt to allow for synthesis of information from the context, encouraging the model to generate answers based on available data.

### Cluster C2: Reasoning Questions

**Pattern:** Reasoning questions return 'Không tìm thấy thông tin' despite having relevant context.

**Example question IDs:** [4, 8, 9, 10]

**Root cause:** The model is overly cautious with reasoning questions, failing to infer or deduce answers from the context provided.

**Proposed fix:** Adjust the system prompt to explicitly instruct the model to infer answers when context is available, especially for reasoning-type questions.

### Cluster C3: Context Misalignment

**Pattern:** Context precision is high, but context recall is low, indicating retrieval issues.

**Example question IDs:** [7]

**Root cause:** The retrieval process is not capturing all relevant chunks, leading to incomplete context for the generation model.

**Proposed fix:** Increase the top_k parameter from 3 to 5 to retrieve more relevant chunks, ensuring a broader context for the generation model.

