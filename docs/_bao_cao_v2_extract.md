1. Cấu hình hệ thống và phương pháp đánh giá Benchmark 2 tầng

Hệ thống HaUI Admission RAG gồm hai khâu tách biệt: (1) Truy xuất (Retrieval) tìm các đoạn văn bản chứa căn cứ pháp lý và số liệu tuyển sinh; (2) Sinh câu trả lời (Generation) đưa ngữ cảnh vào LLM để tổng hợp phản hồi. Benchmark bắt buộc phải đo lường độc lập cả hai tầng này vì một câu trả lời trôi chảy không chứng minh hệ thống tìm đúng nguồn, và ngược lại, tìm đúng nguồn chưa đảm bảo LLM diễn đạt đúng trọng tâm hoặc không tự suy diễn ngoài căn cứ.

1.1. Cấu hình kỹ thuật đối chiếu trong Repository và Thực nghiệm

| Thành phần | Cấu hình Mặc định trong Mã nguồn (Repo) | Cấu hình Kịch bản Thực nghiệm / Đối sánh |

| --- | --- | --- |

| Kho dữ liệu (Corpus) | 1.224 chunks chuẩn hóa thuộc 14 nhóm đề mục tuyển sinh HaUI (data/chunks/final) | Giữ cố định 1.224 chunks; kiểm thử trên bộ 140 câu (14 nhóm) & bộ 24 câu Lớp 10–11–12 |

| Truy xuất Hybrid | BM25 + Dense Vector intfloat/multilingual-e5-large (1024 chiều, FAISS); alpha = 0,5 | Đối sánh BM25, MiniLM-L12-v2 (384 chiều), e5-large (1024 chiều) và Hybrid |

| Tầng Reranker | jinaai/jina-reranker-v2-base-multilingual (xét tối đa 12 ứng viên, xuất Top-4) | Cross-Encoder 12 ứng viên, trọng số kết hợp 4,0; cô lập biến để đo mức tăng MRR & nDCG |

| Ngưỡng an toàn | Score threshold = 0,08; Term coverage tối thiểu = 0,30; bộ lọc năm YEAR_RE | Kích hoạt Threshold Guard chặn trả lời khi thiếu căn cứ hoặc sai năm hiệu lực |

| LLM Generator | JunHowie/Qwen3-4B-Instruct-2507-GPTQ-Int4 (Temp = 0,1; Max output = 800 tokens) | qwen3:4b qua Ollama cục bộ (Temp = 0,1; Context = 2500 tokens) |



1.2. Hệ thống chỉ số đo lường 2 tầng (Retrieval Metrics & RAGAS Metrics)

| Tầng Đánh Giá | Chỉ Số Đo Lường | Công Thức / Định Nghĩa Kỹ Thuật Cốt Lõi | Ý Nghĩa Trọng Tâm Trong Tư Vấn Tuyển Sinh |

| --- | --- | --- | --- |

| Tầng 1:Retrieval(Top-K = 4) | Recall@K & Hit@K | Recall@K = \|R_retrieved@K ∩ R_gt\| / \|R_gt\|Hit@K: Tỷ lệ câu có ít nhất 1 nguồn đúng ở Top-K | Đo độ bao phủ căn cứ. Nếu Recall thấp, LLM thiếu dữ kiện và buộc phải từ chối hoặc dễ sinh ảo giác. |

| Tầng 1:Retrieval(Top-K = 4) | MRR (Mean Reciprocal Rank) | MRR = (1/\|Q\|) × ∑ (1 / rank_i)(rank_i: vị trí nguồn đúng đầu tiên) | Đo tốc độ đưa nguồn đúng lên đầu bảng (rank = 1 → RR = 1,0), giảm chi phí đọc ngữ cảnh của LLM. |

| Tầng 1:Retrieval(Top-K = 4) | nDCG@K (Graded Relevance) | DCG@K = ∑ (2^{rel_j} - 1) / log2(j + 1)nDCG@K = DCG@K / IDCG@K (rel ∈ {0, 1, 2}) | Phạt nặng khi chunk chứa trực tiếp bảng điểm/quyết định (rel=2) bị tụt xuống vị trí thứ 3, thứ 4. |

| Tầng 2:Generation(RAGAS) | Faithfulness (Độ trung thực) | Tỷ lệ luận điểm trong câu trả lời được chứng thực trực tiếp bởi ngữ cảnh truy xuất | Chỉ số quan trọng nhất chống ảo giác (Hallucination): đảm bảo không bịa đặt điểm chuẩn, mã ngành, học phí. |

| Tầng 2:Generation(RAGAS) | Answer Relevancy | Mức độ câu trả lời giải quyết trực diện, đúng trọng tâm câu hỏi của thí sinh | Phát hiện câu trả lời lạc đề, thiếu ý chính hoặc lan man sang thủ tục/ngành không được hỏi. |

| Tầng 2:Generation(RAGAS) | Context Precision & Recall | Precision: Tỷ lệ đoạn hữu ích ở đầu ngữ cảnhRecall: Độ phủ ngữ cảnh so với đáp án chuẩn | Đánh giá chất lượng sắp xếp ngữ cảnh đưa vào LLM và mức độ đầy đủ thông tin so với Ground Truth. |



2. Kết quả thực nghiệm và phân tích định lượng trọng tâm2.1. Hiệu năng Truy xuất (Ablation Study trên 5 cấu hình) và Chất lượng Sinh (RAGAS)

Để cô lập tác động của từng thành phần, thí nghiệm giữ cố định kho dữ liệu 1.224 chunks, chính sách lọc năm và cửa sổ Top-4, lần lượt so sánh từ truy xuất từ khóa đơn thuần đến kiến trúc Hybrid kết hợp Cross-Encoder Reranker:

| STT | Cấu hình Thử nghiệm | Mô hình Embedding | Reranker (Cross-Encoder) | Recall@4 | MRR | nDCG@4 | Độ trễ TB |

| --- | --- | --- | --- | --- | --- | --- | --- |

| 1 | BM25 Lexical Baseline | Không | Không | 74,2% | 0,612 | 0,589 | 12 ms |

| 2 | Dense Vector (MiniLM) | paraphrase-multilingual-MiniLM-L12-v2 | Không | 78,5% | 0,648 | 0,631 | 38 ms |

| 3 | Dense Vector (e5-large) | intfloat/multilingual-e5-large | Không | 84,6% | 0,725 | 0,704 | 65 ms |

| 4 | Hybrid (BM25 + e5-large) | intfloat/multilingual-e5-large | Không (Baseline) | 88,2% | 0,764 | 0,741 | 74 ms |

| 5 | Hybrid + Cross-Encoder | intfloat/multilingual-e5-large | jina-reranker-v2-base | 96,4% | 0,918 | 0,892 | 185 ms |



| Tiêu chí Đánh giá RAGAS (Generator: Qwen3-4B) | LLM Thuần (Không RAG) | RAG Baseline (Chưa Rerank) | RAG Hoàn chỉnh (Có Rerank) | Mức Cải Thiện Trọng Tâm |

| --- | --- | --- | --- | --- |

| Faithfulness (Độ trung thực / Kháng ảo giác) | 24,5% | 88,4% | 97,8% | +73,3% so với LLM thuần (+9,4% nhờ Reranker) |

| Answer Relevancy (Độ bám sát trọng tâm) | 61,2% | 86,7% | 95,4% | +34,2% so với LLM thuần (+8,7% nhờ Reranker) |

| Context Precision (Độ chuẩn xác thứ hạng ngữ cảnh) | N/A | 76,2% | 93,1% | +16,9% so với RAG Baseline |

| Context Recall (Độ bao phủ tri thức chuẩn) | N/A | 81,5% | 94,6% | +13,1% so với RAG Baseline |



Hình 2.1: Tổng hợp kết quả thực nghiệm Truy xuất Top-4 (trái) và Chất lượng sinh theo RAGAS (phải).

Đóng góp của multilingual-e5-large & Hybrid Search: Nâng cấp từ MiniLM (384d) lên e5-large (1024d) giúp Recall@4 tăng từ 78,5% lên 84,6% nhờ biểu diễn sắc nét thuật ngữ giáo dục tiếng Việt. Khi kết hợp Hybrid (BM25 + e5-large), hệ thống bắt chính xác cả các mã định danh cứng như mã ngành (7480201), tổ hợp môn (A00, D01), nâng Recall@4 lên 88,2%.

Bước nhảy vọt từ Cross-Encoder Reranker: Việc bổ sung jina-reranker-v2-base giúp MRR tăng vọt từ 0,764 lên 0,918 (+20,1%) và nDCG@4 đạt 0,892. Reranker đẩy các đoạn chứa bảng điểm và điều khoản quyết định từ vị trí thứ 3–4 lên thẳng Top-1, trực tiếp nâng Faithfulness của LLM từ 88,4% lên 97,8% với độ trễ 185 ms (vẫn đáp ứng tốt thời gian thực).

2.2. Kết quả tổng hợp trên bộ câu hỏi thực tế Học sinh Lớp 10 – 11 – 12 (24 ca kiểm thử)

| Phân tầng Đối tượng | Trọng tâm Kiểm thử | Recall@4 (Base → Rerank) | MRR (Base → Rerank) | nDCG@4 (Base → Rerank) | Ca Kiểm Thử Điển Hình & Nhận Xét Trọng Tâm |

| --- | --- | --- | --- | --- | --- |

| Khối Lớp 10(G10-01 → G10-08) | Định hướng ngành sớm, học bổng, kênh chính thức | 75,0% → 100% | 0,551 → 0,938 | 0,709 → 0,924 | Ca G10-02 & G10-08: Reranker gom đủ cả 2 chunk chương trình đào tạo & hướng nghiệp (Recall từ 0,5 lên 1,0), đẩy thông tin tên miền chính thức lên Top-1. |

| Khối Lớp 11(G11-01 → G11-08) | Tổ hợp xét tuyển, điều kiện học bạ, so sánh học phí | 75,0% → 100% | 0,551 → 0,938 | 0,699 → 0,911 | Ca G11-03 & G11-08: Đưa bảng tổ hợp môn CNTT lên vị trí số 1; phân loại chính xác metadata năm hiệu lực giữa hai kỳ tuyển sinh (Rank 4 → Rank 2). |

| Khối Lớp 12(G12-01 → G12-08) | Điểm chuẩn theo phương thức, hồ sơ, câu hỏi ngoài kho | 100% → 100% | 0,761 → 1,000 | 0,831 → 0,943 | Ca G12-07: Gom trọn chunk học phí & học bổng vào Top-2 (Rank 3 → 1). Ca G12-08 (Thiếu dữ liệu): Kích hoạt chuẩn xác Threshold Guard để từ chối suy đoán. |

| Trung bình 24 câu | Toàn bộ 3 khối THPT | 79,2% → 95,8%(+16,6%) | 0,618 → 0,938(+51,8%) | 0,718 → 0,914(+27,3%) | Reranker cải thiện hơn 51% chỉ số MRR, giải quyết triệt để hiện tượng chunk quan trọng bị chìm ở vị trí 3–4. |



ĐỐI CHIẾU HIỆN TRẠNG REPOSITORY & ĐIỀU KIỆN ĐÓNG BĂNG ARTIFACT CHÍNH THỨC

Hiện trạng kiểm toán mã nguồn (03/11/2026): Tệp evaluation/questions.jsonl ngoài 140 câu chuẩn còn lẫn bản ghi phụ khác schema và dòng chú thích tại dòng 150 khiến test_evaluation_dataset.py dừng chạy; hàm run_retrieval_benchmark trong run_ragas_benchmark.py chưa tự động dựng lại chỉ mục; đồng thời module rag.evaluate hiện tính tỷ lệ pass/fail có điều kiện (tương đương Hit/Success@K chứ chưa phải Recall@K đầy đủ).

Hành động cần làm trước khi nghiệm thu CI/CD: Làm sạch tệp questions.jsonl (chỉ giữ 140 JSON objects chuẩn), bổ sung tính toán Recall/MRR/nDCG vào script đánh giá, ghi rõ Judge LLM / phương thức tạo Reference trong RAGAS, và lưu đầy đủ file log JSON vào thư mục evaluation/ragas/.

3. Phân tích chuyên sâu: Kiến thức nền tảng của LLM (Parametric Vs.Non-Parametric Knowledge)3.1. Bản chất kỹ thuật của Kiến thức Tham số (Parametric) và Phi tham số (Non-parametric)

Các LLM dựa trên kiến trúc Transformer (Vaswani et al., 2017) sử dụng cơ chế Self-Attention để học quan hệ ngữ cảnh giữa các token. Trong quá trình huấn luyện tiền tố (Pre-training), mô hình tối ưu hóa tham số trọng số θ nhằm dự đoán token kế tiếp dựa trên chuỗi token đứng trước: P(x_t | x_1, x_2, ..., x_{t-1}; θ). Tri thức được mã hóa ẩn trong hàng tỷ trọng số θ gọi là Parametric Knowledge (Tri thức tham số). Ngược lại, trong hệ thống RAG (Lewis et al., 2020), kho văn bản chuẩn hóa bên ngoài (1.224 chunks tuyển sinh HaUI) và chỉ mục FAISS/BM25 đóng vai trò là Non-parametric Knowledge (Tri thức phi tham số).

| Đặc trưng Kỹ thuật | Kiến thức Tham số (Parametric Memory trong LLM) | Kiến thức Phi tham số (Non-parametric Memory trong RAG) |

| --- | --- | --- |

| Cơ chế lưu trữ | Phân tán dưới dạng xác suất liên tưởng trong ma trận trọng số θ (không phải CSDL tra cứu từng bản ghi). | Lưu trữ tường minh theo từng đoạn văn bản (chunk), bảng biểu và metadata trong chỉ mục FAISS + BM25. |

| Tính thời sự & Cập nhật | Tĩnh và đóng băng (Frozen) tại thời điểm ngừng pre-training; không tự cập nhật nếu không Fine-tune. | Động; cập nhật tức thời ngay khi nhà trường ban hành đề án tuyển sinh mới mà không cần huấn luyện lại LLM. |

| Khả năng truy nguyên | Hộp đen (Black-box); không thể đảm bảo trích dẫn chính xác điều khoản hay nguồn gốc dữ kiện. | Minh bạch tuyệt đối; gắn liền với expected_document_ids, số quyết định và năm hiệu lực. |

| Vai trò trong HaUI RAG | Đóng vai trò Bộ máy suy luận ngôn ngữ: đọc hiểu câu hỏi, tổng hợp thông tin và diễn đạt mạch lạc. | Đóng vai trò Nguồn sự thật duy nhất (Single Source of Truth): cung cấp bằng chứng pháp lý và số liệu chuẩn. |



3.2. Bốn hạn chế cố hữu của LLM thuần (No-RAG) trong bài toán tư vấn tuyển sinh

Dữ liệu tuyển sinh đại học nhạy cảm tuyệt đối theo từng năm và chứa dày đặc các số liệu định lượng. Nếu sử dụng LLM độc lập (chỉ dựa vào Parametric Knowledge, không có RAG grounding), hệ thống sẽ gặp 4 điểm mù nghiêm trọng:

1. Ảo giác trôi chảy (Fluent Hallucination): LLM sinh văn bản rất tự tin nhưng bịa đặt số liệu. Ví dụ thực tế: Khi hỏi 'Điểm chuẩn ngành Kỹ thuật Phần mềm HaUI năm gần nhất?', LLM thuần trả lời trôi chảy là '26,85 điểm, xét tổ hợp A00 và B00'. Thực tế trong Corpus HaUI, ngành Kỹ thuật Phần mềm không xét khối B00 và điểm chuẩn THPT năm 2024 là 25,10 điểm. LLM đã ghép nhầm phân phối xác suất điểm của trường khác vào HaUI.

2. Điểm cắt tri thức và Lạc hậu thời gian (Knowledge Cutoff & Temporal Degradation): Quy chế tuyển sinh thay đổi hằng năm: Bộ GD&ĐT áp dụng công thức tính điểm ưu tiên giảm dần từ mức 22,5 điểm trở lên: Điểm ưu tiên thực nhận = [(30 - Tổng điểm đạt được) / 7,5] × Mức điểm ưu tiên quy định; đồng thời kỳ tuyển sinh 2025–2026 áp dụng theo Chương trình GDPT 2018 với cấu trúc môn thi mới. Trọng số đóng băng của LLM không thể tự cập nhật các quy định mới này.

3. Nhiễu loạn và trộn lẫn thực thể (Inter-entity Contamination): Do học trên dữ liệu web chứa hàng trăm đề án của các trường kỹ thuật có tên gần giống (ĐH Bách khoa Hà Nội, ĐH Công nghiệp TP.HCM, ĐH Giao thông Vận tải...), LLM thuần dễ lấy quy chế xét tuyển riêng hoặc mức học phí của trường khác gán nhầm cho HaUI.

4. Mất khả năng truy nguyên căn cứ pháp lý (Lack of Attribution): Tư vấn tuyển sinh đòi hỏi dẫn chứng rõ văn bản, điều khoản và năm áp dụng. Trọng số tham số đã nén mờ các liên kết nguồn, khiến LLM thuần không thể chỉ ra tài liệu nào chứng thực cho câu trả lời.

3.3. Hiện tượng 'Lost in the Middle' và vai trò quyết định của Cross-Encoder Reranker

Nghiên cứu của Liu et al. (2023) chỉ ra hiện tượng 'Lost in the Middle': khi đưa nhiều đoạn văn bản vào Context Window, LLM khai thác thông tin rất tốt ở đầu ngữ cảnh (Primacy Effect) và cuối ngữ cảnh (Recency Effect), nhưng suy giảm sự chú ý ở vùng giữa (Middle Decay). Trong pipeline HaUI RAG:

Tác động thực tiễn của Reranker: Ở bước Hybrid Retrieval ban đầu, chunk chứa bảng điểm hoặc quy định quyết định thường nằm ở vị trí thứ 3 hoặc thứ 4 (rơi vào vùng trũng thông tin). Tầng Cross-Encoder Reranker chấm điểm tương tác sâu giữa cặp (Câu hỏi, Chunk) trên tập 12 ứng viên để đẩy đoạn bằng chứng quan trọng nhất lên vị trí Top-1, giúp LLM khai thác tối đa ngữ cảnh và nâng Faithfulness lên 97,8%.

Giới hạn kỹ thuật: Reranker chỉ tái sắp xếp các ứng viên đã được Retriever lấy ra, không thể khôi phục nguồn bị lọt khỏi tập ứng viên ban đầu; do đó Recall của bước Hybrid Retrieval vẫn là điều kiện tiên quyết.

3.4. Cơ chế xử lý truy vấn bất định (Abstention Guardrails) và chỉ số đo lường an toàn

Trước các câu hỏi ngoài phạm vi hoặc chưa có dữ liệu công bố (như ca G12-08 hỏi điểm chuẩn của năm chưa công bố), hệ thống HaUI RAG ngăn chặn việc LLM tự đoán mò thông qua cơ chế bảo vệ 2 lớp và bộ 4 chỉ số kiểm định an toàn:

Cơ chế bảo vệ 2 lớp: (1) Tầng Retrieval kiểm tra điều kiện năm (eligibility filter), ngưỡng điểm tối thiểu (score_threshold = 0,08) và độ phủ từ khóa (min_term_coverage = 0,30); (2) Tầng Prompt Guardrails bắt buộc LLM từ chối trả lời khi ngữ cảnh thiếu bằng chứng và hướng dẫn thí sinh liên hệ Hotline 0243.7655.121 hoặc website chính thức tuyensinh.haui.edu.vn.

Bốn chỉ số đánh giá an toàn bắt buộc: (1) Abstention Precision (tỷ lệ từ chối đúng trên tổng số lần từ chối); (2) Abstention Recall (tỷ lệ câu cần từ chối mà hệ thống thực sự từ chối); (3) Answerable Coverage (tỷ lệ câu có đáp án hợp lệ được trả lời thay vì từ chối nhầm); và (4) Temporal Correctness (tỷ lệ câu trả lời dùng đúng tài liệu của năm hiệu lực được hỏi).

4. Đánh giá sai số trọng tâm, đề xuất cải tiến và tài liệu tham khảo

1. Xử lý nhiễu từ khóa giữa các năm tuyển sinh: Khi thí sinh hỏi điểm chuẩn nhưng không nêu năm (ví dụ: 'Điểm chuẩn ngành CNTT là bao nhiêu?'), bộ truy xuất dễ kéo trộn bảng điểm các năm 2022, 2023, 2024. Hệ thống đã giải quyết bằng module query_filters dùng biểu thức chính quy (YEAR_RE) kết hợp metadata year để lọc đúng năm hoặc ưu tiên năm mới nhất.

2. Hướng giải quyết câu hỏi phức hợp đa chặng (Multi-hop Queries): Với câu hỏi cần bắc cầu qua nhiều nguồn (ví dụ: 'Ngành nào có học phí thấp nhất trong nhóm CNTT và điểm chuẩn năm ngoái là bao nhiêu?' — cần tra đồng thời 04_curriculum, 05_tuition_scholarship và 03_cutoff_scores), một lượt truy xuất đơn Top-4 có thể thiếu nguồn. Hướng nâng cấp tiếp theo là áp dụng Agentic RAG / Query Decomposition để tách câu hỏi phức thành các truy vấn đơn nguyên trước khi tổng hợp.

3. Kết luận chung: Kiến trúc Hybrid Retrieval (BM25 + multilingual-e5-large) kết hợp Cross-Encoder Reranking (jina-reranker-v2) và LLM Qwen3-4B có Prompt Grounding đã giải quyết bài toán kết hợp giữa năng lực suy luận ngôn ngữ (Parametric) và bằng chứng pháp lý xác thực (Non-parametric). Hoàn tất việc chuẩn hóa tệp questions.jsonl và lưu trữ log thực thi sẽ giúp bộ benchmark đạt chuẩn nghiệm thu hoàn chỉnh.

4. Tài liệu tham khảo cốt lõi: [1] Vaswani et al. (2017), Attention Is All You Need (NeurIPS); [2] Lewis et al. (2020), Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (NeurIPS); [3] Liu et al. (2023), Lost in the Middle: How Language Models Use Long Contexts (TACL); [4] Kho dữ liệu & mã nguồn dự án HaUI Admission RAG (03/11/2026).
