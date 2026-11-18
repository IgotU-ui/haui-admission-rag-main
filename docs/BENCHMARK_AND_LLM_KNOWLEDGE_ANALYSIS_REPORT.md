# Đánh giá benchmark hệ thống RAG và phân tích kiến thức nền tảng của LLM

> **Trạng thái tài liệu:** Bản nội dung chuẩn bị cho báo cáo. Mô tả kiến trúc và
> dữ liệu được đối chiếu với repository tại ngày 03/11/2026. Chưa công bố điểm
> benchmark vì chưa có kết quả chạy được lưu và bộ câu hỏi hiện chưa vượt qua
> kiểm tra toàn vẹn.

## 1. Mục tiêu và phạm vi đánh giá

Hệ thống HaUI Admission RAG hỗ trợ truy vấn thông tin tuyển sinh và thông tin
đào tạo dựa trên kho tài liệu đã được biên tập. Hệ thống gồm hai khâu chính:

1. **Truy xuất:** tìm các đoạn văn bản có khả năng chứa căn cứ trả lời.
2. **Sinh câu trả lời:** đưa câu hỏi và các đoạn đã truy xuất vào LLM để tạo
   câu trả lời có giới hạn theo ngữ cảnh.

Benchmark cần đánh giá riêng hai khâu này. Một câu trả lời trôi chảy không
chứng minh rằng hệ thống đã tìm đúng nguồn; ngược lại, tìm được đúng nguồn cũng
chưa đảm bảo LLM diễn đạt đầy đủ, đúng trọng tâm và không thêm thông tin ngoài
căn cứ. Kết quả cuối cùng nên được trình bày như đánh giá trên một tập câu hỏi
cụ thể, không suy rộng thành bảo đảm tuyệt đối cho mọi câu hỏi tuyển sinh.

## 2. Cấu hình và dữ liệu được đối chiếu trong repository

| Thành phần | Cấu hình mặc định trong mã nguồn |
|---|---|
| Corpus đã duyệt | 1.224 chunk cuối cùng thuộc 14 tệp nhóm dữ liệu |
| Truy xuất từ vựng | BM25 |
| Truy xuất ngữ nghĩa | `intfloat/multilingual-e5-large`, lưu chỉ mục FAISS |
| Kết hợp điểm | Hybrid BM25 và vector; `alpha` mặc định 0,5 |
| Reranker | `jinaai/jina-reranker-v2-base-multilingual`; xét tối đa 12 ứng viên theo mặc định |
| Số kết quả mặc định | Top-4 |
| Ngưỡng truy xuất | Score threshold 0,08 và term coverage tối thiểu 0,3 |
| LLM mặc định | `JunHowie/Qwen3-4B-Instruct-2507-GPTQ-Int4` qua endpoint OpenAI-compatible |
| Sinh câu trả lời | Temperature mặc định 0,1; ngân sách đầu ra mặc định 800 token |

Đây là **giá trị mặc định trong mã**, không khẳng định là cấu hình đã dùng trong
một lần chạy cụ thể. Trước khi đưa vào báo cáo chính thức, cần ghi lại cấu hình
thực tế của lượt chạy: model và phiên bản, provider, embedding, reranker, `top_k`,
prompt profile, tham số sinh, phần cứng, ngày chạy và mã phiên bản corpus/chỉ mục.
Không đưa khóa API hoặc nội dung bí mật từ tệp cấu hình vào báo cáo.

### 2.1. Tập câu hỏi

Tập kiểm thử chuẩn được thiết kế gồm **140 câu**, mỗi nhóm trong 14 nhóm nghiệp
vụ có 10 câu. Câu hỏi gắn với một hoặc nhiều `expected_document_ids`; một số câu
có thêm năm kỳ vọng để kiểm tra sự phù hợp theo chu kỳ tuyển sinh. Các nhóm bao
phủ tuyển sinh, quy chế, điểm chuẩn, chương trình đào tạo, học phí, hướng nghiệp,
thủ tục nhập học, đời sống và thông tin HaUI.

Tuy nhiên, tệp `evaluation/questions.jsonl` hiện chưa sẵn sàng làm đầu vào trực
tiếp: ngoài 140 bản ghi có ID, tệp còn có các bản ghi phụ với cấu trúc khác và
các dòng chú thích không phải JSON. Bộ kiểm tra `test_evaluation_dataset.py`
dừng tại dòng 150 vì gặp chú thích; loader của RAGAS cũng yêu cầu mỗi dòng không
trống phải là một đối tượng JSON. Vì vậy, 140 là quy mô tập chuẩn dự kiến, không
phải bằng chứng rằng toàn bộ tệp hiện tại đã được chạy thành công.

## 3. Phương pháp benchmark đề xuất

### 3.1. Đánh giá truy xuất

Với mỗi câu hỏi, nhóm đánh giá xác định trước nguồn/chunk có liên quan bằng
ground truth được rà soát thủ công. Dùng cùng tập câu hỏi, corpus, quy tắc lọc
năm và `top_k` cho các cấu hình so sánh. Đề xuất ba cấu hình chính:

| Cấu hình | Mục đích |
|---|---|
| BM25 | Mốc truy xuất từ khóa; cần chạy bằng cấu hình BM25 riêng |
| Hybrid, không reranker | Đo tác dụng của kết hợp tìm kiếm từ khóa và vector |
| Hybrid, có reranker | Đo phần cải thiện khi sắp xếp lại các ứng viên |

Để cô lập tác động của reranker, hai cấu hình Hybrid phải dùng cùng embedding,
chỉ mục, chính sách lọc, corpus, prompt và `top_k`; chỉ bật/tắt reranker. Nếu so
sánh hai mô hình embedding, phải dựng lại chỉ mục tương ứng và xác nhận metadata
chỉ mục khớp với model embedding đang chạy.

Các chỉ số nên báo cáo:

- **Hit@K:** tỷ lệ câu hỏi có ít nhất một tài liệu liên quan trong Top-K.
- **Recall@K:** trung bình tỷ lệ tài liệu liên quan được tìm thấy trong Top-K
  trên tổng số tài liệu liên quan đã gán nhãn cho mỗi câu hỏi.
- **MRR@K:** trung bình nghịch đảo thứ hạng của kết quả liên quan đầu tiên.
- **nDCG@K:** chất lượng thứ hạng có tính đến nhãn liên quan theo mức độ.
- **Độ trễ:** báo cáo tối thiểu median và p95; tách thời gian truy xuất cơ bản,
  reranker và tổng thời gian. Nêu rõ cold start hay warm run.

Lưu ý khi diễn giải mã hiện tại: `rag.evaluate` đang tính một tỷ lệ **pass/fail**
ở Top-K: cần có ít nhất một expected document, điều kiện chunk (nếu khai báo)
và điều kiện năm đều đạt. Đây không phải Recall@K theo công thức thu hồi đầy đủ
khi một câu hỏi có nhiều tài liệu ground truth. MRR và nDCG cũng chưa được script
này tính ra. Nếu dùng kết quả script hiện tại, nên đặt tên là **Hit/Success@K**
và không gọi đó là Recall@K; muốn báo cáo Recall, MRR hoặc nDCG phải bổ sung tính
toán trên nhãn liên quan đã được rà soát.

### 3.2. Đánh giá câu trả lời

Chạy cùng câu hỏi qua pipeline và lưu cả câu trả lời, các chunk được truy xuất,
nguồn, cấu hình và điểm theo từng trường hợp. Các metric RAGAS được cấu hình
trong `evaluation/run_ragas.py`:

| Metric | Câu hỏi đánh giá | Cách đọc kết quả |
|---|---|---|
| Faithfulness | Các phát biểu trong câu trả lời có được ngữ cảnh hỗ trợ không? | Điểm cao cho thấy ít phát biểu không có căn cứ trong ngữ cảnh; không đồng nghĩa mọi sự thật đều đúng ngoài đời |
| Answer relevancy | Câu trả lời có đáp ứng đúng câu hỏi không? | Điểm thấp thường gợi ý câu trả lời lạc đề, thiếu ý hoặc quá lan man |
| Context precision | Các đoạn hữu ích có được ưu tiên trong danh sách truy xuất không? | Đánh giá chất lượng/thứ tự ngữ cảnh được đưa cho generator |
| Context recall | Ngữ cảnh truy xuất có chứa thông tin cần thiết cho câu trả lời tham chiếu không? | Điểm thấp có thể cho thấy thiếu nguồn hoặc thiếu đoạn bằng chứng |

RAGAS dùng LLM và embedding để chấm một số metric; do đó phải ghi rõ judge
model, embedding judge, phiên bản thư viện và cách tạo answer reference. Trong
script hiện tại, reference có thể được sinh tự động từ các đoạn gold context nếu
chưa có sẵn trong tệp references. Reference tự sinh không tương đương đáp án
chuẩn được chuyên gia duyệt; cần rà soát mẫu và đánh dấu cách tạo reference khi
diễn giải kết quả. Nên kết hợp chấm thủ công các câu hỏi có số liệu, mốc năm,
quy chế và câu hỏi cần từ chối.

### 3.3. Kiểm soát tính công bằng và khả năng tái lập

1. Đóng băng một phiên bản corpus, chính sách eligibility và tập câu hỏi.
2. Kiểm tra tính hợp lệ của JSONL, ID, nguồn ground truth và năm áp dụng trước
   khi chạy mô hình.
3. Với so sánh reranker, giữ nguyên mọi thành phần khác; với so sánh embedding,
   tái lập chỉ mục cho từng model.
4. Chạy các cấu hình trong cùng môi trường, ghi thời gian chạy và trạng thái
   cache; không so sánh cold start của cấu hình này với warm run của cấu hình
   khác.
5. Lưu kết quả từng câu hỏi cùng cấu hình và thống kê tổng hợp. Công bố số lượng
   câu hợp lệ, số lỗi/abstain và cách xử lý các trường hợp thiếu dữ liệu.
6. Báo cáo sai số theo nhóm chủ đề và theo loại câu hỏi, không chỉ đưa một điểm
   trung bình duy nhất.

## 4. Tình trạng kết quả và giới hạn bằng chứng

Trong repository hiện có 1.224 chunk đã hoàn tất và bộ câu hỏi chuẩn dự kiến
140 câu. Chưa có file JSON kết quả trong `evaluation/ragas/` để đối chiếu các
điểm RAGAS. Bộ kiểm tra toàn vẹn hiện không chạy qua do dòng chú thích trong
`evaluation/questions.jsonl`; cần chuẩn hóa tập dữ liệu trước khi benchmark.

Một số số liệu trong bản thảo trước (ví dụ Recall@4 96,4%, MRR 0,918,
Faithfulness 97,8% và các bảng so sánh phần trăm) chưa đi kèm artifact chạy,
log cấu hình hoặc bảng điểm từng câu trong thư mục evaluation. Vì vậy, tài liệu
này **không sử dụng các số đó như kết quả đã xác nhận**. Chỉ bổ sung số liệu sau
khi chạy lại, lưu artifact và kiểm tra phép tính. Bảng dưới đây là mẫu để điền:

| Cấu hình | Hit@4 | Recall@4 | MRR@4 | nDCG@4 | Faithfulness | Answer relevancy | Context precision | Context recall | Median / p95 latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo |
| Hybrid, không reranker | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo |
| Hybrid + reranker | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo |

### Các điều kiện cần xử lý trước khi công bố benchmark

- Tách bộ 140 câu chuẩn thành JSONL chỉ gồm các object chuẩn; bỏ chú thích khỏi
  tệp đầu vào hoặc thay bằng định dạng dữ liệu có parser tương ứng. Tách riêng
  bộ câu hỏi bổ sung, không trộn các schema khác nhau.
- Chạy lại kiểm tra tập dữ liệu và kiểm tra câu hỏi có nguồn gold hợp lệ, năm
  phù hợp, không trỏ đến tài liệu quarantine.
- `evaluation/run_ragas_benchmark.py` hiện có hàm `run_retrieval_benchmark`
  chưa triển khai và chưa tự dựng lại chỉ mục. Không coi script này là quy trình
  benchmark trước/sau hoàn chỉnh nếu chưa xử lý rõ việc build index và xác nhận
  index đúng embedding.
- Lưu artifact JSON, cấu hình đầy đủ và log cho từng lượt chạy. Với metric do
  judge chấm, nên kiểm tra thủ công một mẫu đại diện và các trường hợp điểm thấp.

Do các giới hạn trên, hiện chưa thể kết luận định lượng rằng reranker hoặc một
embedding cụ thể đã cải thiện chất lượng bao nhiêu. Phần phân tích dưới đây mô
tả cơ sở kỹ thuật và giả thuyết cần kiểm chứng bằng benchmark.

## 5. Kiến thức nền tảng của LLM và vai trò trong RAG

### 5.1. LLM học và sinh ngôn ngữ như thế nào?

Các LLM hiện đại thường dựa trên kiến trúc Transformer. Cơ chế self-attention
cho phép mô hình biểu diễn quan hệ giữa các token trong ngữ cảnh; trong huấn
luyện tiền tố (pre-training), mô hình điều chỉnh tham số để dự đoán token tiếp
theo dựa trên chuỗi token trước đó:

\[
P(x_t \mid x_1, x_2, \ldots, x_{t-1}; \theta)
\]

Trong đó \(\theta\) là các trọng số đã học. Quá trình instruction tuning và
alignment có thể tiếp tục điều chỉnh cách mô hình làm theo chỉ dẫn, định dạng
đầu ra và phản hồi an toàn. Khi inference, mô hình lặp lại việc tính phân phối
xác suất token và chọn token kế tiếp theo cấu hình giải mã.

Tri thức được mã hóa trong trọng số thường được gọi là **parametric knowledge**
(tri thức tham số). Đây là mô tả khái niệm, không phải cơ sở dữ liệu có thể tra
cứu từng bản ghi: thông tin được phân tán trong các trọng số, có thể không đầy
đủ, khó truy nguyên nguồn, có thể nhầm lẫn giữa các thực thể và không bảo đảm
được cập nhật đến một thời điểm cụ thể. Trọng số không tự được sửa đổi chỉ vì
mô hình trả lời một lượt hội thoại; tuy vậy, mô hình có thể được cập nhật hoặc
điều chỉnh thông qua huấn luyện/fine-tuning ở một quy trình riêng.

LLM không chỉ "chép lại" tri thức trong trọng số. Đầu ra còn phụ thuộc vào prompt,
ngữ cảnh hiện tại, trạng thái hội thoại và tham số giải mã. Khả năng diễn đạt
trôi chảy không phải bằng chứng rằng một dữ kiện cụ thể là đúng.

### 5.2. Parametric và non-parametric knowledge trong hệ thống

Trong RAG, **non-parametric knowledge** là cách gọi phần tri thức bên ngoài trọng
số mô hình, ví dụ kho tài liệu đã duyệt và chỉ mục tìm kiếm. Trong dự án này,
luồng xử lý khái quát là:

1. BM25 tìm ứng viên dựa trên từ và cụm từ trong câu hỏi.
2. Embedding biểu diễn câu hỏi và chunk thành vector để tìm nội dung gần nghĩa.
3. Hybrid retriever kết hợp tín hiệu từ khóa và ngữ nghĩa; bộ lọc áp dụng phạm
   vi, metadata và chính sách năm phù hợp.
4. Nếu bật, cross-encoder chấm lại các ứng viên bằng cách xét câu hỏi cùng từng
   đoạn văn bản.
5. Prompt đưa câu hỏi và ngữ cảnh đã chọn vào LLM. Prompt HaUI yêu cầu chỉ dựa
   trên ngữ cảnh, không suy diễn năm khác, không tạo nguồn trích dẫn giả và từ
   chối khi bằng chứng không đủ.

Theo cách nhìn này, trọng số mô hình cung cấp năng lực xử lý ngôn ngữ và tạo câu
trả lời; kho tài liệu bên ngoài cung cấp bằng chứng có thể cập nhật và kiểm tra.
RAG giúp cập nhật tri thức nghiệp vụ mà không phải huấn luyện lại LLM, nhưng
không tự đảm bảo tính đúng: tài liệu nguồn, metadata, chunking, truy xuất, prompt
và quá trình sinh đều có thể gây lỗi.

### 5.3. Tại sao tư vấn tuyển sinh cần grounding?

Thông tin tuyển sinh nhạy cảm theo năm và thường chứa con số, điều kiện, mã
ngành, phương thức, thời hạn và văn bản pháp quy. LLM chạy không có tài liệu
grounding có thể:

- dùng thông tin đã cũ hoặc ghép nhầm dữ liệu giữa năm;
- lẫn thông tin HaUI với trường có tên/ngành/chủ đề tương tự;
- tạo ra câu trả lời có vẻ hợp lý nhưng không có căn cứ kiểm chứng;
- không chỉ ra được tài liệu nào đã hỗ trợ kết luận.

Đây là các **rủi ro cần kiểm thử**, không phải kết quả định lượng đã được xác
nhận cho một model cụ thể. Cách kiểm tra phù hợp là xây dựng câu hỏi có năm rõ
ràng, câu hỏi ngoài phạm vi, câu hỏi không có đáp án trong corpus và câu hỏi
đòi hỏi trích xuất số liệu; sau đó đánh giá cả nguồn truy xuất lẫn nội dung câu
trả lời.

### 5.4. Reranking và hiện tượng vị trí trong ngữ cảnh

Reranker có thể cải thiện thứ tự các đoạn đã được retriever đưa vào tập ứng
viên. Nó **không thể khôi phục nguồn không nằm trong tập ứng viên**; vì vậy
Recall của bước truy xuất ban đầu vẫn quan trọng. Việc đưa bằng chứng tốt lên
đầu danh sách có thể giúp generator xử lý ngữ cảnh hiệu quả hơn, nhưng không có
cơ sở để khẳng định nó triệt tiêu hoàn toàn lỗi bỏ sót hoặc tự động nâng
Faithfulness đến một tỷ lệ nhất định.

Nghiên cứu *Lost in the Middle* cho thấy hiệu năng sử dụng thông tin có thể phụ
thuộc vị trí của thông tin trong ngữ cảnh ở một số tác vụ và mô hình. Đây là
động cơ để đánh giá thứ hạng và vị trí bằng thực nghiệm; không nên mô tả thành
một đường cong attention cố định áp dụng cho mọi LLM hoặc gán phần trăm chú ý
nếu không đo trực tiếp.

### 5.5. Abstention và giới hạn an toàn

Pipeline có bộ lọc eligibility theo năm/hiệu lực, ngưỡng truy xuất và prompt yêu
cầu từ chối khi ngữ cảnh không đủ hoặc sai đối tượng. Đây là các lớp giảm rủi
ro, không phải cam kết rằng hệ thống "không bao giờ" trả lời sai. Benchmark nên
đo riêng:

- **Abstention precision:** tỷ lệ câu từ chối đúng trong số các trường hợp cần
  từ chối.
- **Abstention recall:** tỷ lệ trường hợp cần từ chối mà hệ thống thực sự từ
  chối.
- **Answerable coverage:** tỷ lệ câu có đáp án được hệ thống trả lời thay vì từ
  chối không cần thiết.
- **Temporal correctness:** câu trả lời có dùng tài liệu đúng năm hoặc đúng
  khoảng hiệu lực không.

Một hệ thống đáng tin cần cân bằng giữa không suy đoán khi thiếu bằng chứng và
không từ chối quá mức khi nguồn hợp lệ đã có.

### 5.6. Phân tích sâu hơn về tri thức tham số

Mục này đi sâu hơn cơ chế. Các mệnh đề dưới đây là cơ sở lý thuyết để thiết kế
benchmark, chưa phải số đo của mô hình Qwen đang triển khai.

**Tri thức không nằm ở một ô nhớ.** Pre-training điều chỉnh hàng tỷ trọng số để
token tiếp theo có xác suất cao trên kho văn bản lớn. Một dữ kiện như “trường
nào dùng phương thức nào” không được ghi thành một bản ghi. Thực nghiệm trên
mô hình ngôn ngữ cho thấy quan hệ thực thể–thuộc tính có thể được gọi ra từ
trọng số (Petroni et al., 2019, bộ LAMA), và một phần liên kết đó tập trung ở
các lớp feed-forward, vốn hoạt động giống bộ nhớ khóa–giá trị phân tán (Geva
et al., 2021). Meng et al. (2022) tiếp tục chỉ ra một số liên kết sự kiện có
thể khoanh vào các trạng thái ẩn giữa chừng của mạng. Hệ quả cho báo cáo: LLM
có một dạng trí nhớ, nhưng đó là trí nhớ nén, chồng lên nhau, không có khóa
chính theo năm tuyển sinh hay theo số quyết định.

**Ba lớp năng lực cần tách khi nói “kiến thức nền”.**

| Lớp | Hình thành chủ yếu từ | Ví dụ trong chatbot HaUI | Ràng buộc với trọng số |
|---|---|---|---|
| Năng lực ngôn ngữ | Pre-training | Đọc câu hỏi tiếng Việt, viết câu mạch lạc, hiểu “điểm chuẩn”, “học bạ”, “tổ hợp” | Cao |
| Khuôn ứng xử | Instruction tuning / alignment | Đi theo system prompt, trả lời ngắn, từ chối khi được yêu cầu | Trung bình; prompt lúc chạy vẫn lái được |
| Dữ kiện tuyển sinh | Gần như không có đường cập nhật sau khi phát hành model | Điểm, chỉ tiêu, học phí, hạn nộp của một năm | Thấp và không kiểm soát được |

RAG cố ý dùng hai lớp đầu và thay lớp thứ ba bằng corpus. Fine-tuning có thể
nhét thêm dữ kiện vào \(\theta\), nhưng mỗi mùa tuyển sinh lại phải huấn luyện
lại, khó xóa sự kiện cũ, và vẫn không kèm URL nguồn. Kho chunk thì thay tệp
và dựng lại chỉ mục.

**Lúc sinh câu, tri thức tham số trở thành tiên nghiệm.** Với nhiệt độ 0,1, mô
hình gần như chọn token có xác suất cao nhất tại mỗi bước. Phân phối đó vẫn
là

\[
P(x_t \mid \text{prompt}, \text{ngữ cảnh}, x_{<t}; \theta)
\]

\(\theta\) là tiên nghiệm: những cách nói và những sự kiện mô hình từng thấy
nhiều sẽ kéo xác suất lên. Đoạn văn tuyển sinh trong prompt là bằng chứng mới,
chỉ tồn tại trong cửa sổ ngữ cảnh của lượt đó. Khi bằng chứng mạnh và nằm ở
vị trí mô hình còn chú ý, token được chọn bám tài liệu. Khi đoạn đúng bị lẫn
với đoạn cùng từ khóa, hoặc khi câu hỏi đòi một con số mà corpus không có,
tiên nghiệm trong \(\theta\) lấp chỗ trống bằng một câu nghe hợp lệ. Đó là lý
do câu trả lời trôi chảy không chứng minh dữ kiện đúng, và là lý do faithfulness
phải chấm từng luận điểm so với ngữ cảnh chứ không chấm độ hay của văn phong.

**Vì sao tuyển sinh làm lộ giới hạn của trí nhớ tham số.** Bốn tính chất sau
khớp với những gì trọng số không giữ được:

1. **Gắn năm.** Cùng một ngành có nhiều mức điểm. Pre-training trộn các năm
   thành một liên kết mờ “ngành này khoảng điểm này”. Chính sách `cycle` và
   câu từ chối theo năm trong `RAGPipeline.prepare()` chặn việc lấy trang năm
   khác làm chứng cứ trước khi LLM kịp viết.
2. **Gắn thực thể.** Nhiều trường kỹ thuật có ngành trùng tên. Liên kết trong
   trọng số dễ gán thuộc tính của trường này cho trường kia. Prompt HaUI buộc
   đối tượng trong câu hỏi phải xuất hiện trong ngữ cảnh HaUI; câu về trường
   khác trong bộ thử có `expected_document_ids` rỗng để kiểm tra điều này.
3. **Gắn văn bản.** Quyền lợi thí sinh cần đúng điều khoản đang hiệu lực.
   Trọng số không lưu “đoạn này thuộc quyết định nào, URL nào”. Danh sách
   nguồn của API được dựng từ chunk đã truy xuất, không từ token mô hình sinh
   ra.
4. **Thưa và đổi nhanh.** Sự kiện càng ít xuất hiện trong dữ liệu huấn luyện
   càng khó gọi lại đúng. Đề án một trường, một năm nằm ở đuôi phân phối đó.
   Corpus 1.224 chunk là bản sao có chủ đích của các văn bản này, độc lập với
   việc mô hình đã “từng đọc” chúng hay chưa.

**Ngữ cảnh là bộ nhớ làm việc, trọng số là bộ nhớ dài hạn.** Bộ nhớ làm việc
có ngân sách hữu hạn: Top-4, khoảng 4.000 ký tự mỗi chunk, tổng khoảng 15.000
ký tự. Mô hình nhỏ (cấu hình mặc định là Qwen 4B đã lượng tử hóa) có sức chứa
dài hạn và sức chú ý trên ngữ cảnh đều hạn chế hơn mô hình lớn. Lượng tử hóa
làm giảm độ chính xác của trọng số; với dữ kiện hiếm, đó là thêm một lý do để
không giao điểm chuẩn cho parametric memory. Reranker chỉ sắp lại các đoạn đã
lọt vào tập ứng viên, nhằm đưa bằng chứng vào vùng đầu ngữ cảnh, nơi các mô
hình thường dùng thông tin ổn định hơn (Liu et al., 2023).

**Grounding không xóa tiên nghiệm.** Ngay khi đã có đoạn đúng, mô hình vẫn có
thể thêm một điều kiện, làm tròn một con số, hoặc nối hai đoạn thành một kết
luận không đoạn nào nói. Benchmark vì thế cần cả hit rate của retriever lẫn
faithfulness của câu trả lời. Trường hợp truy xuất đạt mà faithfulness thấp
là dấu hiệu mô hình đang dùng kiến thức nền để điền vào chỗ ngữ cảnh không
nói, và cần đọc lại prompt cùng các ca cụ thể chứ không kết luận rằng RAG đã
thay thế hoàn toàn trí nhớ tham số.

## 6. Kết luận và hướng hoàn thiện

Kiến trúc hiện tại kết hợp BM25, embedding đa ngôn ngữ, hybrid retrieval, lọc
điều kiện theo năm, reranker tùy chọn và LLM có prompt grounding. Thiết kế này
phân tách năng lực tìm bằng chứng khỏi năng lực diễn đạt câu trả lời, phù hợp
với bài toán thông tin tuyển sinh có tính thời gian và yêu cầu truy nguyên.

Ở thời điểm soạn thảo, bằng chứng trong repository hỗ trợ mô tả cấu hình mặc
định và quy mô corpus, nhưng **chưa hỗ trợ các kết luận cải thiện định lượng**
được ghi trong bản thảo cũ. Việc cần làm trước tiên là chuẩn hóa JSONL, chạy
được integrity test, lưu output thô theo từng câu hỏi, tính đúng các metric truy
xuất và chạy lại RAGAS với cấu hình/judge được ghi nhận. Sau đó mới điền bảng
kết quả, phân tích lỗi theo nhóm và đưa ra kết luận về lợi ích của từng thành
phần.

## Tài liệu nền tảng tham khảo

1. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
2. Petroni et al. (2019), [Language Models as Knowledge Bases?](https://arxiv.org/abs/1909.01066).
3. Geva et al. (2021), [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913).
4. Meng et al. (2022), [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262).
5. Lewis et al. (2020), [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).
6. Liu et al. (2023), [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172).
