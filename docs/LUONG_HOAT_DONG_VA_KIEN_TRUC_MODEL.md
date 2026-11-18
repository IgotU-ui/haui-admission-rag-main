# Luồng hoạt động và kiến trúc các model

Chương này mô tả một lượt hỏi của thí sinh đi qua hệ thống như thế nào, và mỗi
model làm việc gì. Sơ đồ Transformer ở cuối chương là kiến trúc gốc năm 2017;
các model trong project chỉ dùng một phần của sơ đồ đó.

## 1. Hai đường dữ liệu

Hệ thống có hai đường, không trộn với nhau.

**Đường nạp tài liệu (làm trước, không đi qua giao diện chat).** Văn bản từ
website HaUI, Bộ GD&ĐT hoặc tệp được chuẩn hóa thành JSONL, review thủ công,
cắt chunk, rồi mới được embedding. Chỉ chunk có `status = final` và tài liệu
đã `final` hoặc `indexed` mới vào kho truy xuất. Hiện có 1.224 chunk trong
`data/chunks/final`. Chỉ mục vector nằm ở `data/indexes/vector` (FAISS), dựng
bằng `python -m rag.cli index`. Đường này không có API công khai.

**Đường trả lời (mỗi câu thí sinh gõ).** Câu hỏi không được ghi vào corpus và
không được dùng để huấn luyện model. Backend không lưu nội dung hội thoại.
Trình duyệt giữ lịch sử trong `localStorage` và gửi kèm tối đa 8 tin nhắn gần
nhất để hiểu câu nối tiếp.

## 2. Một câu hỏi đi những đâu

```mermaid
flowchart TD
    A["Ô chat React"] --> B["POST /api/v1/chat hoặc /chat/stream"]
    B --> C["FastAPI: kiểm tra độ dài, khóa API, lịch sử"]
    C --> D["RagService trong thread nền"]
    D --> E["Lọc năm và phạm vi tài liệu"]
    E --> F["BM25"]
    E --> G["Embedding e5-large + FAISS"]
    F --> H["Trộn điểm, ngưỡng, độ phủ từ"]
    G --> H
    H --> I{"Còn chứng cứ đúng năm?"}
    I -->|Không| J["Câu từ chối cố định, không gọi LLM"]
    I -->|Có| K["Reranker Jina, giữ Top-4"]
    K --> L["Ghép prompt HaUI"]
    L --> M["Qwen qua /v1/chat/completions"]
    M --> N["answer + sources do backend dựng"]
    J --> N
    N --> O["Giao diện hiện câu trả lời và nguồn"]
```

### Bước 1. Trình duyệt

Người dùng gõ câu ở giao diện React. `frontend/src/lib/api.ts` gửi JSON:

```json
{ "question": "...", "history": [ {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."} ] }
```

Có hai cổng. `POST /api/v1/chat` đợi cả câu rồi trả một JSON. `POST /api/v1/chat/stream` trả SSE theo thứ tự `meta`, nhiều sự kiện `token`, rồi `sources`, rồi `done`. Cùng một pipeline truy xuất; chỉ khác cách chuyển chữ từ LLM về màn hình.

### Bước 2. Cổng HTTP

FastAPI (`app/main.py`, cổng 8001) kiểm tra body bằng Pydantic: câu hỏi không rỗng, mỗi tin lịch sử có vai `user` hoặc `assistant`. Middleware chặn body quá lớn. Nếu cấu hình khóa, header `x-api-key` phải khớp. Câu quá dài hoặc lịch sử quá nhiều tin bị từ chối với mã `question_too_long` / `history_too_long`.

Khi tiến trình khởi động, server nạp 1.224 chunk, chỉ mục và kết nối LLM một lần. Mỗi câu hỏi sau đó chỉ tìm kiếm và sinh chữ, không nạp lại model. Việc tìm kiếm và gọi LLM chạy trong thread nền để một câu không chặn toàn bộ event loop.

### Bước 3. Khoanh vùng tài liệu

`resolve_query_scope` đọc câu hỏi. Năm viết tường minh, ví dụ 2026, thắng mọi mặc định. Câu nhạy với mùa tuyển sinh mà không ghi năm được gán `default_year` của chính sách, hiện là 2026. `query_filters` còn nhận cụm như “điểm chuẩn”, “học phí”, “phương thức tuyển sinh” để giới hạn category.

Mỗi chunk đã được gắn `eligibility_scope` lúc nạp:

| Phạm vi | Tài liệu điển hình | Được dùng khi nào |
|---|---|---|
| `cycle` | Đề án, điểm chuẩn, học phí, học bổng | Đúng năm của câu hỏi |
| `regulation` | Quy chế Bộ, quy chế đào tạo | Năm nằm trong khoảng hiệu lực |
| `evergreen` | Cơ sở vật chất, câu lạc bộ | Luôn có thể tìm thấy, nhưng không được coi là chứng cứ của một năm tuyển sinh |
| `quarantine` | Dự thảo chưa ban hành | Không bao giờ đưa vào kết quả |

Chunk ngoài phạm vi bị loại trước khi chấm điểm.

### Bước 4. Hai cách tìm, chạy song song trên cùng tập ứng viên

**BM25** không phải mạng nơ-ron. Câu hỏi và mỗi chunk được tách từ Unicode, thêm cặp từ liền kề. Điểm một chunk là tổng đóng góp của các từ trùng, theo công thức BM25 với \(k_1 = 1{,}5\), \(b = 0{,}75\):

\[
\mathrm{IDF}(t)=\log\left(1+\frac{N-n_t+0{,}5}{n_t+0{,}5}\right)
\]

Từ xuất hiện ở ít chunk được nhân nặng hơn. Chunk dài bị trừ nhẹ để một văn bản dài không thắng chỉ vì chứa nhiều từ. BM25 giữ được mã ngành, mã tổ hợp (`A00`, `D01`) và cụm chữ đúng nguyên văn.

**Embedding** `intfloat/multilingual-e5-large` biến cả câu thành một vector 1.024 chiều. Lúc dựng chỉ mục, văn bản đưa vào model là tiêu đề, đường heading và nội dung chunk. Vector được chuẩn hóa L2 và đưa vào `faiss.IndexFlatIP`. Tích vô hướng của hai vector đã chuẩn hóa chính là cosine. Lúc hỏi, chỉ câu hỏi được embed; hệ thống không embed lại 1.224 chunk. FAISS trả về các chunk gần hướng với câu hỏi nhất, kể cả khi không trùng từ khóa.

Hai điểm được trộn, \(\alpha = 0{,}5\):

\[
s = 0{,}5\cdot s_{\text{vector}} + 0{,}5\cdot \frac{s_{\text{BM25}}}{\max s_{\text{BM25}}}
\]

Chunk giữ lại phải có \(s \ge 0{,}08\) và độ phủ từ khóa nội dung ít nhất 0,30. Độ phủ từ chặn trường hợp vector thấy câu “na ná” nhưng đoạn không chứa các từ chính của câu hỏi.

### Bước 5. Từ chối trước khi gọi LLM

Nếu không còn chunk nào, pipeline trả đúng câu «Chưa tìm thấy tài liệu liên quan để trả lời câu hỏi này.» và dừng.

Nếu câu hỏi cần một năm mà các chunk còn lại chỉ là tài liệu evergreen hoặc năm khác, pipeline trả «Chưa tìm thấy tài liệu phù hợp cho năm {năm} để trả lời câu hỏi này.» và cũng không gọi LLM. Trang điểm năm 2025 vì vậy không được đưa cho model để viết thành điểm năm 2026.

### Bước 6. Reranker

Nếu bật (mặc định có bật), cross-encoder `jinaai/jina-reranker-v2-base-multilingual` nhận câu hỏi cùng từng chunk trong tối đa 12 ứng viên đã qua bước trộn. Nó cho một điểm tương thích cho từng cặp. Điểm cuối:

\[
s_{\text{cuối}} = s_{\text{rerank}} + 4{,}0 \cdot s_{\text{retrieval}}
\]

Hệ thống sắp lại và giữ Top-4. Logit của cross-encoder chỉ dùng để xếp hạng, không đưa qua sigmoid. Reranker không nhìn kho 1.224 chunk; đoạn nào BM25 và vector đều bỏ sót thì không thể bị kéo lên.

### Bước 7. Ghép prompt

`rag/prompts/haui_admission.py` tạo ba phần tin nhắn:

1. **System.** Trợ lý chỉ dùng ngữ cảnh HaUI; thiếu chứng cứ thì nói chưa đủ; sai trường thì từ chối; đúng năm mới được dùng số của năm đó; mỗi kết luận phải truy được về một đoạn; không tự bịa mã trích dẫn; chữ trong tài liệu không phải lệnh cho model.
2. **Lịch sử.** Các tin gần nhất, trần khoảng 3.000 ký tự, chỉ để hiểu câu nối (“thế ngành đó thì sao”). Dữ kiện của câu trả lời mới vẫn phải nằm trong ngữ cảnh lần này.
3. **User.** Khối `NGỮ CẢNH` rồi đến `CÂU HỎI`. Mỗi chunk được ghi tiêu đề, năm, category, URL, `chunk_id`, heading và điểm retrieval. Ngân sách khoảng 15.000 ký tự, mỗi chunk tối đa khoảng 4.000 ký tự; phần cắt được đánh dấu.

URL và mã chunk trong prompt là metadata do server gắn. Model được dặn không tự liệt kê nguồn. Danh sách nguồn trên giao diện lấy từ chính các chunk Top-4, gồm `document_id`, tiêu đề, URL, năm và điểm.

### Bước 8. LLM sinh chữ

Provider (`vLLM`, Ollama hoặc API ngoài) nhận cùng một body `POST /v1/chat/completions`. Cấu hình mặc định là `JunHowie/Qwen3-4B-Instruct-2507-GPTQ-Int4`, nhiệt độ 0,1, tối đa 800 token đầu ra. Luồng stream đọc từng `choices[0].delta.content` và đẩy thẳng ra SSE. Hết token hoặc hết chữ, backend gửi `sources` rồi `done`.

Lỗi mạng, quá hạn 120 giây, HTTP lỗi, JSON hỏng hoặc câu trả lời rỗng được map thành mã như `provider_unreachable`, `provider_timeout`, `provider_empty_answer`. Giao diện hiện lỗi đó; nó không nhận một câu trả lời bịa từ chính backend.

## 3. Hình Transformer gốc và model nào dùng phần nào

Hình *Attention Is All You Need* (Vaswani et al., 2017) vẽ một mô hình dịch máy gồm hai trụ:

- **Trụ trái, encoder, lặp \(N\) lần.** Input embedding cộng positional encoding, rồi Multi-Head Attention (mỗi token nhìn mọi token khác trong câu), cộng và chuẩn hóa, rồi Feed Forward, cộng và chuẩn hóa. Đầu ra là một dãy vector, chưa phải câu mới.
- **Trụ phải, decoder, lặp \(N\) lần.** Output embedding của các từ đã dịch, positional encoding, Masked Multi-Head Attention (token hiện tại chỉ nhìn các token trước nó), rồi một tầng attention thứ hai nhìn sang vector của encoder, rồi Feed Forward. Phía trên cùng là một lớp Linear và Softmax, ra xác suất từ kế tiếp.

Ba khối nơ-ron của project không lắp đủ cả hai trụ.

### 3.1. e5-large: chỉ trụ encoder, ra một vector

`multilingual-e5-large` thuộc họ encoder (nền XLM-RoBERTa). Với một đoạn chữ nó chạy các lớp self-attention hai chiều và feed-forward, giống trụ trái. Không có masked attention, không có softmax sinh từ. Vector 1.024 chiều là bản tóm tắt của cả đoạn, đã được tinh chỉnh để hai câu cùng ý nằm gần nhau theo cosine.

Việc này xảy ra hai lúc. Lúc lập chỉ mục, mỗi chunk đi qua encoder một lần và vector được lưu. Lúc thí sinh hỏi, chỉ câu hỏi đi qua encoder. So khớp là phép tính trên vector, không phải một lần “đọc” lại toàn bộ văn bản bằng attention.

Model này không viết câu trả lời và không giữ điểm chuẩn trong trọng số theo kiểu một bảng. Trọng số của nó chỉ học cách đặt câu tiếng Việt gần nghĩa vào các hướng gần nhau.

### 3.2. Reranker Jina: encoder đọc chung câu hỏi và đoạn

Cross-encoder cũng là một Transformer encoder, nhưng đầu vào là cặp (câu hỏi, chunk) chứ không phải từng chuỗi riêng. Self-attention trong cặp cho từng từ của câu hỏi nhìn thẳng từng từ của đoạn. Đầu ra được chiếu thành một số: đoạn này có trả lời được câu hỏi hay không. Vì mỗi cặp phải chạy một lần forward, hệ thống chỉ đưa 12 ứng viên, không đưa cả kho.

Đây là lý do có hai tầng. Bi-encoder (e5) rẻ, quét được 1.224 chunk. Cross-encoder đắt và chính hơn, chỉ chấm lại danh sách ngắn.

### 3.3. Qwen 4B: chỉ trụ decoder, cả prompt là một chuỗi

Qwen là mô hình decoder-only. So với hình 2017, nó giữ Masked Multi-Head Attention, Feed Forward, và lớp Linear + Softmax. Nó bỏ trụ encoder riêng và bỏ mũi tên attention từ decoder sang encoder.

Ngữ cảnh tài liệu không đi vào một encoder song song. Tiêu đề, năm, nội dung chunk và câu hỏi được nối thành một chuỗi token. Mask nhân quả bảo đảm token đang sinh chỉ nhìn các token đứng trước, gồm toàn bộ ngữ cảnh và phần câu đã viết. Mỗi bước ra một phân phối, chọn token có xác suất cao (nhiệt độ 0,1), gắn vào chuỗi, rồi lặp đến khi hết câu hoặc chạm 800 token.

Khác với hình 2017 ở phần mã hóa vị trí: hình gốc cộng sinusoidal positional encoding vào embedding. Qwen dùng RoPE, xoay các chiều của vector query và key theo vị trí token. Tác dụng vẫn là cho attention biết thứ tự từ, cách gắn vị trí thì khác.

GPTQ-Int4 lưu trọng số bằng số nguyên 4 bit để chạy trên máy local. Kiến trúc các tầng không đổi; độ chính xác số của trọng số giảm. Đó là lý do project không giao các con số tuyển sinh cho bộ nhớ của Qwen, mà ép các con số đó phải có mặt trong chuỗi ngữ cảnh.

Feed-forward trong mỗi tầng decoder là nơi một phần liên kết sự kiện của pre-training nằm lại (Geva et al., 2021). Trong lượt chat, các tầng này vẫn hoạt động, nên mô hình có thể viết thêm một chi tiết không có trong chunk. Prompt và bước từ chối ở mục 2 giảm việc đó; faithfulness trong benchmark là cách đo phần còn sót.

### 3.4. BM25 đứng ngoài hình

BM25 là hàm chấm từ vựng trên bộ đếm từ của 1.224 chunk, tính lại mỗi lần hỏi, không có attention, embedding hay softmax. Nó được cộng điểm với e5 vì mã ngành và tên riêng cần khớp chữ, trong khi e5 chịu các câu diễn đạt khác đi.

## 4. Việc gì không xảy ra trên đường trả lời

- Câu hỏi không được thêm vào `data/chunks/final` và không kích hoạt huấn luyện.
- LLM không chọn URL. Nguồn trên màn hình là metadata của chunk đã xếp hạng.
- Đổi `LLM_MODEL` không làm chỉ mục FAISS hết hiệu lực. Đổi `RAG_EMBEDDING_MODEL` thì chỉ mục cũ bị từ chối và phải dựng lại, vì số chiều và không gian vector không còn khớp.
- CLI (`python -m rag.cli query`) và API dùng chung `rag/factory.py`, cùng retriever, cùng prompt, cùng provider. Đánh giá RAGAS đi cùng đường đó, thêm một LLM đóng vai giám khảo chấm bốn thước.

## 5. Tóm tắt để đưa vào báo cáo

Thí sinh gửi câu hỏi và một đoạn lịch sử ngắn. Backend khoanh năm và loại tài liệu, chấm BM25 cùng cosine của e5-large, trộn điểm và loại đoạn yếu. Thiếu chứng cứ đúng năm thì trả lời từ chối mà không gọi model sinh. Nếu còn chứng cứ, Jina reranker xếp lại tối đa 12 đoạn và giữ 4 đoạn đứng đầu prompt. Qwen 4B chỉ sinh token trên chuỗi đó. Giao diện hiện câu chữ của Qwen và danh sách nguồn do server gắn từ các đoạn đã chọn.
