# Day 10 — Pipeline Mental Model & Upgrade Playbook

Tài liệu này giải thích **vì sao pipeline được thiết kế như hiện tại**, contract giữa các module, và cách nâng cấp khi đề bài thay đổi mà không làm sai artifact, metric hoặc report.

## 1. Mục tiêu thật của bài

Bài lab không chỉ kiểm tra việc gọi API, làm sạch CSV hay build ChromaDB. Mục tiêu là chứng minh chuỗi nhân quả:

```text
Data source
  -> raw snapshot
  -> deterministic cleaning
  -> retrieval corpus
  -> fixed evaluation set
  -> baseline metrics
  -> controlled corruption
  -> degraded metrics / failed checks
  -> repair from trusted raw snapshot
  -> recovered metrics / passed checks
```

Một bài hoàn chỉnh phải trả lời được bốn câu hỏi:

1. Dữ liệu đến từ đâu và raw artifact có truy vết được không?
2. Dữ liệu đã được biến đổi theo rule nào?
3. Khi dữ liệu xấu đi, chất lượng retrieval/answer thay đổi ra sao?
4. Hệ thống phát hiện và phục hồi bằng cách nào?

## 2. Kiến trúc hiện tại

```mermaid
flowchart TD
    A[Crossref API] --> B[Raw API response]
    B --> C[Parsed PaperRecord snapshot]
    C --> D[Cleaning and schema validation]
    D --> E[Clean CSV and JSON]
    E --> F[MiniLM embeddings]
    F --> G[ChromaDB collection]
    E --> H[Deterministic evaluation set]
    G --> I[RAG evaluation]
    H --> I
    E --> J[Quality checks]
    E --> K[Freshness report]
    I --> L[Baseline metrics and answers]
    J --> M[Baseline Markdown report]
    K --> M
    L --> M

    E --> N[Controlled corruption]
    N --> O[Corrupted dataset]
    O --> P[Corrupted Chroma collection]
    P --> Q[Evaluate with the same test set]
    O --> R[Corrupted quality and freshness]

    C --> S[Repair by re-running cleaning]
    S --> T[Repaired dataset]
    T --> U[Repaired Chroma collection]
    U --> V[Evaluate with the same test set]
    T --> W[Repaired quality and freshness]

    L --> X[Comparison report]
    Q --> X
    R --> X
    V --> X
    W --> X
```

## 3. Contract giữa các module

### 3.1 `src/core/config.py`

Vai trò: nơi định nghĩa cấu hình và toàn bộ path artifact.

Contract:

- Mọi module lấy path từ `Settings.paths`, không hard-code `data/...` rải rác.
- Các collection baseline, corrupted và repaired phải có tên riêng.
- Query, filter, số record và freshness threshold phải là cấu hình, không nằm trong logic xử lý.

Khi đề đổi:

- Đổi API/query/filter/model/path: ưu tiên sửa `config.py` hoặc `.env`.
- Không sửa pipeline chỉ để đổi một giá trị cấu hình.

### 3.2 `src/ingestion/crossref.py`

Vai trò:

- Gọi Crossref.
- Retry/backoff khi API lỗi tạm thời.
- Lưu nguyên raw response.
- Parse response thành `PaperRecord` ổn định.
- Load lại raw snapshot để chạy offline hoặc repair.

Input:

```python
Settings
```

Output logic:

```python
list[PaperRecord]
```

Artifact:

```text
data/raw/crossref_response.json
data/raw/crossref_records.json
```

Nguyên tắc:

- Raw response là bằng chứng nguồn, không sửa trực tiếp.
- Parsed raw records vẫn gần nguồn, chưa chứa feature phục vụ embedding.
- Parser phải chịu được field thiếu, list rỗng, date thiếu ngày/tháng và markup trong abstract.

### 3.3 `src/ingestion/cleaning.py`

Vai trò: biến raw records thành schema dùng chung cho embedding, evaluation và observability.

Input:

```python
list[PaperRecord], run_date
```

Output:

```python
pandas.DataFrame
```

Các cột quan trọng:

```text
paper_id
title
summary
authors
categories
published
age_days
authors_joined
categories_joined
summary_chars
text_for_embedding
```

Rule hiện tại:

- Bỏ record thiếu ID, title, published date.
- Bỏ summary ngắn dưới 80 ký tự.
- Chuẩn hóa whitespace.
- Chuẩn hóa list authors/categories.
- Tính `age_days` theo `run_date`.
- Deduplicate theo ID rồi theo title.
- Tạo `text_for_embedding` từ title, summary, authors, categories và date.

Điểm quan trọng: `text_for_embedding` là **data product**, không phải raw field. Mỗi lần title/summary/date bị thay đổi phải rebuild cột này.

### 3.4 `src/retrieval/index.py`

Vai trò:

- Chuyển dataframe thành document schema.
- Tạo MiniLM embeddings.
- Lưu collection trong ChromaDB.
- Lưu embedding manifest.
- Hỗ trợ semantic search và exact lookup.

Contract dataframe tối thiểu:

```text
paper_id, title, text_for_embedding, published,
authors_joined, categories_joined, summary, abs_url, pdf_url
```

Khi đổi vector database hoặc embedding model, nên giữ nguyên interface:

```python
build(df, settings, embeddings_output_path)
search(query, top_k)
lookup(value)
```

Pipeline và evaluation không nên biết Chroma hoặc model cụ thể ở bên trong.

### 3.5 `src/evaluation/testset.py`

Vai trò: tạo bộ kiểm thử cố định từ clean baseline.

Mỗi sample có contract:

```json
{
  "id": "eval-001",
  "question_type": "summary",
  "question": "...",
  "ground_truth": "...",
  "ground_truth_doc_ids": ["..."]
}
```

Hiện có bốn loại câu hỏi:

- summary
- authors
- date
- categories

Bộ test được tạo deterministic từ các paper có summary dài. Sau khi baseline được tạo, corrupted và repaired **phải dùng lại đúng file test set đó**. Nếu tạo test set mới sau corruption thì phép so sánh không còn công bằng.

### 3.6 `src/evaluation/metrics.py`

Vai trò:

- Chạy cùng một question qua agent/index.
- Kiểm tra document đúng có được retrieve hay không.
- Tính token F1 giữa answer và ground truth.
- Chấm judge score; nếu LLM judge lỗi thì dùng heuristic fallback.
- Tùy chọn chạy Ragas.

Ý nghĩa metric:

- `retrieval_hit_rate`: retriever có lấy đúng document nguồn không?
- `mean_token_f1`: câu trả lời có overlap nội dung với đáp án chuẩn không?
- `judge_accuracy`: tỷ lệ answer được judge coi là đúng.
- `mean_judge_score`: chất lượng answer theo thang 1–5.

Không nên chỉ nhìn một metric. Ví dụ retrieval hit cao nhưng answer F1 thấp có thể do extraction/agent sai; retrieval hit thấp nhưng answer đúng đôi khi do corpus có nội dung trùng.

### 3.7 `src/observability/quality.py`

Vai trò: phát hiện lỗi dữ liệu trước hoặc song song với lỗi agent.

Checks hiện tại:

- Required columns.
- Minimum row count.
- `paper_id` completeness.
- `paper_id` uniqueness.
- Title completeness.
- Summary tối thiểu 80 ký tự.
- `text_for_embedding` completeness.
- Tỷ lệ stale không quá 20%.

Freshness report gồm:

- latest/oldest published date.
- latest age.
- stale rows và stale ratio.
- `is_fresh`.

Quality check và evaluation trả lời hai câu hỏi khác nhau:

- Quality: dữ liệu có vi phạm rule không?
- Evaluation: vi phạm đó có tác động đến hệ thống RAG không?

### 3.8 `src/ingestion/corruption.py`

Vai trò: tạo lỗi có chủ đích, tái hiện được và có log.

Corruption hiện tại:

- Drop latest record.
- Drop một record nhiều khả năng thuộc evaluation set.
- Blank summary.
- Inject noise.
- Truncate title.
- Làm date cũ thêm 730 ngày.
- Add duplicate rows.
- Rebuild embedding fields.

Điểm thiết kế quan trọng:

- Corruption deterministic: cùng input cho cùng pattern lỗi.
- Có `corruption_log.json` ghi operation và paper IDs.
- Corruption phải đánh vào cả observability lẫn retrieval; chỉ thêm duplicate có thể làm quality fail nhưng chưa chắc metric giảm.

### 3.9 `src/pipelines/phase1.py`

Đây chỉ là orchestration, không chứa business logic chi tiết.

Thứ tự bắt buộc:

```text
load/fetch raw
-> clean
-> persist clean
-> build index
-> create/load test set
-> evaluate
-> quality/freshness
-> Markdown report
```

Pipeline hỗ trợ cache:

- Có raw snapshot và `REFRESH_SOURCE` không bật: load snapshot.
- Có test set và `REFRESH_TEST_SET` không bật: dùng lại test set.

### 3.10 `src/pipelines/corruption_flow.py`

Thứ tự:

```text
ensure baseline
-> corrupt baseline clean data
-> rebuild corrupted index
-> evaluate on baseline test set
-> corrupted quality/freshness
-> repair from raw snapshot
-> rebuild repaired index
-> evaluate on baseline test set
-> repaired quality/freshness
-> comparison report
```

Repair hiện tại không “vá” corrupted CSV. Nó quay lại nguồn đáng tin cậy là raw snapshot rồi chạy cleaning lại. Đây là dạng recovery đúng hơn vì tránh giữ lại lỗi không nhìn thấy.

## 4. Invariants không được phá khi nâng cấp

1. Raw artifact phải immutable trong một run.
2. Baseline, corrupted và repaired phải dùng cùng evaluation set.
3. Mỗi dataset state phải có collection và metrics artifact riêng.
4. Thay đổi field ảnh hưởng embedding phải rebuild `text_for_embedding` và index.
5. Report phải đọc từ artifact thật, không hard-code số.
6. Corruption phải có log và có thể tái hiện.
7. Repair phải bắt đầu từ trusted source, không từ corrupted output.
8. Path và threshold phải đi qua settings.
9. Một module chỉ nên đảm nhiệm một loại trách nhiệm.
10. Sau khi đổi schema, phải cập nhật đồng bộ cleaning, index metadata, quality checks, test set và reporting.

## 5. Playbook khi đề bài thay đổi

### Trường hợp A — Đổi Crossref sang arXiv, Semantic Scholar hoặc file CSV

Sửa chính:

```text
src/ingestion/<new_source>.py
src/core/config.py
```

Giữ output cuối của ingestion là `list[PaperRecord]` hoặc tạo protocol chung có schema tương đương.

Không cần đổi cleaning/pipeline nếu schema trung gian vẫn giữ contract.

Checklist:

- Lưu raw response/file gốc.
- Mapping ID/title/abstract/authors/categories/date/URL.
- Xử lý pagination, rate limit và retry.
- Ghi source metadata vào report.

### Trường hợp B — Đề yêu cầu incremental ingestion

Thêm:

- `ingested_at`.
- watermark như latest deposited date hoặc cursor.
- merge/upsert theo `paper_id`.
- run manifest ghi số inserted/updated/skipped.

Luồng mới:

```text
previous clean snapshot + new raw batch
-> normalize
-> upsert
-> deduplicate
-> rebuild hoặc update index
```

Cần quyết định rõ full rebuild hay incremental vector upsert.

### Trường hợp C — Đề yêu cầu schema validation bằng Pydantic

Tạo model cho raw và clean record:

```text
src/schemas/paper.py
```

Validation nên xảy ra ở hai ranh giới:

- Sau parse source.
- Trước ghi clean artifact/index.

Log riêng rejected rows cùng reason, không chỉ âm thầm drop.

### Trường hợp D — Đề bắt dùng Great Expectations

Giữ `run_data_quality_checks()` làm facade, bên trong thêm GX suite.

Các expectation tương ứng:

- column exists.
- values not null.
- values unique.
- summary length range.
- age_days range.
- row count range.

Xuất cả machine-readable JSON và GX validation artifact. Pipeline không cần đổi interface.

### Trường hợp E — Thêm drift monitoring

Drift khác quality rule. Quality kiểm tra một batch có hợp lệ; drift so batch hiện tại với reference batch.

Có thể thêm:

- row-count drift.
- category distribution drift.
- summary-length drift.
- publication-age drift.
- embedding centroid/cosine drift.
- missing-field ratio drift.

Tạo:

```text
src/observability/drift.py
data/quality/drift_report.json
```

Reference nên là baseline đã được xác nhận tốt.

### Trường hợp F — Thêm data lineage hoặc run manifest

Mỗi pipeline run tạo `run_id` và manifest:

```json
{
  "run_id": "...",
  "started_at": "...",
  "source": "Crossref",
  "input_artifacts": [...],
  "output_artifacts": [...],
  "row_counts": {...},
  "config": {...},
  "code_commit": "..."
}
```

Mỗi metrics/report nên chứa `run_id` để tránh ghép nhầm artifact từ hai lần chạy khác nhau.

### Trường hợp G — Đề yêu cầu orchestration Airflow/Prefect/Dagster

Không bê toàn bộ logic vào DAG task.

Task chỉ gọi các hàm hiện có:

```text
fetch_task
clean_task
index_task
evaluate_task
quality_task
report_task
```

Business logic vẫn nằm trong module Python và có thể chạy local/test độc lập.

### Trường hợp H — Đổi ChromaDB sang FAISS, Qdrant, Pinecone hoặc Weaviate

Tạo interface chung:

```python
class VectorIndex(Protocol):
    def search(...): ...
    def lookup(...): ...
```

Implement backend mới nhưng giữ `SearchResult` và metadata contract. Evaluation và QA không cần biết backend.

### Trường hợp I — Đổi embedding model hoặc thêm chunking

Nếu paper dài, một paper có thể thành nhiều chunk.

Schema index nên thêm:

```text
record_id
paper_id
chunk_id
chunk_text
chunk_start/chunk_end
```

`ground_truth_doc_ids` vẫn dùng `paper_id`, còn retrieval result cần map chunk về parent paper.

Khi đổi model/chunking phải tạo collection mới hoặc xóa collection cũ để tránh trộn embedding space.

### Trường hợp J — Agent chuyển sang LLM-generated answers

Hiện QA có deterministic extraction để lab không phụ thuộc hoàn toàn vào LLM. Nếu đề yêu cầu generation:

- Retriever lấy context.
- Prompt bắt answer chỉ dựa trên context.
- Trả citation `paper_id`.
- Log prompt, contexts, answer, latency, token usage.
- Thêm faithfulness/context precision.

Không bỏ deterministic baseline; nên giữ làm control để phân biệt lỗi retriever và lỗi generator.

### Trường hợp K — Thêm corruption mới

Mỗi corruption phải khai báo:

1. Dimension bị tác động: completeness, validity, uniqueness, freshness, consistency hay semantic integrity.
2. Records bị tác động.
3. Expected quality check.
4. Expected agent metric.
5. Repair strategy.

Ví dụ:

| Corruption | Quality signal | Agent impact | Repair |
|---|---|---|---|
| Wrong author | consistency | author answer giảm | rebuild from raw |
| Swapped summaries | semantic integrity | retrieval/summary giảm | source reconciliation |
| Encoding damage | validity/readability | embedding nhiễu | normalize/refetch |
| Category collapse | distribution drift | category answer giảm | remap taxonomy |
| Partial API page | volume/freshness | coverage giảm | replay pagination |

### Trường hợp L — Đề yêu cầu alerting/SLA

Tách severity:

- warning: stale ratio tăng nhưng chưa vượt hard limit.
- critical: zero rows, schema missing, duplicate ID hoặc retrieval giảm mạnh.

Có thể thêm exit code khác 0 khi critical để CI/CD chặn deploy.

### Trường hợp M — Đề yêu cầu dashboard/visualization

Không đọc trực tiếp dataframe trong UI. Dashboard đọc JSON artifacts:

- metrics.
- quality report.
- freshness report.
- corruption log.

Biểu đồ hữu ích:

- baseline/corrupted/repaired metric bars.
- stale ratio.
- failed checks matrix.
- row counts qua từng stage.
- metric delta và recovery rate.

### Trường hợp N — Đề yêu cầu test

Ưu tiên unit tests không cần internet/model:

```text
tests/test_crossref_parsing.py
tests/test_cleaning.py
tests/test_testset.py
tests/test_quality.py
tests/test_corruption.py
```

Các test quan trọng:

- payload thiếu field không crash.
- date-parts 1/2/3 thành phần parse đúng.
- duplicate bị loại.
- summary ngắn bị filter.
- test set deterministic.
- corruption log khớp row bị đổi.
- repaired clean data bằng baseline khi dùng cùng raw và run date cố định.

Integration test có thể mock embeddings/index để không tải model.

## 6. Quy trình xử lý đề mới ngày mai

Không code ngay khi vừa thấy đề. Làm theo thứ tự:

### Bước 1 — Diff yêu cầu

Chia thay đổi thành:

- New input/source.
- New schema/transformation.
- New storage/index.
- New evaluation.
- New observability.
- New artifact/report.
- New operational requirement.

### Bước 2 — Xác định contract bị ảnh hưởng

Ví dụ đề thêm citation URL:

```text
Crossref parser -> clean schema -> index metadata -> answer artifact -> report
```

Không chỉ sửa parser.

### Bước 3 — Viết acceptance criteria

Ví dụ:

```text
Given a raw record with URL,
when the pipeline runs,
then abs_url is present in clean JSON,
index metadata, answer citation, and report sample.
```

### Bước 4 — Update từ dưới lên

Thứ tự an toàn:

```text
schema/config
-> ingestion/cleaning
-> storage/index
-> evaluation/quality
-> orchestration
-> reporting
```

### Bước 5 — Chạy smoke tests theo tầng

```bash
python -c "...parse fixture..."
python -c "...clean fixture..."
pytest -q
uv run python script/run_phase1.py
uv run python script/run_corruption_flow.py
```

### Bước 6 — Kiểm tra artifact consistency

- Row counts có hợp lý không?
- Test set có bị tạo lại ngoài ý muốn không?
- Collection names có trộn trạng thái không?
- Metrics có đọc đúng dataset state không?
- Report có khớp JSON không?

### Bước 7 — Chỉ merge khi có evidence

Evidence tối thiểu:

- command đã chạy.
- exit code thành công.
- artifact paths.
- metric summary.
- failed/passed quality checks.
- diff baseline/corrupted/repaired.

## 7. Các điểm hiện tại cần xác minh bằng runtime

Implementation hiện đã được static review nhưng vẫn cần chạy local để xác minh:

1. Crossref query hiện tại trả đủ ít nhất 6–10 abstract hợp lệ.
2. MiniLM tải và Chroma collection tạo thành công trên máy.
3. Dataframe JSON round-trip giữ list fields đúng kiểu.
4. Corruption thực sự làm ít nhất một metric giảm.
5. Repaired metrics quay gần baseline.
6. Judge fallback hay provider thật đang được dùng.
7. Freshness threshold 180 ngày phù hợp với dữ liệu thực tế.

Nếu corrupted metric không giảm, đó không nhất thiết là bug code. Có thể corruption chưa đánh đúng evaluation samples hoặc exact title lookup đang giúp agent vượt qua semantic noise. Khi đó cần điều chỉnh corruption scenario dựa trên `corruption_log.json` và `baseline_answers.json`, không sửa metric để tạo kết quả đẹp.

## 8. Definition of Done

Một phiên bản được coi là hoàn thành khi:

- Baseline pipeline chạy end-to-end.
- Corruption flow chạy trên test set baseline.
- Raw/clean/corrupted/repaired artifacts đầy đủ.
- Quality và freshness reports được sinh cho từng state cần thiết.
- Metrics và answers được lưu, không chỉ print terminal.
- Comparison report khớp JSON artifacts.
- Có ít nhất một signal suy giảm sau corruption.
- Repair phục hồi data quality và phần lớn metric.
- Không commit secret, `.env`, model cache hay Chroma data quá lớn nếu rubric không yêu cầu.
- Người khác clone repo và tái hiện được bằng README/commands.
