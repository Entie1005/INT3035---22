# INT3035 – Nhóm 22 – Đề tài 24

**Mạng lưới ngôi sao âm nhạc, thần tượng K-Pop/US-UK và tập đoàn giải trí quốc tế, xây dựng từ dữ liệu báo chí bằng NLP**

Học phần *Phân tích mạng phương tiện xã hội trong kinh doanh* (INT3035), Trường Đại học Công nghệ – ĐHQGHN.
Nhóm 22: Nguyễn Nhật Nam (23020557), Lưu Đạt Tuấn Nghĩa (23020559).

## Tổng quan

Pipeline lấy tin tức âm nhạc quốc tế/K-pop từ 5 trang báo, nhận dạng thực thể và trích xuất quan hệ bằng luật NLP song ngữ Việt–Anh, rồi lưu đồ thị vào Neo4j.

- **Nguồn báo:** Kênh14, Thanh Niên, Tuổi Trẻ, Znews (tiếng Việt) và Soompi (tiếng Anh). Chỉ thu thập các trang có robots.txt cho phép.
- **Nút (8 loại):** Artist, Group, Company, Brand, Award, Event, Song, Album.
- **Cạnh (15 loại):** MEMBER_OF, DEBUTED_UNDER, SIGNED_WITH, RENEWED_CONTRACT, LEFT_COMPANY, LEFT_GROUP, COLLABORATED_WITH, BRAND_AMBASSADOR, RELEASED, WON_AWARD, NOMINATED_FOR, PERFORMED_AT, SUBSIDIARY_OF, ACQUIRED_STAKE, PRODUCED_FOR.
- Mỗi cạnh có `support` (số bài báo dẫn chứng) và tối đa 3 câu dẫn chứng kèm URL. Bài báo và câu văn **không** được tính là nút hay cạnh.
- Wikidata chỉ được dùng làm **từ điển tên thực thể** cho bước NER, không dùng để tạo cạnh.

### Kết quả (đợt nộp 11/2026)

| Chỉ số | Giá trị |
| --- | --- |
| Bài báo xử lý | 33.118 (22.484 tiếng Việt, 10.634 tiếng Anh) |
| Nút | 4.429 — lõi: 990 nghệ sĩ, 292 nhóm, 80 công ty, 56 nhãn hàng, 25 giải thưởng, 39 sự kiện; lớp phụ: 1790 bài hát, 1157 album |
| Cạnh | 5.658 (2.679 cạnh lõi, 2.979 cạnh tới bài hát/album; 2.313 cạnh có ≥ 2 bài báo) |
| Loại quan hệ | 15 (LEGAL_ACTION bị loại vì độ chính xác 51%) |
| Độ chính xác sơ bộ | 72.8% trên 471 cạnh mẫu của 15 loại (35 cạnh/loại, tổng mẫu 506 kể cả LEGAL_ACTION); 81.9% khi quy đổi theo tỷ trọng cạnh (`data/graph/quality_check.json`) |

Số liệu đầy đủ: `data/graph/summary.json`, `data/graph/stats.json`, `data/graph/neo4j_gds.json`.

## Cấu trúc thư mục

```
config/manual_entities.json   Nhãn hàng, giải thưởng, sự kiện, công ty bổ sung thủ công
src/common.py                 Đường dẫn, hàm tiện ích
src/build_gazetteer.py        B1  Dựng từ điển thực thể (Wikidata SPARQL + thủ công)
src/gazetteer_supplement.py   B1b Bổ sung ca sĩ Hàn, nghệ sĩ/nhóm khai báo thủ công
src/collect_urls.py           B2  Lấy URL bài báo từ sitemap, lọc theo slug
src/fetch_articles.py         B3  Tải và bóc tách bài báo
src/extract.py                B4–5 Tiền xử lý, NER, trích xuất quan hệ
src/build_graph.py            B6  Gộp cạnh, tính support → nodes.csv / edges.csv
src/load_neo4j.py             B7  Nạp Neo4j, chạy PageRank / Louvain / Degree (GDS)
src/stats.py                  B8  Thống kê mạng và biểu đồ
src/review_sample.py          B9  Lấy mẫu cạnh và tính độ chính xác sơ bộ
src/demo.py                   Chạy thử NER + trích xuất quan hệ trên một câu hoặc một URL bài báo
report/make_report.sh         Sinh báo cáo .docx + .pdf (cần LibreOffice, poppler)
data/gazetteer/               Từ điển thực thể
data/raw/urls.jsonl           Danh sách URL bài báo (không kèm toàn văn bài báo)
data/processed/               Thống kê tiền xử lý (relations.jsonl tạo lại bằng extract.py)
data/graph/                   nodes.csv, edges.csv, evidence, thống kê, hình
```

Toàn văn bài báo (`data/raw/articles.jsonl`) **không** được đưa lên repo, để tôn trọng bản quyền của các tòa soạn. Chạy lại bước 3 để tải lại.

## Cách chạy

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# Neo4j: brew install neo4j; bật plugin GDS + APOC; tạo file .env:
#   NEO4J_URI=bolt://localhost:7687
#   NEO4J_USER=neo4j
#   NEO4J_PASSWORD=...
cd src
../.venv/bin/python build_gazetteer.py
../.venv/bin/python gazetteer_supplement.py
../.venv/bin/python collect_urls.py --start 2023-07-01 --end 2026-11-10
../.venv/bin/python fetch_articles.py
../.venv/bin/python extract.py
../.venv/bin/python build_graph.py
../.venv/bin/python load_neo4j.py
../.venv/bin/python stats.py
../.venv/bin/python review_sample.py score
cd .. && sh report/make_report.sh
```

## Ứng dụng cuối kỳ: chatbot hỏi đáp GraphRAG

Chatbot trả lời câu hỏi về mạng lưới nghệ sĩ – công ty – nhãn hàng bằng suy luận multi-hop trên đồ thị Neo4j, dùng mô hình ngôn ngữ nhỏ **Qwen2.5-7B** (≤ 9 tỷ tham số, chạy cục bộ qua Ollama).

1. **Nhận dạng thực thể** trong câu hỏi (Aho–Corasick trên bí danh các nút của đồ thị).
2. **Text-to-Cypher:** SLM sinh truy vấn Cypher chỉ đọc (few-shot + lược đồ), chạy trên Neo4j để suy luận nhiều bước.
3. **GraphRAG:** truy xuất đồ thị con quanh thực thể, đường đi ngắn nhất giữa các cặp thực thể, chỉ số PageRank/bậc/cộng đồng.
4. **Sinh câu trả lời** chỉ từ dữ kiện đồ thị, kèm số dẫn chứng [n] trỏ tới câu báo gốc.

Giao diện hiển thị câu trả lời, đồ thị con (vis-network), chuỗi suy luận/Cypher và bảng dẫn chứng.

```bash
brew install ollama && ollama serve &   # cửa sổ khác
ollama pull qwen2.5:7b
cd app && ../.venv/bin/python server.py  # mở http://localhost:8501
```

## Ví dụ truy vấn Cypher

```cypher
// Nhãn hàng có nhiều đại sứ nhất
MATCH (a)-[:BRAND_AMBASSADOR]->(b:Brand) RETURN b.name, count(a) AS n ORDER BY n DESC LIMIT 10;
// Nghệ sĩ/nhóm rời công ty kèm câu dẫn chứng
MATCH (a)-[r:LEFT_COMPANY]->(b:Company) RETURN a.name, b.name, r.support, r.evidence_sentences[0] ORDER BY r.support DESC LIMIT 20;
```

## Hạn chế

Hệ thống trích xuất quan hệ bằng luật nên có thể bỏ sót hoặc gán sai chiều ở câu phức. Độ chính xác hiện chưa đạt mức ≥ 90%; các quan hệ yếu nhất là COLLABORATED_WITH, ACQUIRED_STAKE và DEBUTED_UNDER. LEGAL_ACTION có luật trích xuất trong `extract.py` nhưng bị loại khỏi đồ thị (`build_graph.py`, `EXCLUDED_RELS`). Lớp bài hát/album chiếm khoảng 67% số nút; lớp lõi nghệ sĩ–công ty–nhãn hàng thống kê riêng trong `stats.json` (`core_*`).
