// Sinh slide trình bày cuối kỳ từ các file kết quả của pipeline.
//   NODE_PATH=<node_modules có pptxgenjs> node report/slides/build_slides.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const ROOT = path.resolve(__dirname, "../..");
const D = (p, def = {}) => { const f = path.join(ROOT, p); return fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, "utf8")) : def; };
const G2 = fs.existsSync(path.join(ROOT, "data/graph_v2/edges.csv")) ? "data/graph_v2" : "data/graph";
const sna = D(`${G2}/sna/sna.json`), s1 = D("data/graph/summary.json"), s2 = D(`${G2}/summary.json`);
const ver = D("data/enriched/eval_verifier.json"), ner = D("data/enriched/eval_ner.json");
const qual = D(`${G2}/quality.json`), qa = D("data/enriched/eval_qa_summary.json"), q1 = D("data/graph/quality_check.json");
const evg = D("data/enriched/eval_graph.json");
const vn = (x, d = 0) => x == null || isNaN(x) ? "–" : Number(x).toLocaleString("de-DE", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (x, d = 1) => x == null ? "–" : vn(100 * x, d) + "%";
const shot = (n) => { const f = path.join(ROOT, "report/screenshots", n); return fs.existsSync(f) ? f : null; };
const fig = (n) => { const f = path.join(ROOT, G2, "sna/figures", n); return fs.existsSync(f) ? f : null; };

const THEME = {
  name: "K-Graph", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1A1726", lt1: "FFFFFF", dk2: "2E2A45", lt2: "F4F2FA", accent1: "E8618C", accent2: "7C5CFF",
    accent3: "2A9D8F", accent4: "F4A261", accent5: "4EA8DE", accent6: "E9C46A", hlink: "7C5CFF", folHlink: "6D2E46" },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "K-Graph – Chatbot GraphRAG mạng lưới K-pop/US-UK";
pres.author = "Nhóm 22 – INT3035";
const C = pres.SchemeColor;

pres.defineSlideMaster({ title: "DARK", background: { color: HEX.dk1 },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.6, w: 8.8, h: 1.5, fontSize: 36, bold: true, color: C.background1, fontFace: "Cambria", valign: "bottom" }, text: "" } },
            { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.2, w: 8.8, h: 1.4, fontSize: 16, color: C.accent1, valign: "top" }, text: "" } }] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: HEX.lt1 },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.25, w: 9, h: 0.7, fontSize: 24, bold: true, color: C.text1, fontFace: "Cambria", valign: "middle" }, text: "" } }],
  slideNumber: { x: 9.2, y: 5.25, w: 0.5, h: 0.25, fontSize: 9, color: "8A8698" } });

const T = (s, t) => s.addText(t, { placeholder: "title" });
const box = (s, x, y, w, h, fill, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08, objectName: name });
const txt = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, fontSize: 14, color: C.text1, margin: 0.05, valign: "top" }, o));
const stat = (s, x, y, w, big, lab, color, name) => {
  box(s, x, y, w, 1.15, HEX.lt2, name);
  txt(s, big, { x: x + 0.15, y: y + 0.1, w: w - 0.3, h: 0.6, fontSize: 28, bold: true, color: color || C.accent1, fontFace: "Cambria" });
  txt(s, lab, { x: x + 0.15, y: y + 0.68, w: w - 0.3, h: 0.42, fontSize: 11, color: C.text2 });
};
const chartBase = { catAxisLabelColor: "4A4560", valAxisLabelColor: "4A4560", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", catAxisLabelFontSize: 10, valAxisLabelFontSize: 10, dataLabelFontSize: 9,
  valGridLine: { color: "E4E1EE", size: 0.5 }, catGridLine: { style: "none" } };

let s;
// ---------------------------------------------------------------- 1. tiêu đề
pres.addSection({ title: "Mở đầu" });
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Mở đầu" });
s.addText("K-Graph: chatbot GraphRAG về mạng lưới nghệ sĩ K-pop/US-UK – tập đoàn giải trí – nhãn hàng", { placeholder: "title" });
s.addText("Nhóm 22 · Nguyễn Nhật Nam (23020557) · Lưu Đạt Tuấn Nghĩa (23020559)\nINT3035 – Phân tích mạng phương tiện xã hội trong kinh doanh · GV: TS. Trần Mai Vũ", { placeholder: "body" });
s.addNotes("Giới thiệu nhóm và đề tài. Thời lượng: 20 phút trình bày, 5 phút demo, 5 phút hỏi đáp.");

// ---------------------------------------------------------------- 2. bài toán
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Mở đầu" });
T(s, "Bài toán: thông tin ngành giải trí nằm rải rác trong hàng chục nghìn bài báo");
const qs = [["Nhãn hàng", "Idol nào đang là đại sứ của đối thủ? Nên chọn ai làm đại sứ tiếp theo?", HEX.accent1],
            ["Nhà đầu tư", "Ai đã rời công ty Y và đi đâu? Tập đoàn nào sở hữu công ty nào?", HEX.accent2],
            ["Người hâm mộ / báo chí", "Hai nghệ sĩ liên quan với nhau thế nào? Ai là hạt nhân của cộng đồng?", HEX.accent3]];
qs.forEach(([h, b, c], i) => {
  const x = 0.5 + i * 3.05;
  box(s, x, 1.25, 2.85, 2.3, HEX.lt2, `need${i}`);
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.45, w: 0.5, h: 0.5, fill: { color: c }, line: { color: c }, objectName: `dot${i}` });
  txt(s, String(i + 1), { x: x + 0.2, y: 1.45, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
  txt(s, h, { x: x + 0.2, y: 2.05, w: 2.5, h: 0.4, fontSize: 16, bold: true });
  txt(s, b, { x: x + 0.2, y: 2.45, w: 2.5, h: 1.05, fontSize: 13, color: C.text2 });
});
txt(s, [{ text: "Mục tiêu: ", options: { bold: true, color: C.accent1 } },
        { text: "làm giàu đồ thị tri thức bằng mô hình ngôn ngữ nhỏ, phân tích mạng xã hội và xây chatbot suy luận đa bước trên đồ thị (GraphRAG) có dẫn chứng báo chí." }],
    { x: 0.5, y: 3.85, w: 9, h: 0.9, fontSize: 15 });

s.addNotes("Slide 2: Đặt bài toán từ 3 góc nhìn kinh doanh. Thông tin quan hệ nằm rải rác trong báo; câu hỏi thực tế cần suy luận nhiều bước.");
// ---------------------------------------------------------------- 3. pipeline
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Mở đầu" });
T(s, "Kiến trúc K-Graph: từ báo chí đến chatbot");
const steps = [["33.118 bài báo", "Kênh14, Thanh Niên, Tuổi Trẻ, Znews, Soompi", false], ["NER + RE luật", "Từ điển 30 nghìn thực thể, 16 luật song ngữ", false],
               ["SLM làm giàu", "Qwen2.5-7B: kiểm chứng, NER, trích quan hệ", true], ["Neo4j + SNA", "PageRank, Louvain, k-core, thế giới nhỏ", false],
               ["Chatbot GraphRAG", "Định tuyến 16 công cụ đa bước + dẫn chứng", true]];
steps.forEach(([h, b, hl], i) => {
  const x = 0.4 + i * 1.88;
  box(s, x, 1.5, 1.65, 2.0, hl ? "FCE4EC" : HEX.lt2, `step${i}`);
  txt(s, h, { x: x + 0.1, y: 1.62, w: 1.45, h: 0.6, fontSize: 14, bold: true, color: hl ? C.accent1 : C.text1 });
  txt(s, b, { x: x + 0.1, y: 2.25, w: 1.45, h: 1.15, fontSize: 11, color: C.text2 });
  if (i < 4) s.addShape(pres.shapes.RIGHT_TRIANGLE, { x: x + 1.7, y: 2.4, w: 0.13, h: 0.22, rotate: 90, fill: { color: HEX.accent2 }, line: { color: HEX.accent2 }, objectName: `arr${i}` });
});
txt(s, "Khối hồng: bước dùng mô hình ngôn ngữ nhỏ (7,6 tỷ tham số) chạy cục bộ trên CPU, không cần API trả phí.", { x: 0.4, y: 3.85, w: 9.2, h: 0.5, fontSize: 13, color: C.text2, italic: true });

s.addNotes("Slide 3: Đi nhanh qua pipeline 5 bước. Nhấn mạnh 2 khối hồng dùng SLM: làm giàu dữ liệu và chatbot.");
// ---------------------------------------------------------------- 4. dữ liệu
pres.addSection({ title: "Làm giàu dữ liệu" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Làm giàu dữ liệu" });
T(s, "Đồ thị nền (giữa kỳ) đủ lớn nhưng còn nhiễu");
stat(s, 0.5, 1.2, 2.1, vn(33118), "bài báo Việt–Anh (07/2023–11/2026)", null, "st1");
stat(s, 2.75, 1.2, 2.1, vn(s1.nodes), "nút, 8 loại thực thể", C.accent2, "st2");
stat(s, 5.0, 1.2, 2.1, vn(s1.edges), "cạnh, 15 loại quan hệ", C.accent3, "st3");
stat(s, 7.25, 1.2, 2.25, pct(q1.precision), "độ chính xác trên mẫu 471 cạnh", C.accent1, "st4");
txt(s, "Lỗi điển hình của luật trích xuất", { x: 0.5, y: 2.6, w: 9, h: 0.4, fontSize: 16, bold: true });
const errs = ["Ghép sai trong câu liệt kê nhiều người", "Nhầm thành viên với cả nhóm (Lisa ≠ BLACKPINK)", "Tin đồn, giả định, mong muốn của fan",
              "Ngữ cảnh phim/show truyền hình, sai chiều công ty mẹ–con"];
s.addText(errs.map((e, i) => ({ text: e, options: { bullet: true, breakLine: i < errs.length - 1 } })), { x: 0.5, y: 3.0, w: 5.2, h: 1.8, fontSize: 14, color: C.text1, paraSpaceAfter: 4, isTextBox: true });
box(s, 6.0, 3.0, 3.5, 1.8, "FCE4EC", "ex");
txt(s, [{ text: "Ví dụ lỗi thật\n", options: { bold: true, color: C.accent1 } }, { text: "Đồ thị giữa kỳ cho rằng Bruno Mars, Taylor Swift… là “thành viên” BLACKPINK (20 thành viên)." }],
    { x: 6.15, y: 3.1, w: 3.2, h: 1.6, fontSize: 13 });

s.addNotes("Slide 4: Nhắc lại kết quả giữa kỳ và lý do cần làm giàu: độ chính xác chưa đạt 90%. Ví dụ lỗi BLACKPINK có 20 thành viên được sửa ở cuối kỳ.");
// ---------------------------------------------------------------- 5. NER
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Làm giàu dữ liệu" });
T(s, "Mô hình nhận dạng thực thể: từ điển + SLM bù phần còn thiếu");
const nrow = (k, lab) => [lab, pct(ner[k]?.precision), pct(ner[k]?.recall), pct(ner[k]?.f1), pct(ner[k + "_typed"]?.f1)];
const hdr = (a) => a.map((t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 } } }));
s.addTable([hdr(["Mô hình", "Precision", "Recall", "F1", "F1 (đúng loại)"]), nrow("gazetteer", "Từ điển Aho–Corasick"),
            nrow("llm", "SLM Qwen2.5-7B (JSON)"), nrow("gazetteer+llm", "Kết hợp")],
  { x: 0.5, y: 1.25, w: 5.6, colW: [2.0, 0.9, 0.9, 0.8, 1.0], fontSize: 12, fontFace: "Calibri", border: { type: "solid", color: "E4E1EE", pt: 0.5 }, rowH: 0.42 });
txt(s, `Gán nhãn tay ${vn(ner.n_gold_entities || 192)} thực thể trong ${vn(ner.n_sentences || 60)} câu (6 loại lõi).`, { x: 0.5, y: 3.1, w: 5.6, h: 0.4, fontSize: 12, color: C.text2, italic: true });
box(s, 6.4, 1.25, 3.1, 3.4, HEX.lt2, "nerhow");
txt(s, [{ text: "Cách hoạt động\n", options: { bold: true, color: C.accent2 } },
        { text: "1. Từ điển: khớp tên chính xác, có ID Wikidata\n2. SLM trả JSON {name, type} theo JSON Schema\n3. Tên SLM tìm được liên kết với từ điển; không khớp → nút mới\n4. Tên không có trong câu bị loại (chống bịa)" }],
    { x: 6.55, y: 1.35, w: 2.85, h: 3.2, fontSize: 12.5 });

s.addNotes("Slide 5: Mô hình nhận dạng thực thể lai. Từ điển chính xác nhưng bỏ sót tên mới; SLM bù recall. Đánh giá trên 60 câu gán nhãn tay.");
// ---------------------------------------------------------------- 6. RE + kiểm chứng
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Làm giàu dữ liệu" });
T(s, "Mô hình quan hệ: SLM kiểm chứng từng cạnh do luật sinh ra");
const rels = Object.keys(ver.by_rel || {}).filter((r) => r !== "LEGAL_ACTION").sort((a, b) => ver.by_rel[a].before - ver.by_rel[b].before);
s.addChart(pres.charts.BAR, [{ name: "Trước", labels: rels, values: rels.map((r) => +(100 * ver.by_rel[r].before).toFixed(0)) },
                             { name: "Sau kiểm chứng", labels: rels, values: rels.map((r) => +(100 * (ver.by_rel[r].after ?? 0)).toFixed(0)) }],
  Object.assign({ x: 0.4, y: 1.0, w: 5.9, h: 4.3, barDir: "bar", barGrouping: "clustered", chartColors: [HEX.accent2 === "7C5CFF" ? "C9C3E6" : "CCCCCC", HEX.accent1],
    showLegend: true, legendPos: "b", legendFontSize: 10, valAxisMaxVal: 100, valAxisMinVal: 0, showValue: false, catAxisLabelFontSize: 8.5,
    showTitle: true, title: "Precision theo loại quan hệ (%, mẫu gán nhãn tay)", titleFontSize: 11, titleFontFace: "+mn-lt", titleColor: "4A4560" }, chartBase));
const t = ver.test || {};
stat(s, 6.6, 1.05, 2.9, `${pct(t.precision_before, 0)} → ${pct(t.precision_after, 0)}`, `precision trên tập test (${t.n || "–"} cạnh, tách riêng)`, null, "vt1");
stat(s, 6.6, 2.35, 2.9, pct(t.recall_kept, 0), "cạnh đúng được giữ lại (recall)", C.accent3, "vt2");
txt(s, "Lời nhắc gồm định nghĩa quan hệ + 5 quy tắc rút ra từ lỗi giữa kỳ; trả lời YES / NO / REVERSED. MEMBER_OF đối chiếu thêm Wikidata.", { x: 6.6, y: 3.65, w: 2.9, h: 1.5, fontSize: 12, color: C.text2 });

s.addNotes("Slide 6: Mô hình quan hệ: luật sinh ứng viên, SLM kiểm chứng YES/NO/REVERSED. Đánh giá trên tập test tách riêng, không dùng để tinh chỉnh lời nhắc. Quan hệ yếu (hợp tác, ra mắt, thâu tóm) cải thiện nhiều nhất.");
// ---------------------------------------------------------------- 7. chất lượng
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Làm giàu dữ liệu" });
T(s, "Đánh giá chất lượng đồ thị theo 4 lớp");
stat(s, 0.5, 1.2, 2.8, pct(qual.precision_before), "độ chính xác ước lượng – giữa kỳ", C.text2, "q1");
stat(s, 3.5, 1.2, 2.8, pct(qual.precision_after), "độ chính xác ước lượng – cuối kỳ", null, "q2");
stat(s, 6.5, 1.2, 3.0, `${vn(s2.nodes)} / ${vn(s2.edges)}`, "nút / cạnh sau làm giàu", C.accent2, "q3");
const layers = [["Mẫu gán nhãn tay", "35 cạnh/loại, khoảng tin cậy Wilson 95%"], ["Mô hình thành phần", "Tập test tách riêng cho NER và bộ kiểm chứng"],
                ["Đối chiếu Wikidata", `MEMBER_OF khớp Wikidata: ${pct(evg.final?.wikidata_member?.precision_lower_bound ?? evg.midterm?.wikidata_member?.precision_lower_bound)}`],
                ["Kiểm tra cấu trúc", `Vi phạm kiểu: ${evg.final?.structure?.type_violations ?? "–"}, dẫn chứng: ${pct(evg.final?.structure?.evidence_coverage, 0)} cạnh`]];
layers.forEach(([h, b], i) => {
  const x = 0.5 + (i % 2) * 4.55, y = 2.65 + Math.floor(i / 2) * 1.2;
  box(s, x, y, 4.4, 1.0, HEX.lt2, `layer${i}`);
  txt(s, h, { x: x + 0.15, y: y + 0.08, w: 4.1, h: 0.4, fontSize: 14, bold: true, color: C.accent2 });
  txt(s, b, { x: x + 0.15, y: y + 0.48, w: 4.1, h: 0.45, fontSize: 12, color: C.text2 });
});

s.addNotes("Slide 7: Phương án đánh giá 4 lớp: mẫu tay có khoảng tin cậy, đánh giá mô hình thành phần, đối chiếu Wikidata, kiểm tra cấu trúc tự động.");
// ---------------------------------------------------------------- 8. thế giới nhỏ
pres.addSection({ title: "Phân tích mạng" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phân tích mạng" });
const sw = sna.small_world?.full || {};
T(s, `Thế giới nhỏ: trung bình ${vn(sw.apl, 2)} bước giữa hai thực thể bất kỳ`);
const hist = sw.distance_hist || {}, ks = Object.keys(hist).map(Number).sort((a, b) => a - b).filter((k) => k <= 12);
s.addChart(pres.charts.BAR, [{ name: "% cặp nút", labels: ks.map(String), values: ks.map((k) => +(100 * hist[k] / sw.pairs).toFixed(1)) }],
  Object.assign({ x: 0.4, y: 1.0, w: 5.6, h: 4.2, chartColors: [HEX.accent2], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelColor: "4A4560",
    showTitle: true, title: "Phân bố khoảng cách ngắn nhất (mọi cặp nút)", titleFontSize: 11, titleFontFace: "+mn-lt", titleColor: "4A4560", catAxisTitle: "số bước", showCatAxisTitle: true, catAxisTitleFontSize: 10, catAxisTitleColor: "4A4560" }, chartBase));
s.addTable([hdr(["", "L", "C"]), ["Mạng thực", vn(sw.apl, 2), vn(sw.transitivity, 4)],
            ["Erdős–Rényi", vn(sw.random?.erdos_renyi?.apl, 2), vn(sw.random?.erdos_renyi?.transitivity, 4)],
            ["Mô hình cấu hình", vn(sw.random?.configuration?.apl, 2), vn(sw.random?.configuration?.transitivity, 4)]],
  { x: 6.3, y: 1.1, w: 3.2, colW: [1.5, 0.8, 0.9], fontSize: 12, fontFace: "Calibri", border: { type: "solid", color: "E4E1EE", pt: 0.5 }, rowH: 0.38 });
stat(s, 6.3, 2.85, 1.5, `σ = ${vn(sw.sigma, 0)}`, "σ > 1 ⇒ thế giới nhỏ", null, "sig");
stat(s, 7.95, 2.85, 1.55, pct(sw.share_pairs_within_6, 0), "cặp nút ≤ 6 bước", C.accent3, "six");
txt(s, `Tính đủ ${vn(sw.pairs)} cặp nút trong thành phần liên thông lớn nhất (${pct(sw.lcc_ratio, 0)} số nút).`, { x: 6.3, y: 4.15, w: 3.2, h: 0.8, fontSize: 11, color: C.text2, italic: true });

s.addNotes("Slide 8: Chứng minh thế giới nhỏ: tính đường đi ngắn nhất trên MỌI cặp nút, L xấp xỉ đồ thị ngẫu nhiên nhưng hệ số phân cụm cao hơn hàng chục lần, sigma lớn hơn 1 rất nhiều.");
// ---------------------------------------------------------------- 9. xếp hạng
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phân tích mạng" });
T(s, "Xếp hạng: công ty và giải thưởng dẫn đầu PageRank");
const top = (sna.top?.pagerank || []).slice(0, 10).reverse();
s.addChart(pres.charts.BAR, [{ name: "PageRank ×10³", labels: top.map((n) => n.name), values: top.map((n) => +(n.value * 1000).toFixed(2)) }],
  Object.assign({ x: 0.4, y: 1.0, w: 5.2, h: 4.3, barDir: "bar", chartColors: [HEX.accent1], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelColor: "4A4560",
    showTitle: true, title: "Top 10 PageRank (×10⁻³)", titleFontSize: 11, titleFontFace: "+mn-lt", titleColor: "4A4560" }, chartBase));
const tb = sna.top_by_type || {};
const rowsT = [hdr(["#", "Nghệ sĩ", "Nhóm", "Nhãn hàng"])];
for (let i = 0; i < 5; i++) rowsT.push([String(i + 1), tb.Artist?.[i]?.name || "", tb.Group?.[i]?.name || "", tb.Brand?.[i]?.name || ""]);
s.addTable(rowsT, { x: 5.85, y: 1.1, w: 3.65, colW: [0.3, 1.15, 1.1, 1.1], fontSize: 10.5, fontFace: "Calibri", border: { type: "solid", color: "E4E1EE", pt: 0.5 }, rowH: 0.33 });
const rc = sna.rank_correlation_core || {};
txt(s, `Spearman: PageRank–bậc ${vn(rc["pagerank~degree"]?.spearman, 2)}, bậc–betweenness ${vn(rc["degree~betweenness"]?.spearman, 2)}. PageRank đo “được nhiều nút quan trọng trỏ tới”; bậc đo “nhiều quan hệ”; betweenness tìm cầu nối.`,
    { x: 5.85, y: 3.25, w: 3.65, h: 1.6, fontSize: 12, color: C.text2 });

s.addNotes("Slide 9: PageRank đưa công ty và giải thưởng lên đầu vì nhiều nghệ sĩ trỏ tới; bậc đề cao các nhóm nhạc. Theo từng loại nút giúp nhãn hàng chọn đại sứ.");
// ---------------------------------------------------------------- 10. cộng đồng
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phân tích mạng" });
const lv = sna.communities?.full?.louvain || {}, kc = sna.kcore || {};
T(s, `${vn(lv.count)} cộng đồng, modularity ${vn(lv.modularity, 2)}: mỗi tập đoàn là một hệ sinh thái`);
if (fig("communities_top8.png")) s.addImage({ path: fig("communities_top8.png"), x: 0.4, y: 1.0, w: 5.0, h: 3.9, sizing: { type: "contain", w: 5.0, h: 3.9 }, altText: "8 cộng đồng lớn nhất" });
(sna.core_communities_top || []).slice(0, 4).forEach((c, i) => {
  const y = 1.0 + i * 0.82;
  box(s, 5.65, y, 3.85, 0.72, HEX.lt2, `comm${i}`);
  txt(s, `${c.label}`, { x: 5.75, y: y + 0.04, w: 3.65, h: 0.32, fontSize: 12, bold: true, color: C.accent2 });
  txt(s, `${c.size} nút · hạt nhân: ${c.nucleus.slice(0, 4).join(", ")}`, { x: 5.75, y: y + 0.36, w: 3.65, h: 0.32, fontSize: 10.5, color: C.text2 });
});
txt(s, [{ text: `Hạt nhân toàn ngành (${vn(kc.core_kmax)}-core, ${vn(kc.core_nucleus_size)} nút): `, options: { bold: true, color: C.accent1 } },
        { text: (kc.core_nucleus || []).slice(0, 10).map((n) => n.name).join(", ") }], { x: 5.65, y: 4.35, w: 3.85, h: 0.9, fontSize: 11 });

s.addNotes("Slide 10: Louvain chạy 10 seed, Leiden và LPA để so sánh. Mỗi cộng đồng tương ứng một hệ sinh thái tập đoàn. Hạt nhân = k-core lớn nhất.");
// ---------------------------------------------------------------- 11. SLM + biểu diễn
pres.addSection({ title: "Ứng dụng chatbot" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Ứng dụng chatbot" });
T(s, "Mô hình ngôn ngữ nhỏ và biểu diễn đồ thị tri thức");
box(s, 0.5, 1.2, 4.3, 3.6, HEX.lt2, "slm");
txt(s, [{ text: "Qwen2.5-7B-Instruct\n", options: { bold: true, color: C.accent1, fontSize: 18 } },
        { text: "7,6 tỷ tham số ≤ 9 tỷ · lượng tử Q4_K_M 4,7 GB\nChạy cục bộ qua Ollama, CPU 4 nhân\nTốt tiếng Việt + Anh trong cùng câu\nStructured output (JSON Schema), gọi công cụ\nApache 2.0, nhiệt độ 0 – tái lập được" }],
    { x: 0.65, y: 1.3, w: 4.0, h: 3.4, fontSize: 13, paraSpaceAfter: 4 });
box(s, 5.1, 1.2, 4.4, 3.6, HEX.lt2, "kg");
txt(s, [{ text: "Đồ thị tri thức trên Neo4j\n", options: { bold: true, color: C.accent2, fontSize: 18 } },
        { text: "Nút :Entity + nhãn loại, mang chỉ số SNA (pagerank, betweenness, coreness, cộng đồng)\nCạnh có support, ngày, nguồn gốc rule/llm, trạng thái kiểm chứng\nMỗi cạnh kèm tối đa 3 câu báo + URL làm dẫn chứng" }],
    { x: 5.25, y: 1.3, w: 4.1, h: 3.4, fontSize: 13, paraSpaceAfter: 4 });

s.addNotes("Slide 11: Lý do chọn Qwen2.5-7B: dưới 9 tỷ tham số, tiếng Việt tốt, structured output. Đồ thị lưu trên Neo4j kèm chỉ số SNA để chatbot trả lời cả câu hỏi phân tích.");
// ---------------------------------------------------------------- 12. GraphRAG
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Ứng dụng chatbot" });
T(s, "GraphRAG: SLM chọn công cụ suy luận đa bước trên đồ thị");
const flow = [["1", "Liên kết thực thể", "Aho–Corasick trên bí danh"], ["2", "Định tuyến", "SLM chọn 1/16 công cụ (JSON)"],
              ["3", "Suy luận đa bước", "Cypher 1–5 bước + đồ thị con + đường đi"], ["4", "Sinh câu trả lời", "Chuỗi suy luận + dẫn chứng [n]"]];
flow.forEach(([n, h, b], i) => {
  const y = 1.1 + i * 0.95;
  s.addShape(pres.shapes.OVAL, { x: 0.5, y: y + 0.1, w: 0.55, h: 0.55, fill: { color: HEX.accent1 }, line: { color: HEX.accent1 }, objectName: `f${i}` });
  txt(s, n, { x: 0.5, y: y + 0.1, w: 0.55, h: 0.55, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
  txt(s, h, { x: 1.2, y: y + 0.03, w: 3.2, h: 0.38, fontSize: 15, bold: true });
  txt(s, b, { x: 1.2, y: y + 0.4, w: 3.2, h: 0.4, fontSize: 12, color: C.text2 });
});
const tools = ["facts", "member_facts", "labelmates", "labelmate_brands", "company_roster", "company_alumni", "brand_network", "company_brands", "path", "common", "community", "ranking", "recommend_ambassadors", "recommend_brands", "portrait", "cypher (dự phòng)"];
box(s, 4.7, 1.1, 4.8, 3.75, HEX.lt2, "tools");
txt(s, "16 công cụ", { x: 4.85, y: 1.18, w: 4.5, h: 0.38, fontSize: 15, bold: true, color: C.accent2 });
tools.forEach((tl, i) => {
  const x = 4.85 + (i % 2) * 2.3, y = 1.6 + Math.floor(i / 2) * 0.4;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 2.15, h: 0.33, fill: { color: HEX.lt1 }, line: { color: "D9D4EA", width: 0.75 }, rectRadius: 0.06, objectName: `tool${i}` });
  txt(s, tl, { x, y, w: 2.15, h: 0.33, fontSize: 10.5, align: "center", valign: "middle", margin: 0, fontFace: "Courier New" });
});

s.addNotes("Slide 12: 4 bước của GraphRAG. Công cụ là các mẫu Cypher đa bước đã kiểm thử, SLM 7B viết Cypher tự do hay sai nên chỉ dùng làm dự phòng.");
// ---------------------------------------------------------------- 13. giao diện
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Ứng dụng chatbot" });
T(s, "Ứng dụng: hỏi đáp, dashboard phân tích mạng, chân dung nút");
[["ui_chat.png", "Hỏi đáp GraphRAG + đồ thị con"], ["ui_dash.png", "Dashboard phân tích mạng"], ["ui_node.png", "Chân dung toàn cảnh của nút"]].forEach(([f, cap], i) => {
  const x = 0.4 + i * 3.1;
  if (shot(f)) s.addImage({ path: shot(f), x, y: 1.1, w: 2.95, h: 1.84, altText: cap });
  txt(s, cap, { x, y: 3.0, w: 2.95, h: 0.4, fontSize: 12, bold: true, align: "center" });
});
txt(s, "Demo trực tiếp: chuyển chế độ GraphRAG / Text2Cypher / RAG văn bản / chỉ LLM để so sánh ngay trên cùng một câu hỏi.", { x: 0.4, y: 3.6, w: 9.2, h: 0.8, fontSize: 14, color: C.text2 });

s.addNotes("Slide 13: Chuyển sang demo 5 phút: (1) hỏi 'Nhãn hàng nào có đại sứ cùng công ty với Jennie?' xem đồ thị con và chuỗi suy luận; (2) đổi chế độ chỉ LLM để so sánh; (3) mở dashboard; (4) mở chân dung BLACKPINK.");
// ---------------------------------------------------------------- 14. kết quả QA
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Ứng dụng chatbot" });
T(s, `GraphRAG trả lời đúng ${pct(qa.graphrag?.all?.recall, 0)} thực thể đáp án, gấp nhiều lần RAG văn bản`);
const kinds = ["1-hop", "2-hop", "3-hop", "path", "SNA", "giao"], klab = { "1-hop": "1 bước", "2-hop": "2 bước", "3-hop": "3 bước", path: "Đường đi", SNA: "Phân tích mạng", giao: "Giao điều kiện" };
const sysn = [["llm", "Chỉ LLM"], ["textrag", "RAG văn bản"], ["cypher", "Text2Cypher"], ["graphrag", "GraphRAG"]];
s.addChart(pres.charts.BAR, sysn.map(([k, n]) => ({ name: n, labels: kinds.map((x) => klab[x]), values: kinds.map((x) => +(100 * (qa[k]?.[x]?.recall ?? 0)).toFixed(0)) })),
  Object.assign({ x: 0.4, y: 1.0, w: 6.2, h: 4.3, barGrouping: "clustered", chartColors: ["C9C3E6", "4EA8DE", "F4A261", HEX.accent1], showLegend: true, legendPos: "b", legendFontSize: 10,
    valAxisMaxVal: 100, valAxisMinVal: 0, showTitle: true, title: "Recall đáp án theo nhóm câu hỏi (%)", titleFontSize: 11, titleFontFace: "+mn-lt", titleColor: "4A4560" }, chartBase));
sysn.slice().reverse().forEach(([k, n], i) => {
  const y = 1.05 + i * 0.98;
  box(s, 6.85, y, 2.65, 0.85, k === "graphrag" ? "FCE4EC" : HEX.lt2, `qa${i}`);
  txt(s, pct(qa[k]?.all?.recall, 0), { x: 6.95, y: y + 0.07, w: 1.1, h: 0.7, fontSize: 24, bold: true, color: k === "graphrag" ? C.accent1 : C.text2, fontFace: "Cambria", valign: "middle" });
  txt(s, `${n}\n${vn(qa[k]?.all?.seconds, 0)} giây/câu`, { x: 8.05, y: y + 0.1, w: 1.4, h: 0.65, fontSize: 11, color: C.text1, valign: "middle" });
});

s.addNotes("Slide 14: 30 câu hỏi có đáp án lấy từ đồ thị, cùng một SLM. GraphRAG vượt trội ở câu hỏi đa bước và phân tích mạng, nơi đáp án không nằm trong một câu báo nào.");
// ---------------------------------------------------------------- 15. kết luận
pres.addSection({ title: "Kết luận" });
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Kết luận" });
s.addText("Kết luận", { placeholder: "title" });
s.addText(`SLM 7B chạy cục bộ đủ để làm sạch đồ thị (${pct(qual.precision_before, 0)} → ${pct(qual.precision_after, 0)}) và làm lõi chatbot đa bước.\n` +
          `Mạng là thế giới nhỏ (L = ${vn(sw.apl, 2)}, σ = ${vn(sw.sigma, 0)}), xoay quanh các tập đoàn lớn.\n` +
          "Hướng tiếp: chạy SLM trên toàn bộ 694 nghìn câu (GPU), chuẩn hóa thời gian hợp đồng, mở rộng bộ câu hỏi.", { placeholder: "body" });
s.addNotes("Kết luận và mời hỏi đáp.");

(async () => {
  const out = path.join(ROOT, "report/slides/KGraph_Nhom22_CuoiKy.pptx");
  await pres.writeFile({ fileName: out });
  const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");
  await applyTheme(out, THEME);
  console.log("OK", out);
})();
