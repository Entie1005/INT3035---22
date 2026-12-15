"""Bước 11a (cuối kỳ) — Mô hình kiểm chứng quan hệ bằng SLM (Qwen2.5-7B).

Mỗi cạnh ứng viên do luật sinh ra (nguồn, quan hệ, đích + câu dẫn chứng) được hỏi SLM:
câu văn có KHẲNG ĐỊNH đúng quan hệ đó, đúng hai thực thể và đúng chiều không?
  YES      -> giữ cạnh
  REVERSED -> quan hệ đúng nhưng ngược chiều (sửa chiều)
  NO       -> loại cạnh
Xác suất P(YES) lấy từ logprob của token đầu tiên, cho phép chọn ngưỡng theo đường precision–recall.

Chế độ:
  python verify_edges.py gold    # chạy trên 506 cạnh đã gán nhãn tay (review_sample.csv) để đánh giá mô hình
  python verify_edges.py graph   # chạy trên toàn bộ cạnh của đồ thị (tiếp tục được nếu bị ngắt)
Đầu ra: data/enriched/verify_gold.jsonl, data/enriched/verify_graph.jsonl
"""
import argparse
import csv
import json
import sys
import re
import time

from common import DATA, OUT_DIR, read_jsonl
from llm import chat, label_probs

ENR = DATA / "enriched"
ENR.mkdir(exist_ok=True)

REL_DEF = {
    "MEMBER_OF": "A là thành viên (hiện tại hoặc cũ) của nhóm nhạc B",
    "DEBUTED_UNDER": "A (nghệ sĩ/nhóm) RA MẮT lần đầu dưới trướng công ty B (B là công ty quản lý/hãng đĩa của A khi ra mắt)",
    "SIGNED_WITH": "A ký hợp đồng mới / đầu quân / gia nhập công ty B (lần đầu ký với B, không phải tái ký)",
    "RENEWED_CONTRACT": "A đã tái ký / gia hạn hợp đồng với công ty B (đã xảy ra, không phải đang đàm phán)",
    "LEFT_COMPANY": "A rời công ty B / chấm dứt hoặc không gia hạn hợp đồng với B",
    "LEFT_GROUP": "A đã rời nhóm B / rút khỏi nhóm (đã xảy ra, không phải mong muốn hay tin đồn)",
    "COLLABORATED_WITH": "A và B hợp tác ÂM NHẠC (song ca, featuring, bài hát chung, sân khấu chung) — không tính phim, "
                         "show truyền hình, quảng cáo, so sánh",
    "BRAND_AMBASSADOR": "A là đại sứ / gương mặt đại diện / house ambassador của nhãn hàng B",
    "RELEASED": "A phát hành / thể hiện bài hát hoặc album B (B là tác phẩm âm nhạc của chính A)",
    "WON_AWARD": "A giành giải / chiến thắng tại B (giải thưởng hoặc chương trình âm nhạc)",
    "NOMINATED_FOR": "A được đề cử tại giải B (đề cử chính thức đã công bố)",
    "PERFORMED_AT": "A biểu diễn / trình diễn / xuất hiện trên sân khấu tại sự kiện B (đã hoặc chắc chắn sẽ diễn ra)",
    "SUBSIDIARY_OF": "Công ty A là công ty con / nhãn trực thuộc của công ty mẹ B",
    "ACQUIRED_STAKE": "Công ty A mua lại / thâu tóm / mua cổ phần / đầu tư vào công ty B",
    "PRODUCED_FOR": "A sáng tác / sản xuất / viết nhạc cho B",
    "LEGAL_ACTION": "A kiện / khởi kiện / tố cáo B trước pháp luật (A là bên đi kiện, B là bên bị kiện)",
}

SYSTEM = """Bạn là chuyên gia kiểm chứng dữ liệu cho đồ thị tri thức ngành giải trí (K-pop, US-UK).
Cho một quan hệ ứng viên (A, quan hệ, B) và câu dẫn chứng trích từ báo. Hãy xét câu có KHẲNG ĐỊNH quan hệ đó không.
Quy tắc:
- Đúng chủ thể: nếu câu nói về MỘT THÀNH VIÊN (vd Lisa) mà A là cả NHÓM (BLACKPINK) hoặc ngược lại -> NO.
- Đúng thực thể: nếu tên A hoặc B trong câu thực ra chỉ người/vật khác, hoặc A, B bị ghép sai trong câu liệt kê -> NO.
- Phải là sự thật đã/đang xảy ra: tin đồn, phỏng đoán, mong muốn của fan, giả định, đang đàm phán, bị phủ nhận -> NO.
- Đúng ngữ cảnh: hợp tác trong phim, show truyền hình, quảng cáo, so sánh thành tích không phải hợp tác âm nhạc -> NO.
- Nếu quan hệ đúng nhưng chiều ngược lại (B quan hệ với A) -> REVERSED.
Chỉ trả lời đúng một từ: YES, NO hoặc REVERSED."""

LABELS = ["YES", "NO", "REVERSED"]
SYSTEM_COT = SYSTEM.replace("Chỉ trả lời đúng một từ: YES, NO hoặc REVERSED.",
                            "Trước tiên viết 1–2 câu ngắn phân tích (ai làm gì với ai trong câu), sau đó dòng cuối ghi "
                            "'Kết luận: YES', 'Kết luận: NO' hoặc 'Kết luận: REVERSED'.")
_ALIASES = None


def aliases(name):
    """Tên gọi khác của thực thể (từ điển Wikidata/thủ công) giúp SLM khớp 'Taemin' với 'Lee Taemin'."""
    global _ALIASES
    if _ALIASES is None:
        _ALIASES = {}
        for e in read_jsonl(DATA / "gazetteer/entities.jsonl"):
            if e["type"] not in ("Song", "Album"):
                _ALIASES.setdefault(e["name"], [])
                _ALIASES[e["name"]] += [a for a in e["aliases"] if a != e["name"] and a.isascii()]
    al = list(dict.fromkeys(_ALIASES.get(name, [])))[:4]
    return f"{name} (tên khác: {', '.join(al)})" if al else name


def ask(src, rel, dst, sentences, cot=False):
    sents = "\n".join(f"- \"{s}\"" for s in sentences)
    if cot:
        user = (f"Quan hệ ứng viên: A = {aliases(src)}; B = {aliases(dst)}; quan hệ = {rel}: {REL_DEF[rel]}.\n"
                f"Câu dẫn chứng:\n{sents}\n"
                "Lưu ý: đại từ đầu câu (Cô, Anh, Nhóm, She, They...) thường chỉ nhân vật chính của bài báo; "
                "tên có thể viết khác (Jihyo = Park Ji-hyo).")
        resp = chat([{"role": "system", "content": SYSTEM_COT}, {"role": "user", "content": user}], max_tokens=160)
        txt = resp["message"]["content"]
        m = re.findall(r"(YES|NO|REVERSED)", txt.split("Kết luận")[-1].upper())
        ans = m[-1] if m else "NO"
        return {"answer": ans, "p": {l: float(l == ans) for l in LABELS}, "rationale": txt.strip()}
    user = (f"Quan hệ ứng viên: A = {aliases(src)}; B = {aliases(dst)}; quan hệ = {rel}: {REL_DEF[rel]}.\n"
            f"Câu dẫn chứng:\n{sents}\n"
            f"Ít nhất một câu có khẳng định \"{src}\" {rel} \"{dst}\" không? Trả lời YES, NO hoặc REVERSED.")
    resp = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                max_tokens=3, logprobs=True)
    p = label_probs(resp, LABELS)
    return {"answer": resp["message"]["content"].strip(), "p": p}


_WD = None


def wikidata_member(src_id, dst_id):
    """Wikidata (P463, lấy từ từ điển) có xác nhận nghệ sĩ src là thành viên nhóm dst không."""
    global _WD
    if _WD is None:
        _WD = {e["id"]: set(e.get("groups") or []) for e in read_jsonl(DATA / "gazetteer/entities.jsonl")
               if e["type"] == "Artist"}
    return dst_id in _WD.get(src_id, ())


def needs_llm(rel, support, wd_ok):
    """Cạnh nào cần SLM kiểm chứng (tiết kiệm tính toán): MEMBER_OF đã được Wikidata xác nhận và
    RELEASED có >= 2 bài báo được giữ thẳng (độ chính xác trên mẫu tay ~100%)."""
    if rel == "MEMBER_OF" and wd_ok:
        return False
    if rel == "RELEASED" and support >= 2:
        return False
    return True


def decide(rel, answer, support, wd_ok=False):
    """Chính sách hợp nhất (chọn trên tập dev): trả về 'keep', 'reverse' hoặc 'drop'.
    - MEMBER_OF: giữ nếu Wikidata xác nhận hoặc SLM nói YES (SLM rất khắt khe với câu dạng "X's Y").
    - RELEASED: chỉ loại khi SLM nói NO và chỉ có 1 bài báo.
    - Quan hệ khác: YES giữ; REVERSED đảo chiều; NO loại trừ khi support >= 5."""
    a = (answer or "").upper()
    if rel == "MEMBER_OF":
        return "keep" if wd_ok or a.startswith("YES") else "drop"
    if a.startswith("YES") or not a:
        return "keep"
    if a.startswith("REV") and rel != "COLLABORATED_WITH":
        return "reverse"
    if rel == "RELEASED":
        return "keep" if support >= 2 else "drop"
    return "keep" if support >= 5 else "drop"


def run_gold():
    out = ENR / "verify_gold.jsonl"
    done = {(r["rel"], r["src"], r["dst"]) for r in read_jsonl(out)}
    rows = list(csv.DictReader(open(OUT_DIR / "review_sample.csv", encoding="utf-8")))
    with open(out, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            k = (r["rel"], r["src"], r["dst"])
            if k in done:
                continue
            res = ask(r["src"], r["rel"], r["dst"], [r["sentence"]])
            f.write(json.dumps({**{x: r[x] for x in ("rel", "src", "dst", "label")}, **res}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                print(i, k, res["answer"], file=sys.stderr, flush=True)


def run_graph(rels=None, limit=None):
    out = ENR / "verify_graph.jsonl"
    done = {(r["src"], r["rel"], r["dst"]) for r in read_jsonl(out)}
    names = {r["id"]: r["name"] for r in csv.DictReader(open(OUT_DIR / "nodes.csv", encoding="utf-8"))}
    ev = list(read_jsonl(OUT_DIR / "edges_evidence.jsonl"))
    if rels:
        ev = [e for e in ev if e["rel"] in rels]
    # ưu tiên cạnh lõi trước, cạnh bài hát/album sau
    ev.sort(key=lambda e: (e["rel"] == "RELEASED", -e["support"]))
    t0, n = time.time(), 0
    with open(out, "a", encoding="utf-8") as f:
        for e in ev:
            k = (e["src"], e["rel"], e["dst"])
            if k in done or not needs_llm(e["rel"], e["support"], wikidata_member(e["src"], e["dst"])):
                continue
            sents = [x["sentence"][:300] for x in e["evidence"]][:2]
            res = ask(names[e["src"]], e["rel"], names[e["dst"]], sents)
            f.write(json.dumps({"src": e["src"], "rel": e["rel"], "dst": e["dst"], "support": e["support"], **res},
                               ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 50 == 0:
                print(f"{n} cạnh, {(time.time() - t0) / n:.2f}s/cạnh", file=sys.stderr, flush=True)
            if limit and n >= limit:
                break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gold", "graph"])
    ap.add_argument("--rels", nargs="*")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    run_gold() if a.mode == "gold" else run_graph(a.rels, a.limit)
