"""Gọi mô hình ngôn ngữ nhỏ Qwen2.5-7B-Instruct (Q4_K_M, 7,6 tỷ tham số) chạy cục bộ qua Ollama.

Biến môi trường: OLLAMA_URL (mặc định http://localhost:11434), LLM_MODEL (mặc định qwen2.5:7b).
"""
import json
import math
import os
import re

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("LLM_MODEL", "qwen2.5:7b")


def chat(messages, max_tokens=512, temperature=0.0, logprobs=False, fmt=None, num_ctx=8192, timeout=600):
    body = {"model": MODEL, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": num_ctx, "seed": 42}}
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = 10
    if fmt:
        body["format"] = fmt
    r = requests.post(OLLAMA_URL + "/api/chat", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()


def label_probs(resp, labels):
    """Xác suất (chuẩn hóa) của từng nhãn dựa trên top-logprobs của token đầu tiên."""
    lp = resp.get("logprobs") or []
    if not lp:
        txt = resp["message"]["content"].strip().upper()
        return {l: float(txt.startswith(l)) for l in labels}
    probs = {l: 0.0 for l in labels}
    for t in lp[0]["top_logprobs"]:
        tok = t["token"].strip().upper()
        if not tok:
            continue
        for l in labels:
            if l.startswith(tok) or tok.startswith(l):
                probs[l] += math.exp(t["logprob"])
                break
    z = sum(probs.values()) or 1.0
    return {l: p / z for l, p in probs.items()}


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"[\[{].*[\]}]", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None
