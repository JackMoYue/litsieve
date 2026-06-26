#!/usr/bin/env python3
"""LitSieve backend.

This server never fabricates literature judgments from filenames or titles.
It extracts readable body text first, then asks DeepSeek to analyze that text.
"""

from __future__ import annotations

import cgi
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

try:
    import pdfplumber
except Exception:  # pragma: no cover
    pdfplumber = None

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover
    PdfReader = None

try:
    import docx
except Exception:  # pragma: no cover
    docx = None

try:
    import fitz
except Exception:  # pragma: no cover
    fitz = None


APP_DIR = Path(__file__).resolve().parent
BUILD_VERSION = "v2-real-backend-2026-06-26"
DEEPSEEK_ENDPOINT = os.environ.get("DEEPSEEK_API_BASE", "https://api.deepseek.com/chat/completions")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
MIN_EXTRACTED_TEXT_CHARS = int(os.environ.get("MIN_EXTRACTED_TEXT_CHARS", "80"))
MODEL_TEXT_CHUNK_CHARS = int(os.environ.get("MODEL_TEXT_CHUNK_CHARS", "18000"))
MODEL_MAX_DIRECT_CHARS = int(os.environ.get("MODEL_MAX_DIRECT_CHARS", "54000"))
PREFERRED_TESSERACT_LANGS = [
    "eng",
    "chi_sim",
    "chi_tra",
    "jpn",
    "jpn_vert",
    "kor",
    "rus",
    "ara",
    "deu",
    "fra",
    "spa",
    "por",
    "ita",
    "hin",
    "ben",
    "san",
    "tha",
    "vie",
    "ind",
    "msa",
    "mon",
    "tur",
    "ell",
    "heb",
    "urd",
    "fas",
    "tam",
    "nep",
    "ukr",
    "nor",
    "dan",
    "fin",
    "nld",
    "swe",
    "pol",
    "ces",
    "slk",
    "ron",
    "bul",
    "srp",
    "hun",
    "lat",
    "amh",
    "kat",
    "aze",
    "afr",
    "mkd",
    "tgk",
    "uzb",
    "kaz",
    "kir",
    "som",
    "swa",
    "yor",
    "asm",
    "pan",
]


class APIError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class LitSieveHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(APP_DIR), **kwargs)

    def do_GET(self) -> None:
        if self.path == "/healthz":
            self.send_json(200, {"ok": True, "engine": "litsieve", "version": BUILD_VERSION})
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        if self.path == "/healthz":
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("X-LitSieve-Version", BUILD_VERSION)
            self.end_headers()
            return
        super().do_HEAD()

    def do_POST(self) -> None:
        if self.path != "/api/analyze":
            self.send_error(404, "Unknown API route")
            return

        try:
            payload = parse_multipart(self)
            self.send_json(200, analyze_payload(payload))
        except APIError as exc:
            self.send_json(exc.status, {"error": exc.message, "results": [], "version": BUILD_VERSION})
        except Exception as exc:
            self.send_json(500, {"error": str(exc), "results": [], "version": BUILD_VERSION})

    def send_json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-LitSieve-Version", BUILD_VERSION)
        self.end_headers()
        self.wfile.write(body)


def parse_multipart(handler: LitSieveHandler) -> dict[str, Any]:
    content_type = handler.headers.get("Content-Type", "")
    if not content_type.startswith("multipart/form-data"):
        raise APIError(400, "请求格式错误：需要 multipart/form-data。")

    form = cgi.FieldStorage(
        fp=handler.rfile,
        headers=handler.headers,
        environ={
            "REQUEST_METHOD": "POST",
            "CONTENT_TYPE": content_type,
            "CONTENT_LENGTH": handler.headers.get("Content-Length", "0"),
        },
        keep_blank_values=True,
    )

    request_raw = get_field_value(form, "request") or "{}"
    request_data = json.loads(request_raw)

    metadata: list[dict[str, Any]] = []
    for key in sorted((k for k in form.keys() if k.startswith("metadata_")), key=lambda value: int(value.split("_", 1)[1])):
        metadata.append(json.loads(get_field_value(form, key) or "{}"))

    file_fields = []
    if "files" in form:
        file_field = form["files"]
        file_fields = file_field if isinstance(file_field, list) else [file_field]

    files = []
    for item in file_fields:
        if getattr(item, "filename", None):
            files.append({"filename": item.filename, "content": item.file.read()})

    return {"request": request_data, "metadata": metadata, "files": files}


def get_field_value(form: cgi.FieldStorage, key: str) -> str | None:
    if key not in form:
        return None
    field = form[key]
    if isinstance(field, list):
        field = field[0]
    value = field.value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def analyze_payload(payload: dict[str, Any]) -> dict[str, Any]:
    request = payload.get("request") or {}
    materials = build_materials(payload.get("metadata") or [], payload.get("files") or [])
    if not materials:
        raise APIError(400, "请先上传文献、图片、PDF，或粘贴一段材料。")

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise APIError(503, "管理员尚未在云端配置 DeepSeek 服务，系统不能生成文献筛选结论。")

    unreadable = [material for material in materials if not has_enough_text(material)]
    if unreadable:
        names = "、".join(material["title"] for material in unreadable[:5])
        suffix = f"等 {len(unreadable)} 份材料" if len(unreadable) > 5 else ""
        raise APIError(
            422,
            f"以下材料未能抽取到足够正文，系统不会依据标题或文件名生成筛选结论：{names}{suffix}。请上传文本版 PDF、清晰扫描件或可复制文字的文件。",
        )

    return {
        "engineMode": "deepseek",
        "version": BUILD_VERSION,
        "results": analyze_with_deepseek(request, materials, api_key),
    }


def has_enough_text(material: dict[str, Any]) -> bool:
    compact = re.sub(r"\s+", "", material.get("text", ""))
    return len(compact) >= MIN_EXTRACTED_TEXT_CHARS


def build_materials(metadata: list[dict[str, Any]], files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    file_iter = iter(files)
    materials = []

    for meta in metadata:
        file_info = next(file_iter, None) if not meta.get("pastedText") else None
        filename = file_info["filename"] if file_info else meta.get("title", "pasted text")
        content = file_info["content"] if file_info else (meta.get("pastedText") or "").encode("utf-8")
        extracted = extract_text(filename, content)
        materials.append(
            {
                "id": meta.get("id") or filename,
                "title": meta.get("title") or strip_extension(filename),
                "type": meta.get("type") or "mixed",
                "filename": filename,
                "text": extracted["text"],
                "pages": extracted.get("pages", []),
                "extraction": extracted["method"],
            }
        )

    return materials


def extract_text(filename: str, content: bytes) -> dict[str, Any]:
    ext = Path(filename).suffix.lower()
    if ext in {".txt", ".md", ".csv", ".tsv"}:
        return {"method": "text", "text": decode_text(content), "pages": []}
    if ext == ".docx":
        return extract_docx(content)
    if ext == ".pdf":
        return extract_pdf(content)
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}:
        return extract_image_text(content, ext)
    if not ext:
        return {"method": "pasted", "text": decode_text(content), "pages": []}
    return {"method": "unknown", "text": decode_text(content), "pages": []}


def decode_text(content: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "gb18030", "shift_jis", "big5", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def extract_docx(content: bytes) -> dict[str, Any]:
    if docx is None:
        return {"method": "docx-unavailable", "text": "", "pages": []}
    document = docx.Document(io.BytesIO(content))
    parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return {"method": "docx", "text": "\n".join(parts), "pages": []}


def extract_pdf(content: bytes) -> dict[str, Any]:
    pages: list[dict[str, Any]] = []

    if pdfplumber is not None:
        try:
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                for index, page in enumerate(pdf.pages, start=1):
                    pages.append({"page": index, "text": page.extract_text() or ""})
        except Exception:
            pages = []

    if not any(page["text"].strip() for page in pages) and PdfReader is not None:
        try:
            reader = PdfReader(io.BytesIO(content))
            pages = [{"page": index, "text": page.extract_text() or ""} for index, page in enumerate(reader.pages, start=1)]
        except Exception:
            pages = []

    text = "\n\n".join(f"[p.{page['page']}]\n{page['text']}" for page in pages if page["text"].strip())
    if text.strip():
        return {"method": "pdf-text", "text": text, "pages": pages}

    ocr_result = extract_pdf_ocr(content)
    if ocr_result["text"].strip():
        return ocr_result
    return {"method": ocr_result["method"], "text": "", "pages": pages}


def extract_pdf_ocr(content: bytes) -> dict[str, Any]:
    if fitz is None or not shutil.which("tesseract"):
        return {"method": "pdf-ocr-unavailable", "text": "", "pages": []}

    pages: list[dict[str, Any]] = []
    try:
        document = fitz.open(stream=content, filetype="pdf")
        for index, page in enumerate(document, start=1):
            pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            image_text = extract_image_text(pixmap.tobytes("png"), ".png")["text"]
            pages.append({"page": index, "text": image_text})
    except Exception:
        return {"method": "pdf-ocr-failed", "text": "", "pages": []}

    text = "\n\n".join(f"[p.{page['page']} OCR]\n{page['text']}" for page in pages if page["text"].strip())
    return {"method": "pdf-ocr", "text": text, "pages": pages}


def extract_image_text(content: bytes, ext: str) -> dict[str, Any]:
    tesseract = shutil.which("tesseract")
    if not tesseract:
        return {"method": "image-no-ocr-engine", "text": "", "pages": []}

    suffix = ext if ext.startswith(".") else f".{ext}"
    with tempfile.NamedTemporaryFile(suffix=suffix) as image_file:
        image_file.write(content)
        image_file.flush()
        completed = subprocess.run(
            [tesseract, image_file.name, "stdout", "-l", get_tesseract_lang_arg(tesseract)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    return {"method": "tesseract", "text": completed.stdout.strip(), "pages": []}


def get_tesseract_lang_arg(tesseract: str) -> str:
    configured = os.environ.get("TESSERACT_LANG", "").strip()
    if configured:
        return configured

    try:
        completed = subprocess.run(
            [tesseract, "--list-langs"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except Exception:
        return "eng"

    installed = {line.strip() for line in completed.stdout.splitlines() if line.strip() and not line.startswith("List of")}
    selected = [language for language in PREFERRED_TESSERACT_LANGS if language in installed]
    return "+".join(selected or ["eng"])


def analyze_with_deepseek(request: dict[str, Any], materials: list[dict[str, Any]], api_key: str) -> list[dict[str, Any]]:
    results = []
    for material in materials:
        result = analyze_material_with_deepseek(request, material, api_key)
        results.append(normalize_result(result, material))
    return results


def analyze_material_with_deepseek(request: dict[str, Any], material: dict[str, Any], api_key: str) -> dict[str, Any]:
    text = material["text"].strip()
    if len(text) <= MODEL_MAX_DIRECT_CHARS:
        response = call_deepseek_json(build_model_prompt(request, material), api_key)
        return get_first_result(response)

    chunk_results = []
    for chunk_index, chunk in enumerate(chunk_text(text, MODEL_TEXT_CHUNK_CHARS), start=1):
        chunk_material = {**material, "text": chunk, "title": f"{material['title']} - chunk {chunk_index}"}
        chunk_response = call_deepseek_json(
            build_model_prompt(
                {**request, "chunkMode": True},
                chunk_material,
                extra_rules=["This is one chunk from a longer source. Judge only this chunk and cite visible page or section markers."],
            ),
            api_key,
        )
        chunk_results.append(get_first_result(chunk_response))

    final_response = call_deepseek_json(build_final_prompt(request, material, chunk_results), api_key)
    return get_first_result(final_response)


def call_deepseek_json(prompt: str, api_key: str) -> dict[str, Any]:
    body = {
        "model": DEEPSEEK_MODEL,
        "temperature": 0.1,
        "messages": [
            {
                "role": "system",
                "content": "You are LitSieve, an academic literature screening engine. Return strict JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        DEEPSEEK_ENDPOINT,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise APIError(502, f"DeepSeek 服务返回错误 {exc.code}: {detail}") from exc

    payload = json.loads(raw)
    content = payload["choices"][0]["message"]["content"]
    return parse_model_json(content)


def parse_model_json(content: str) -> dict[str, Any]:
    clean = content.strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*", "", clean)
        clean = re.sub(r"\s*```$", "", clean)
    parsed = json.loads(clean)
    if isinstance(parsed, list):
        return {"results": parsed}
    return parsed


def get_first_result(payload: dict[str, Any]) -> dict[str, Any]:
    results = payload.get("results")
    if isinstance(results, list) and results:
        return results[0]
    if {"status", "contentSummary", "selectionReason"} & set(payload.keys()):
        return payload
    raise APIError(502, "DeepSeek 没有返回有效的文献分析结果。")


def build_model_prompt(request: dict[str, Any], material: dict[str, Any], extra_rules: list[str] | None = None) -> str:
    text = material["text"].strip()
    return json.dumps(
        {
            "task": "Screen one uploaded material for relevance to the user's research need.",
            "requirements": request,
            "material": {
                "id": material["id"],
                "title": material["title"],
                "type": material["type"],
                "extraction": material["extraction"],
                "textLength": len(text),
                "text": text,
            },
            "outputSchema": output_schema(material),
            "rules": [
                "Always output in the selected outputLanguage.",
                "Use only the supplied material.text as evidence.",
                "The title, filename, type, and extraction method are metadata for identification only; never use them as relevance evidence.",
                "Do not say that OCR, DeepSeek, backend, or future analysis is needed. Return a final judgment from the supplied text.",
                "Do not require literal keyword appearance when keywordMode is concept.",
                "Translate concepts across languages internally.",
                "If only one chapter, section, page, or passage is useful, status must be maybe and usableScope must name it.",
                "If the whole text directly supports the research need, status should be keep.",
                "Only reject after the supplied text shows it cannot support the user's need.",
                "contentSummary must summarize the actual material text, including concrete subjects, period, objects, methods, claims, or examples found in the text.",
                "selectionReason must explain the judgment with evidence from material.text, not from the title.",
                "segments must include page, chapter, section, or passage locators when visible in material.text.",
            ]
            + (extra_rules or []),
        },
        ensure_ascii=False,
    )


def build_final_prompt(request: dict[str, Any], material: dict[str, Any], chunk_results: list[dict[str, Any]]) -> str:
    return json.dumps(
        {
            "task": "Combine chunk-level readings into one final screening result for the whole uploaded material.",
            "requirements": request,
            "material": {
                "id": material["id"],
                "title": material["title"],
                "type": material["type"],
                "extraction": material["extraction"],
            },
            "chunkReadings": chunk_results,
            "outputSchema": output_schema(material),
            "rules": [
                "Always output in the selected outputLanguage.",
                "Use only chunkReadings as evidence.",
                "Never mention waiting for OCR, DeepSeek, backend, or future analysis.",
                "If only part of the material is useful, status must be maybe and usableScope must name that part.",
                "contentSummary must synthesize the actual chunk summaries, not the title.",
            ],
        },
        ensure_ascii=False,
    )


def output_schema(material: dict[str, Any]) -> dict[str, Any]:
    return {
        "results": [
            {
                "id": material["id"],
                "title": material["title"],
                "status": "keep | maybe | reject",
                "score": "0-100 number",
                "tags": ["short tags"],
                "contentSummary": "specific summary of actual material text in requested output language",
                "usableScope": "full work/chapter/section/passage/page scope in requested output language",
                "selectionReason": "reason for using or not using, supported by actual text evidence",
                "limitations": "citation/source limits in requested output language",
                "segments": [{"label": "chapter/page/section", "score": 0, "text": "short locator or excerpt"}],
            }
        ]
    }


def normalize_result(result: dict[str, Any], material: dict[str, Any]) -> dict[str, Any]:
    status_raw = pick_value(result, "status", "verdict", "decision", "判断")
    status = normalize_status(status_raw)
    content_summary = pick_value(result, "contentSummary", "content_summary", "summary", "摘要", "内容概述")
    usable_scope = pick_value(result, "usableScope", "usable_scope", "usableRange", "usable_range", "scope", "可用范围")
    selection_reason = pick_value(result, "selectionReason", "selection_reason", "reason", "rationale", "选用原因", "选用或不选用原因")
    limitations = pick_value(result, "limitations", "limits", "usageLimitations", "使用限制")
    segments = pick_value(result, "segments", "evidence", "passages", "片段评分")

    normalized = {
        "id": result.get("id") or material["id"],
        "title": result.get("title") or material["title"],
        "status": status,
        "score": int(result.get("score") or 60),
        "tags": result.get("tags") or [],
        "contentSummary": normalize_text_field(content_summary),
        "usableScope": normalize_text_field(usable_scope),
        "selectionReason": normalize_text_field(selection_reason),
        "limitations": normalize_text_field(limitations) or "使用前仍需核对原文页码、出版信息和引用格式。",
        "segments": normalize_segments(segments),
    }
    validate_model_result(normalized)
    return normalized


def pick_value(data: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in data and data[key] not in (None, ""):
            return data[key]
    return ""


def normalize_text_field(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "；".join(normalize_text_field(item) for item in value if normalize_text_field(item)).strip()
    if isinstance(value, dict):
        return "；".join(f"{key}：{normalize_text_field(item)}" for key, item in value.items() if normalize_text_field(item)).strip()
    return str(value).strip() if value not in (None, "") else ""


def normalize_status(value: Any) -> str:
    text = normalize_text_field(value).lower()
    if text in {"keep", "core", "use", "usable", "核心可用", "可用", "建议使用"}:
        return "keep"
    if text in {"reject", "exclude", "not_use", "not usable", "不建议使用", "剔除", "不可用"}:
        return "reject"
    return "maybe"


def normalize_segments(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    segments = []
    for index, item in enumerate(value[:8], start=1):
        if isinstance(item, dict):
            segments.append(
                {
                    "label": normalize_text_field(pick_value(item, "label", "title", "page", "section", "位置")) or f"片段 {index}",
                    "score": int(item.get("score") or item.get("评分") or 60),
                    "text": normalize_text_field(pick_value(item, "text", "excerpt", "evidence", "内容")),
                }
            )
        else:
            segments.append({"label": f"片段 {index}", "score": 60, "text": normalize_text_field(item)})
    return segments


def validate_model_result(result: dict[str, Any]) -> None:
    missing = [field for field in ("contentSummary", "selectionReason") if len(result[field]) < 12]
    if missing:
        raise APIError(502, f"DeepSeek 返回的分析不完整，缺少有效字段：{', '.join(missing)}。")
    if len(result["usableScope"]) < 4:
        result["usableScope"] = "未能定位到更具体的章节或页码范围，请结合原文复核。"


def chunk_text(text: str, size: int) -> list[str]:
    return [text[index : index + size] for index in range(0, len(text), size)]


def strip_extension(filename: str) -> str:
    return Path(filename).stem.replace("_", " ")


def main() -> None:
    port = int(os.environ.get("PORT", "4173"))
    host = os.environ.get("HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), LitSieveHandler)
    print(f"LitSieve {BUILD_VERSION} running at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
