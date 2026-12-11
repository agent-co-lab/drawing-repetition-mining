#!/usr/bin/env python3
"""Local server for the drawing repetition-mining app.

Run:  python server/app.py   (or: uvicorn server.app:app --port 8765)
Then open http://127.0.0.1:8765/

Uploaded PDFs are kept in memory per session (nothing is written to
disk). Analysis runs synchronously in a worker thread; a full drawing
set can take minutes.
"""
import asyncio
import io
import os
import sys
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "engine"))

import pymupdf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import adapter

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "web")
SESSIONS = {}          # session id -> {"docs": {file: doc}, "pages": [...]}

app = FastAPI(title="drawing-repetition-mining")


class Assignment(BaseModel):
    id: str
    discipline: str
    kind: str
    floor: str = ""


class AnalyzeRequest(BaseModel):
    session: str
    assignments: list[Assignment]


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    docs = {}
    doc_bytes = {}
    pages = []
    for f in files:
        data = await f.read()
        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise HTTPException(400, f"{f.filename}: PDFとして開けません"
                                     f"でした ({exc})")
        name = f.filename or "uploaded.pdf"
        if name in docs:            # same name twice: keep both
            stem, ext = os.path.splitext(name)
            i = 2
            while f"{stem} ({i}){ext}" in docs:
                i += 1
            name = f"{stem} ({i}){ext}"
        docs[name] = doc
        doc_bytes[name] = data
        for pno in range(1, len(doc) + 1):
            page = doc[pno - 1]
            pages.append({
                "id": f"{len(pages)}",
                "file": name,
                "page": pno,
                "title": adapter.guess_title(doc, pno),
                "width": round(page.rect.width, 1),
                "height": round(page.rect.height, 1),
            })
    if not pages:
        raise HTTPException(400, "ページがありません")
    session = uuid.uuid4().hex
    for p in pages:
        p["thumb_url"] = f"/api/page-image/{session}/{p['id']}?w=320"
    SESSIONS[session] = {"docs": docs, "doc_bytes": doc_bytes,
                         "pages": pages}
    return {"session": session, "pages": pages}


@app.get("/api/page-image/{session}/{page_id}")
def page_image(session: str, page_id: str, w: int = 1800):
    sess = SESSIONS.get(session)
    if sess is None:
        raise HTTPException(404, "セッションが見つかりません"
                                 "（サーバー再起動後は再投入が必要です）")
    page_info = next((p for p in sess["pages"] if p["id"] == page_id),
                     None)
    if page_info is None:
        raise HTTPException(404, "ページが見つかりません")
    doc = sess["docs"][page_info["file"]]
    page = doc[page_info["page"] - 1]
    zoom = max(0.1, min(4.0, w / max(page.rect.width, 1)))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    return Response(pix.tobytes("jpeg", jpg_quality=82),
                    media_type="image/jpeg")


@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest):
    sess = SESSIONS.get(req.session)
    if sess is None:
        raise HTTPException(404, "セッションが見つかりません"
                                 "（サーバー再起動後は再投入が必要です）")
    by_id = {p["id"]: p for p in sess["pages"]}
    pages = []
    for a in req.assignments:
        base = by_id.get(a.id)
        if base is None:
            raise HTTPException(400, f"不明なページID: {a.id}")
        pages.append({**base, "discipline": a.discipline,
                      "kind": a.kind, "floor": a.floor})
    if not pages:
        raise HTTPException(400, "解析対象ページがありません")
    loop = asyncio.get_running_loop()
    results, warnings = await loop.run_in_executor(
        None, adapter.analyze, sess["doc_bytes"], pages)
    for r in results:
        r["image_url"] = f"/api/page-image/{req.session}/{r['id']}?w=2200"
    return {"pages": results, "warnings": warnings}


@app.get("/")
def index():
    return FileResponse(os.path.join(WEB_DIR, "index.html"))


app.mount("/", StaticFiles(directory=WEB_DIR), name="web")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8765"))
    print(f"http://127.0.0.1:{port}/ を開いてください")
    uvicorn.run(app, host="127.0.0.1", port=port)
