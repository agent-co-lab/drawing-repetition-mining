#!/usr/bin/env python3
"""Rendered-crop glyph bitmaps for stamp placements."""
import json, math, os, sys
import numpy as np
import pymupdf
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_ROOT = os.path.dirname(HERE)
ZOOM = 4.0
CANON = 32

_cache = {}


def page_pixmap(doc, pno):
    key = (id(doc), pno)
    if key not in _cache:
        page = doc[pno - 1]
        pm = page.get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM), alpha=False)
        img = Image.frombytes("RGB", (pm.width, pm.height), pm.samples)
        _cache[key] = img.convert("L")
    return _cache[key]


def crop_bitmap(doc, pno, bbox):
    """Normalised 32x32 ink bitmap (float32, L2 norm 1) for a page bbox."""
    img = page_pixmap(doc, pno)
    x0, y0, x1, y1 = [v * ZOOM for v in bbox]
    x0i, y0i = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
    x1i, y1i = min(img.width, int(math.ceil(x1))), min(img.height, int(math.ceil(y1)))
    if x1i - x0i < 2 or y1i - y0i < 2:
        return None
    crop = img.crop((x0i, y0i, x1i, y1i))
    ink = 255.0 - np.asarray(crop, dtype=np.float32)
    im = Image.fromarray(ink).resize((CANON, CANON), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32).ravel()
    n = np.linalg.norm(a)
    if n == 0:
        return None
    return a / n


def rotations(bmp):
    m = bmp.reshape(CANON, CANON)
    return [bmp,
            np.rot90(m, 1).ravel(), np.rot90(m, 2).ravel(),
            np.rot90(m, 3).ravel()]






