"""Classical (non-learned) road extraction directly on the aerial image — mandatory reference of fiche 06.

Pipeline: luminance + CLAHE -> road-likeness = low saturation & mid/high brightness (asphalt/concrete)
combined with a multi-orientation line response (oriented morphological opening, linear structuring
elements at 12 angles: roads are long thin structures, roofs/fields are compact blobs) -> Otsu or fixed
threshold -> closing -> removal of small and compact components (elongation filter).
Parameters are selected on the *validation* split only (scripts/evaluate.py --calibrate-classical).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass
class ClassicalParams:
    clahe_clip: float = 2.0
    sat_max: float = 0.30
    line_len: int = 15
    w_line: float = 0.6
    thr: float = -1.0          # <0 -> Otsu
    min_area: int = 40
    min_elong: float = 2.5

    def as_dict(self):
        return asdict(self)


def _line_kernels(length: int, n: int = 12):
    ks = []
    for i in range(n):
        ang = np.pi * i / n
        k = np.zeros((length, length), np.uint8)
        c = length // 2
        dx, dy = np.cos(ang) * c, np.sin(ang) * c
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
        ks.append(k)
    return ks


def classical_roads(aerial: np.ndarray, p: ClassicalParams = ClassicalParams()) -> np.ndarray:
    hsv = cv2.cvtColor(aerial, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    gray = cv2.cvtColor(aerial, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=p.clahe_clip, tileGridSize=(8, 8)).apply(gray).astype(np.float32) / 255.0
    lowsat = np.clip((p.sat_max - hsv[..., 1]) / max(p.sat_max, 1e-3), 0, 1)
    base = gray * lowsat
    line = np.zeros_like(base)
    for k in _line_kernels(p.line_len):
        # reflect border: OpenCV's default morphology border (+/-FLT_MAX) can leak into float images
        line = np.maximum(line, cv2.morphologyEx(base, cv2.MORPH_OPEN, k, borderType=cv2.BORDER_REFLECT))
    score = np.nan_to_num((1 - p.w_line) * base + p.w_line * np.clip(line, 0, 1), nan=0.0, posinf=1.0, neginf=0.0)
    s8 = np.clip(score * 255, 0, 255).astype(np.uint8)
    if p.thr < 0:
        _, m = cv2.threshold(s8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        m = (score > p.thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        elong = max(w, h) ** 2 / max(a, 1)     # long thin components have large bbox^2 / area
        keep[i] = a >= p.min_area and elong >= p.min_elong
    return keep[lab]
