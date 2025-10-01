import os, re, json, secrets
from typing import Optional, Tuple, List
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, render_template, request, send_from_directory, jsonify
from PIL import Image, ImageDraw, ImageFont, ImageOps
import numpy as np
import cv2
import google.generativeai as genai

# ======= CONFIG =======
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL_NAME = "gemini-2.0-flash"

UPLOAD_DIR, OUTPUT_DIR, FONT_DIR = "uploads", "outputs", "fonts"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FONT_DIR, exist_ok=True)

app = Flask(__name__)

# ======= TỌA ĐỘ VĂN BẢN =======
COORDS = {
    "name": (159, 410),
    "nationality": (192, 433),
    "dob": (176, 460),
    "address": (254, 520),
    "id": (243, 575),
}

PASTE_XY  = (634, 37)         # top-left
PASTE_BOX = (180, 240)        # (W, H)

# Chuẩn hóa thẻ (fallback hình học)
NORMALIZED_W, NORMALIZED_H = 1012, 638

# ======= FONT =======
def pick_font(font_path: Optional[str], size: int = 10):
    cands = []
    if font_path and os.path.exists(font_path): cands.append(font_path)
    cands += [
        os.path.join(FONT_DIR, "TimesNewRoman.ttf"),
        "C:/Windows/Fonts/times.ttf",
        "C:/Windows/Fonts/timesbd.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in cands:
        try: return ImageFont.truetype(p, size=size)
        except: pass
    return ImageFont.load_default()

# ======= GEMINI OCR =======
def gemini_ocr(pil_image: Image.Image) -> dict:
    if not GEMINI_API_KEY: raise RuntimeError("Thiếu GEMINI_API_KEY")
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(MODEL_NAME)
    prompt = ("Bạn là trợ lý OCR cho CCCD Việt Nam. "
              "Chỉ trả JSON: name, nationality, dob, address, id. "
              "dob dạng dd/mm/yyyy. Không giải thích.")
    resp = model.generate_content([prompt, pil_image])
    m = re.search(r"\{.*\}", resp.text or "", re.DOTALL)
    if not m: raise RuntimeError("Gemini không trả JSON hợp lệ")
    d = json.loads(m.group())
    return {k: (d.get(k, "") or "").strip() for k in ["name","nationality","dob","address","id"]}

# ======= FACE DETECTION =======

def _resolve_cascades() -> List[str]:
    base = Path(cv2.data.haarcascades)
    cands = [
        str(base / "haarcascade_frontalface_default.xml"),
        str(base / "haarcascade_frontalface_alt2.xml"),
        "assets/haarcascades/haarcascade_frontalface_default.xml",
        "assets/haarcascades/haarcascade_frontalface_alt2.xml",
    ]
    return [p for p in cands if os.path.exists(p)]
CASCADE_PATHS = _resolve_cascades()

def _run_haar(gray: np.ndarray, cas) -> List[Tuple[int,int,int,int]]:
    out = []
    for sf in (1.05, 1.1, 1.2):
        for mn in (3, 4, 5):
            faces = cas.detectMultiScale(gray, scaleFactor=sf, minNeighbors=mn, minSize=(60,60))
            out += list(map(tuple, faces))
    return out

def _skin_ratio(bgr: np.ndarray) -> float:
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = cv2.split(ycrcb)
    mask = (Cr>=133)&(Cr<=173)&(Cb>=77)&(Cb<=127)&(Y>=60)
    return float(mask.sum()) / float((bgr.size/3) + 1e-6)

def _rotate_pil(pil: Image.Image, angle: float) -> Image.Image:
    return pil.rotate(angle, expand=True, resample=Image.BICUBIC)

def _crop_to_ratio(pil: Image.Image, box: Tuple[int,int,int,int],
                   ratio_h_w: float = 4/3, scale: float = 1.6) -> Image.Image:
    x0,y0,x1,y1 = box
    cx, cy = (x0+x1)/2, (y0+y1)/2
    w, h = (x1-x0)*scale, (y1-y0)*scale
    cur = h/(w+1e-6)
    if cur < ratio_h_w: h = ratio_h_w*w
    else:               w = h/ratio_h_w
    W,H = pil.size
    x0 = int(max(0, cx - w/2)); y0 = int(max(0, cy - h/2))
    x1 = int(min(W, cx + w/2)); y1 = int(min(H, cy + h/2))
    return pil.crop((x0,y0,x1,y1))

def extract_face_haar_robust(pil: Image.Image) -> Optional[Image.Image]:
    if not CASCADE_PATHS: return None
    base = ImageOps.exif_transpose(pil).convert("RGB")
    angles = [0, -12, 12, -8, 8, -5, 5]
    best_img, best_box, best_score = None, None, -1.0

    for ang in angles:
        img = _rotate_pil(base, ang)
        arr = np.array(img)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        gray = cv2.createCLAHE(2.0, (8,8)).apply(gray)
        H, W = gray.shape

        cand: List[Tuple[int,int,int,int]] = []
        for p in CASCADE_PATHS:
            cas = cv2.CascadeClassifier(p)
            if cas.empty(): continue
            cand += _run_haar(gray, cas)
            mid = W//2
            cand += _run_haar(gray[:, :mid], cas)
            cand += [(mid+x, y, w, h) for (x,y,w,h) in _run_haar(gray[:, mid:], cas)]

        if not cand:
            up = cv2.resize(gray, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_LINEAR)
            s = 1.6
            for p in CASCADE_PATHS:
                cas = cv2.CascadeClassifier(p)
                if cas.empty(): continue
                c = _run_haar(up, cas)
                cand += [(int(x/s), int(y/s), int(w/s), int(h/s)) for (x,y,w,h) in c]

        for (x,y,w,h) in cand:
            pad = int(0.22*max(w,h))
            x0 = max(0, x-pad); y0 = max(0, y-pad)
            x1 = min(W, x+w+pad); y1 = min(H, y+h+pad)
            bgr = cv2.cvtColor(arr[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
            score = (w*h) * (0.5 + 0.5*_skin_ratio(bgr))
            if score > best_score:
                best_score, best_img, best_box = score, img, (x0,y0,x1,y1)

    if best_img is None: return None
    return _crop_to_ratio(best_img, best_box, ratio_h_w=4/3, scale=1.6)

# ======= GEOMETRY FALLBACK =======
def _order_pts(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1); d = np.diff(pts, axis=1)
    tl = pts[np.argmin(s)]; br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]; bl = pts[np.argmax(d)]
    return np.array([tl, tr, bl, br], dtype="float32")

def _find_card_corners(bgr: np.ndarray) -> Optional[np.ndarray]:
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    edges = cv2.Canny(gray, 60, 180)
    edges = cv2.dilate(edges, np.ones((3,3), np.uint8), 1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    area = h*w
    for c in cnts[:8]:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02*peri, True)
        if len(approx)==4 and cv2.contourArea(approx) > 0.25*area:
            return approx.reshape(4,2).astype("float32")
    return None

def _warp_to_normalized(bgr: np.ndarray, corners: np.ndarray) -> np.ndarray:
    src = _order_pts(corners)
    dst = np.array([[0,0],[NORMALIZED_W-1,0],[0,NORMALIZED_H-1],[NORMALIZED_W-1,NORMALIZED_H-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(bgr, M, (NORMALIZED_W, NORMALIZED_H))

def extract_portrait_geom(pil: Image.Image) -> Optional[Image.Image]:
    bgr0 = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    corners = _find_card_corners(bgr0)
    bgr = _warp_to_normalized(bgr0, corners) if corners is not None else bgr0
    H, W = bgr.shape[:2]

    best, best_score = None, -1.0
    for xL, xR in [(0, int(0.40 * W))]:  # Chỉ nhận diện mặt trong khu vực góc trái ảnh
        roi = bgr[:, xL:xR]
        h, w = roi.shape[:2]
        for ww in range(int(0.18 * w), int(0.40 * w), max(1, int(0.04 * w))):
            hh = int(ww * 4 / 3)
            if hh >= h: continue
            step = max(8, ww // 6)
            for y in range(int(0.05 * h), int(0.90 * h - hh), step):
                for x in range(int(0.02 * w), int(0.98 * w - ww), step):
                    crop = roi[y:y + hh, x:x + ww]
                    skin = _skin_ratio(crop)
                    score = skin * ww * hh
                    if skin > 0.12 and score > best_score:
                        best_score, best = score, (xL + x, y, ww, hh)

    if best is None: return None
    x, y, w, h = best
    padx, pady = int(0.06 * w), int(0.06 * h)
    x0 = max(0, x - padx); y0 = max(0, y - pady)
    x1 = min(W - 1, x + w + padx); y1 = min(H - 1, y + h + pady)
    rgb = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

# ======= RENDER =======
def paste_face(canvas: Image.Image, face: Optional[Image.Image]) -> Image.Image:
    if face is None: return canvas
    W, H = PASTE_BOX
    frame = Image.new("RGB", (W, H), "white")
    fw, fh = face.size
    s = min(W/float(fw), H/float(fh))
    ns = (max(1, int(fw*s)), max(1, int(fh*s)))
    fr = face.resize(ns, Image.LANCZOS)
    ox, oy = (W-ns[0])//2, (H-ns[1])//2
    frame.paste(fr, (ox, oy))
    out = canvas.copy()
    out.paste(frame, PASTE_XY)
    return out

def draw_texts(canvas: Image.Image, info: dict, font_path: Optional[str]) -> Image.Image:
    font = pick_font(font_path, size=10)
    d = ImageDraw.Draw(canvas)
    d.text(COORDS["name"], info.get("name",""), font=font, fill=(0,0,0))
    d.text(COORDS["nationality"], info.get("nationality",""), font=font, fill=(0,0,0))
    d.text(COORDS["dob"], info.get("dob",""), font=font, fill=(0,0,0))
    d.text(COORDS["address"], info.get("address",""), font=font, fill=(0,0,0))
    d.text(COORDS["id"], info.get("id",""), font=font, fill=(0,0,0))
    return canvas

# ======= ROUTES =======
@app.get("/")
def index():
    return render_template("index.html")

@app.post("/process")
def process():
    try:
        cccd = request.files.get("cccd")
        contract = request.files.get("contract")
        font_file = request.files.get("font")
        if not cccd or not contract:
            return jsonify({"ok": False, "error": "Thiếu file CCCD hoặc Hợp đồng"}), 400

        uid = secrets.token_hex(8)
        cccd_path = os.path.join(UPLOAD_DIR, f"{uid}_cccd.jpg")
        contract_path = os.path.join(UPLOAD_DIR, f"{uid}_contract.jpg")
        cccd.save(cccd_path); contract.save(contract_path)

        font_path = None
        if font_file and font_file.filename:
            font_path = os.path.join(UPLOAD_DIR, f"{uid}_font.ttf")
            font_file.save(font_path)

        cccd_img = Image.open(cccd_path).convert("RGB")
        contract_img = Image.open(contract_path).convert("RGB")

        info = gemini_ocr(cccd_img)

        # 1) Haar nhiều góc
        face = extract_face_haar_robust(cccd_img)
        # 2) Hình học
        if face is None:
            face = extract_portrait_geom(cccd_img)
        # 3) Khung cố định theo tỉ lệ (trái/phải)
        if face is None:
            face = extract_portrait_fallback(cccd_img)

        result = draw_texts(contract_img.copy(), info, font_path)
        result = paste_face(result, face)

        out_name = f"hopdong_{uid}.jpg"
        out_path = os.path.join(OUTPUT_DIR, out_name)
        result.save(out_path, "JPEG", quality=95)

        return jsonify({"ok": True, "download": f"/download/{out_name}", "info": info})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.get("/download/<fname>")
def download(fname):
    return send_from_directory(OUTPUT_DIR, fname, as_attachment=True)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=True)
