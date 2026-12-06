import sys
import gradio as gr
import cv2
import numpy as np
import tempfile
import os
from datetime import datetime
import pytesseract
import img2pdf
from gtts import gTTS
from skimage.metrics import structural_similarity as ssim
from pyzbar.pyzbar import decode
from pypdf import PdfReader, PdfWriter
import pymupdf
from google import genai
from google.genai import types
import time
from pdf2docx import Converter
from pptx import Presentation
from pptx.util import Inches
import qrcode
# ===== 50 extra tools (built in) =====
import gradio as gr
import os, re, io, json, uuid, time, math, random, string, secrets, hashlib, base64
import colorsys, difflib, csv, zipfile, tempfile, textwrap
from datetime import datetime, timezone
import numpy as np
import cv2
import pymupdf
from PIL import Image, ImageOps, ImageFilter, ImageEnhance, ImageDraw, ImageFont
from PIL.ExifTags import TAGS
from pypdf import PdfReader, PdfWriter

# ---------------------------------------------------------------- helpers
def _p(f): return f if isinstance(f, str) else f.name
def _out(ext): return os.path.join(tempfile.gettempdir(), f"sd_{uuid.uuid4().hex[:8]}.{ext}")
def _need(x, msg="Upload a file first."):
    if x is None or (isinstance(x, (list, str)) and len(x) == 0): raise gr.Error(msg)
    return x
def _save(w):
    o = _out("pdf")
    with open(o, "wb") as fh: w.write(fh)
    return o
def _pages(s, n):
    out = []
    try:
        for part in re.split(r"[,\s]+", str(s).strip()):
            if not part: continue
            if "-" in part:
                a, b = part.split("-", 1); out += list(range(int(a), int(b) + 1))
            else: out.append(int(part))
    except ValueError: raise gr.Error("Write pages like 1,3-5")
    if not out or any(p < 1 or p > n for p in out):
        raise gr.Error(f"Pages must be between 1 and {n}. Example: 1,3-5")
    return [p - 1 for p in out]
def _gemini(prompt, key):
    if not key or not key.strip(): raise gr.Error("Paste your Gemini API key.")
    from google import genai
    c = genai.Client(api_key=key.strip()); last = None
    for m in ("gemini-3.5-flash-lite", "gemini-3.8-flash"):
        try: return c.models.generate_content(model=m, contents=prompt).text
        except Exception as e: last = e; time.sleep(1)
    raise gr.Error(f"AI request failed: {last}")

# ---------------------------------------------------------------- IMAGE (15)
def img_resize(im, w, h, keep):
    _need(im); w, h = int(w), int(h)
    return ImageOps.contain(im, (w, h)) if keep else im.resize((w, h))
def img_crop(im, l, t, r, b):
    _need(im); l, t, r, b = map(int, (l, t, r, b))
    if r <= l or b <= t: raise gr.Error("Right must be greater than left, bottom greater than top.")
    return im.crop((l, t, r, b))
def img_compress(im, q):
    _need(im); o = _out("jpg"); im.convert("RGB").save(o, "JPEG", quality=int(q), optimize=True); return o
def img_convert(im, fmt):
    _need(im); o = _out(fmt.lower().replace("jpeg", "jpg"))
    im.convert("RGB" if fmt in ("JPEG", "BMP") else im.mode if im.mode != "P" else "RGBA").save(o, fmt); return o
def img_tone(im, b, c):
    _need(im); return ImageEnhance.Contrast(ImageEnhance.Brightness(im.convert("RGB")).enhance(b)).enhance(c)
def img_rotate(im, a):
    _need(im); return im.convert("RGB").rotate(float(a), expand=True, fillcolor=(255, 255, 255))
def img_rembg(im):
    _need(im)
    try: from rembg import remove
    except ImportError: raise gr.Error("Install it first: pip install rembg onnxruntime")
    return remove(im)
def img_wm(im, text, pos, alpha):
    _need(im); _need(text, "Enter watermark text.")
    base = im.convert("RGBA"); layer = Image.new("RGBA", base.size, (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
    size = max(16, base.width // 18)
    try: font = ImageFont.load_default(size=size)
    except TypeError: font = ImageFont.load_default()
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=font); tw, th = x1 - x0, y1 - y0; m = 20
    xy = {"Bottom right": (base.width - tw - m, base.height - th - m), "Top left": (m, m),
          "Center": ((base.width - tw) // 2, (base.height - th) // 2)}[pos]
    d.text(xy, text, font=font, fill=(255, 255, 255, int(alpha)), stroke_width=2, stroke_fill=(0, 0, 0, int(alpha)))
    return Image.alpha_composite(base, layer).convert("RGB")
def img_border(im, size, color):
    _need(im)
    try: return ImageOps.expand(im.convert("RGB"), border=int(size), fill=color.strip() or "#000000")
    except ValueError: raise gr.Error("Use a color like #14213D or red.")
def img_sketch(im):
    g = cv2.cvtColor(np.array(_need(im).convert("RGB")), cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(255 - g, (21, 21), 0)
    return Image.fromarray(cv2.divide(g, 255 - blur, scale=256))
def img_filter(im, mode, s):
    _need(im); im = im.convert("RGB")
    if mode == "Blur": return im.filter(ImageFilter.GaussianBlur(s))
    if mode == "Sharpen": return im.filter(ImageFilter.UnsharpMask(radius=2, percent=int(100 + s * 40)))
    return Image.fromarray(cv2.fastNlMeansDenoisingColored(np.array(im), None, s, s, 7, 21))
def img_palette(im, k):
    _need(im); k = int(k); q = im.convert("RGB").resize((150, 150)).quantize(colors=k); pal = q.getpalette()
    cols = [tuple(pal[i * 3:i * 3 + 3]) for _, i in sorted(q.getcolors(), reverse=True)]
    sw = Image.new("RGB", (100 * len(cols), 100))
    for j, c in enumerate(cols): sw.paste(c, (j * 100, 0, j * 100 + 100, 100))
    return sw, "\n".join("#%02X%02X%02X" % c for c in cols)
def img_exif(im):
    _need(im); ex = im.getexif()
    info = "\n".join(f"{TAGS.get(k, k)}: {v}" for k, v in ex.items()) or "No EXIF data found."
    return info, Image.fromarray(np.array(im.convert("RGB")))
def img_b64(im):
    _need(im); b = io.BytesIO(); im.save(b, "PNG"); return base64.b64encode(b.getvalue()).decode()
def img_collage(files, cols):
    _need(files, "Upload at least 2 images."); cols = int(cols)
    ims = [ImageOps.fit(Image.open(_p(f)).convert("RGB"), (400, 400)) for f in files]
    rows = math.ceil(len(ims) / cols); sheet = Image.new("RGB", (400 * cols, 400 * rows), "white")
    for i, im in enumerate(ims): sheet.paste(im, ((i % cols) * 400, (i // cols) * 400))
    return sheet

# ---------------------------------------------------------------- PDF (13)
def pdf_text(f):
    doc = pymupdf.open(_p(_need(f))); t = "\n\n".join(p.get_text() for p in doc)
    return t.strip() or "No selectable text found. Try OCR & Speech on a scan instead."
def pdf_images(f):
    doc = pymupdf.open(_p(_need(f))); o = _out("zip"); n = 0
    with zipfile.ZipFile(o, "w") as z:
        for pi, pg in enumerate(doc):
            for ii, im in enumerate(pg.get_images(full=True)):
                d = doc.extract_image(im[0]); z.writestr(f"p{pi+1}_{ii+1}.{d['ext']}", d["image"]); n += 1
    if not n: raise gr.Error("No embedded images found in this PDF.")
    return o
def pdf_delete(f, pages):
    r = PdfReader(_p(_need(f))); drop = set(_pages(pages, len(r.pages))); w = PdfWriter()
    for i, pg in enumerate(r.pages):
        if i not in drop: w.add_page(pg)
    if not len(w.pages): raise gr.Error("You can't delete every page.")
    return _save(w)
def pdf_reorder(f, order):
    r = PdfReader(_p(_need(f))); w = PdfWriter()
    for i in _pages(order, len(r.pages)): w.add_page(r.pages[i])
    return _save(w)
def pdf_reverse(f):
    r = PdfReader(_p(_need(f))); w = PdfWriter()
    for pg in reversed(r.pages): w.add_page(pg)
    return _save(w)
def pdf_numbers(f):
    doc = pymupdf.open(_p(_need(f)))
    for i, pg in enumerate(doc):
        pg.insert_text((pg.rect.width / 2 - 6, pg.rect.height - 20), str(i + 1), fontsize=11)
    o = _out("pdf"); doc.save(o); return o
def pdf_to_images(f, dpi):
    doc = pymupdf.open(_p(_need(f))); o = _out("zip")
    with zipfile.ZipFile(o, "w") as z:
        for i, pg in enumerate(doc): z.writestr(f"page_{i+1}.png", pg.get_pixmap(dpi=int(dpi)).tobytes("png"))
    return o
def pdf_unlock(f, pw):
    r = PdfReader(_p(_need(f)))
    if r.is_encrypted and not r.decrypt(pw or ""): raise gr.Error("Wrong password.")
    w = PdfWriter()
    for pg in r.pages: w.add_page(pg)
    return _save(w)
def pdf_meta(f, title, author, subject):
    r = PdfReader(_p(_need(f))); w = PdfWriter()
    for pg in r.pages: w.add_page(pg)
    m = {k: v for k, v in {"/Title": title, "/Author": author, "/Subject": subject}.items() if v and v.strip()}
    if m: w.add_metadata(m)
    return _save(w)
def pdf_crop(f, l, t, r_, b):
    doc = pymupdf.open(_p(_need(f)))
    for pg in doc:
        r = pg.rect; pg.set_cropbox(pymupdf.Rect(r.x0 + l, r.y0 + t, r.x1 - r_, r.y1 - b))
    o = _out("pdf"); doc.save(o); return o
def pdf_sign(f, sig, page, x, y, width):
    doc = pymupdf.open(_p(_need(f))); _need(sig, "Upload a signature image.")
    i = int(page) - 1
    if i < 0 or i >= len(doc): raise gr.Error(f"Page must be between 1 and {len(doc)}.")
    w0, h0 = Image.open(sig).size; rect = pymupdf.Rect(x, y, x + width, y + width * h0 / w0)
    doc[i].insert_image(rect, filename=sig); o = _out("pdf"); doc.save(o); return o
def pdf_tables(f):
    doc = pymupdf.open(_p(_need(f))); buf = io.StringIO(); wr = csv.writer(buf); n = 0
    for pi, pg in enumerate(doc):
        for t in pg.find_tables().tables:
            n += 1; wr.writerow([f"Table {n} (page {pi+1})"]); wr.writerows(t.extract()); wr.writerow([])
    return buf.getvalue() if n else "No tables found."
def pdf_compare(a, b):
    ta = [l for p in pymupdf.open(_p(_need(a))) for l in p.get_text().splitlines()]
    tb = [l for p in pymupdf.open(_p(_need(b))) for l in p.get_text().splitlines()]
    d = "\n".join(difflib.unified_diff(ta, tb, "PDF 1", "PDF 2", lineterm=""))
    return d or "No text differences."

# ---------------------------------------------------------------- TEXT (12)
def t_count(t):
    _need(t, "Enter some text.")
    w = len(t.split()); s = len(re.findall(r"[.!?]+", t)) or 1; p = len([x for x in t.split("\n\n") if x.strip()])
    ns = len("".join(t.split()))
    return f"Words: {w}\nCharacters: {len(t)}\nCharacters (no spaces): {ns}\nSentences: {s}\nParagraphs: {p}\nReading time: {max(1, round(w / 230))} min"
def t_case(t, mode):
    _need(t, "Enter some text."); w = re.findall(r"[A-Za-z0-9]+", t)
    return {"UPPERCASE": lambda: t.upper(), "lowercase": lambda: t.lower(), "Title Case": lambda: t.title(),
            "Sentence case": lambda: re.sub(r"(^\s*|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t.lower()),
            "snake_case": lambda: "_".join(x.lower() for x in w), "kebab-case": lambda: "-".join(x.lower() for x in w),
            "camelCase": lambda: (w[0].lower() + "".join(x.capitalize() for x in w[1:])) if w else ""}[mode]()
def t_dedupe(t, ic):
    _need(t, "Enter some text."); seen, out = set(), []
    for l in t.splitlines():
        k = l.lower() if ic else l
        if k not in seen: seen.add(k); out.append(l)
    return "\n".join(out)
def t_sort(t, mode):
    L = _need(t, "Enter some text.").splitlines()
    if mode == "A to Z": L.sort(key=str.lower)
    elif mode == "Z to A": L.sort(key=str.lower, reverse=True)
    elif mode == "Shortest first": L.sort(key=len)
    elif mode == "Reverse order": L.reverse()
    else: random.shuffle(L)
    return "\n".join(L)
def t_diff(a, b):
    d = "\n".join(difflib.unified_diff(a.splitlines(), b.splitlines(), "Text 1", "Text 2", lineterm=""))
    return d or "The texts are identical."
def t_regex(t, pat, rep, ic):
    _need(t, "Enter some text."); _need(pat, "Enter a pattern.")
    try: return re.sub(pat, rep, t, flags=re.I if ic else 0)
    except re.error as e: raise gr.Error(f"Invalid pattern: {e}")
def t_pdf(t):
    _need(t, "Enter some text."); lines = []
    for l in t.splitlines(): lines += textwrap.wrap(l, 90) or [""]
    doc = pymupdf.open()
    for i in range(0, len(lines), 55):
        pg = doc.new_page(); pg.insert_text((54, 60), "\n".join(lines[i:i + 55]), fontsize=11)
    o = _out("pdf"); doc.save(o); return o
def t_md(t):
    _need(t, "Enter some Markdown."); import markdown
    h = markdown.markdown(t, extensions=["tables", "fenced_code"]); return h, h
def t_read(t):
    _need(t, "Enter some text."); import textstat
    return (f"Reading ease: {textstat.flesch_reading_ease(t)} (higher is easier)\n"
            f"US grade level: {textstat.flesch_kincaid_grade(t)}\nWords: {textstat.lexicon_count(t)}")
def t_lang(t):
    _need(t, "Enter some text."); from langdetect import detect_langs
    return "\n".join(f"{l.lang}: {l.prob:.0%}" for l in detect_langs(t))
def t_sum(t, size, key):
    _need(t, "Enter some text.")
    return _gemini(f"Summarize the text below in {size}. Use plain language.\n\n{t}", key)
def t_trans(t, lang, key):
    _need(t, "Enter some text.")
    return _gemini(f"Translate the text below into {lang}. Return only the translation.\n\n{t}", key)

# ---------------------------------------------------------------- UTILITY (10)
def u_hash(t):
    _need(t, "Enter some text."); b = t.encode()
    return "\n".join(f"{n.upper()}: {hashlib.new(n, b).hexdigest()}" for n in ("md5", "sha1", "sha256", "sha512"))
def u_b64(t, mode):
    _need(t, "Enter some text.")
    try: return base64.b64encode(t.encode()).decode() if mode == "Encode" else base64.b64decode(t.encode()).decode()
    except Exception: raise gr.Error("That is not valid Base64 text.")
def u_json(t, mode):
    _need(t, "Paste some JSON.")
    try: d = json.loads(t)
    except json.JSONDecodeError as e: return f"Invalid JSON: {e}"
    return {"Pretty": lambda: json.dumps(d, indent=2, ensure_ascii=False),
            "Minify": lambda: json.dumps(d, separators=(",", ":"), ensure_ascii=False), "Validate": lambda: "Valid JSON."}[mode]()
def u_pw(n, sym, num):
    n = int(n); pool = string.ascii_letters + (string.digits if num else "") + ("!@#$%^&*-_=+?" if sym else "")
    return "".join(secrets.choice(pool) for _ in range(n))
_UNITS = {"Length": {"mm": .001, "cm": .01, "m": 1, "km": 1000, "in": .0254, "ft": .3048, "yd": .9144, "mi": 1609.344},
          "Weight": {"g": .001, "kg": 1, "lb": .45359237, "oz": .028349523},
          "Data": {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3, "TB": 1024 ** 4},
          "Temperature": {"C": 0, "F": 0, "K": 0}}
def u_unit(v, a, b):
    for cat, u in _UNITS.items():
        if a in u and b in u:
            if cat == "Temperature":
                c = v if a == "C" else (v - 32) * 5 / 9 if a == "F" else v - 273.15
                r = c if b == "C" else c * 9 / 5 + 32 if b == "F" else c + 273.15
            else: r = v * u[a] / u[b]
            return f"{v:g} {a} = {r:,.6g} {b}"
    raise gr.Error("Pick two units of the same kind, such as km and mi.")
def u_color(t):
    s = _need(t, "Enter a color like #14213D or 20,33,61.").strip().lstrip("#")
    try:
        if "," in s: r, g, b = [int(x) for x in s.split(",")]
        else:
            s = "".join(c * 2 for c in s) if len(s) == 3 else s; r, g, b = int(s[:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError: raise gr.Error("Use #RRGGBB, #RGB or r,g,b.")
    h, l, sa = colorsys.rgb_to_hls(r / 255, g / 255, b / 255); h2, s2, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    return (f"HEX: #{r:02X}{g:02X}{b:02X}\nRGB: {r}, {g}, {b}\nHSL: {h*360:.0f}, {sa*100:.0f}%, {l*100:.0f}%\n"
            f"HSV: {h2*360:.0f}, {s2*100:.0f}%, {v*100:.0f}%")
def u_uuid(n, ver):
    return "\n".join(str(uuid.uuid4() if ver == "v4 (random)" else uuid.uuid1()) for _ in range(int(n)))
_LOREM = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore et dolore magna "
          "aliqua enim ad minim veniam quis nostrud exercitation ullamco laboris nisi aliquip ex ea commodo consequat duis aute "
          "irure in reprehenderit voluptate velit esse cillum fugiat nulla pariatur").split()
def u_lorem(n):
    return "\n\n".join(" ".join(" ".join(random.choices(_LOREM, k=random.randint(8, 14))).capitalize() + "."
                       for _ in range(random.randint(3, 5))) for _ in range(int(n)))
def u_barcode(t):
    _need(t, "Enter text or numbers."); import barcode
    from barcode.writer import ImageWriter
    base = os.path.join(tempfile.gettempdir(), "bc_" + uuid.uuid4().hex[:8])
    try: return barcode.get_barcode_class("code128")(t, writer=ImageWriter()).save(base)
    except Exception: raise gr.Error("Code 128 supports plain English letters, numbers and symbols only.")
def u_time(t):
    t = (t or "").strip()
    if not t or t.lower() == "now": t = str(int(time.time()))
    try:
        if re.fullmatch(r"-?\d+(\.\d+)?", t):
            v = float(t); v = v / 1000 if abs(v) > 1e11 else v
            d = datetime.fromtimestamp(v, timezone.utc)
        else: d = datetime.fromisoformat(t).replace(tzinfo=timezone.utc)
    except (ValueError, OverflowError, OSError): raise gr.Error("Enter a Unix timestamp or a date like 2026-12-07 10:30:00.")
    return f"Unix: {int(d.timestamp())}\nUTC: {d:%Y-%m-%d %H:%M:%S}\nLocal: {d.astimezone():%Y-%m-%d %H:%M:%S %Z}"

# ---------------------------------------------------------------- UI builder
IMG = lambda: gr.Image(type="pil", label="Upload image")
OIMG = lambda: gr.Image(type="pil", label="Result")
PDF = lambda: gr.File(label="Upload PDF", file_types=[".pdf"])
PDF2 = lambda: gr.File(label="Second PDF", file_types=[".pdf"])
OFILE = lambda: gr.File(label="Download")
T = lambda label, lines=8, **k: (lambda: gr.Textbox(label=label, lines=lines, **k))
N = lambda label, v: (lambda: gr.Number(label=label, value=v))
S = lambda label, a, b, v, st=1: (lambda: gr.Slider(a, b, value=v, step=st, label=label))
D = lambda label, ch, v=None: (lambda: gr.Dropdown(ch, value=v or ch[0], label=label))
C = lambda label, v=False: (lambda: gr.Checkbox(label=label, value=v))
KEY = lambda: gr.Textbox(label="Gemini API key", type="password", placeholder="Paste your AIza... key")

_ALLU = [u for g in _UNITS.values() for u in g]
GROUPS = {
 "Image Studio": [
  ("Resize", "Set a new width and height in pixels.", img_resize, [IMG, N("Width", 800), N("Height", 600), C("Keep proportions", True)], [OIMG], "Resize image"),
  ("Crop", "Keep only the rectangle between these pixel positions.", img_crop, [IMG, N("Left", 0), N("Top", 0), N("Right", 400), N("Bottom", 400)], [OIMG], "Crop image"),
  ("Compress", "Make the file smaller as a JPEG. Lower quality means a smaller file.", img_compress, [IMG, S("Quality", 10, 95, 60)], [OFILE], "Compress image"),
  ("Convert Format", "Save the image as PNG, JPEG, WEBP, BMP, TIFF or GIF.", img_convert, [IMG, D("Format", ["PNG", "JPEG", "WEBP", "BMP", "TIFF", "GIF"])], [OFILE], "Convert image"),
  ("Brightness and Contrast", "1.0 keeps the original. Go above to increase, below to decrease.", img_tone, [IMG, S("Brightness", .2, 2, 1, .05), S("Contrast", .2, 2, 1, .05)], [OIMG], "Adjust image"),
  ("Rotate Any Angle", "Positive angles turn the image counter-clockwise.", img_rotate, [IMG, S("Angle", -180, 180, 15)], [OIMG], "Rotate image"),
  ("Remove Background", "Cut out the subject. Needs the optional rembg package.", img_rembg, [IMG], [OIMG], "Remove background"),
  ("Text Watermark", "Stamp your text on the image.", img_wm, [IMG, T("Watermark text", 1), D("Position", ["Bottom right", "Top left", "Center"]), S("Opacity", 40, 255, 180)], [OIMG], "Add watermark"),
  ("Add Border", "Add a colored frame around the image.", img_border, [IMG, N("Border width (px)", 30), T("Color", 1, value="#14213D")], [OIMG], "Add border"),
  ("Photo to Sketch", "Turn a photo into a pencil drawing.", img_sketch, [IMG], [OIMG], "Make sketch"),
  ("Blur, Sharpen, Denoise", "Strength is the filter amount. Denoise works best around 5 to 10.", img_filter, [IMG, D("Effect", ["Blur", "Sharpen", "Denoise"]), S("Strength", 1, 20, 5)], [OIMG], "Apply effect"),
  ("Color Palette", "Find the main colors in an image.", img_palette, [IMG, S("Number of colors", 2, 10, 5)], [OIMG, T("Hex codes", 6)], "Extract palette"),
  ("EXIF Viewer and Cleaner", "See hidden photo data such as camera and date, and get a copy without it.", img_exif, [IMG], [T("EXIF data", 10), OIMG], "Read and clean"),
  ("Image to Base64", "Get the image as Base64 text for web pages or APIs.", img_b64, [IMG], [T("Base64", 10)], "Convert to Base64"),
  ("Collage", "Arrange several images in a grid.", img_collage, [lambda: gr.File(label="Upload images", file_count="multiple", file_types=["image"]), S("Columns", 1, 6, 3)], [OIMG], "Make collage"),
 ],
 "PDF Plus": [
  ("Extract Text", "Copy all selectable text out of a PDF.", pdf_text, [PDF], [T("Text", 14)], "Extract text"),
  ("Extract Images", "Download every embedded image as a ZIP.", pdf_images, [PDF], [OFILE], "Extract images"),
  ("Delete Pages", "Write the pages to remove, like 2,4-6.", pdf_delete, [PDF, T("Pages to delete", 1, value="1")], [OFILE], "Delete pages"),
  ("Reorder Pages", "Write the new order, like 3,1,2. Leave out a page to drop it.", pdf_reorder, [PDF, T("New order", 1, value="2,1")], [OFILE], "Reorder pages"),
  ("Reverse Pages", "Flip the page order, last page first.", pdf_reverse, [PDF], [OFILE], "Reverse pages"),
  ("Add Page Numbers", "Number every page at the bottom center.", pdf_numbers, [PDF], [OFILE], "Add numbers"),
  ("PDF to Images", "Save each page as a PNG inside a ZIP.", pdf_to_images, [PDF, S("Quality (DPI)", 72, 300, 150, 10)], [OFILE], "Convert to images"),
  ("Unlock PDF", "Remove the password from a PDF you have the password for.", pdf_unlock, [PDF, T("Password", 1, type="password")], [OFILE], "Unlock PDF"),
  ("Edit Metadata", "Set the title, author and subject. Blank fields stay unchanged.", pdf_meta, [PDF, T("Title", 1), T("Author", 1), T("Subject", 1)], [OFILE], "Save metadata"),
  ("Crop Margins", "Trim points off each edge (72 points = 1 inch).", pdf_crop, [PDF, N("Left", 20), N("Top", 20), N("Right", 20), N("Bottom", 20)], [OFILE], "Crop margins"),
  ("Add Signature", "Place a signature image on a page. Position is in points from the top left.", pdf_sign, [PDF, lambda: gr.Image(type="filepath", label="Signature image"), N("Page", 1), N("X", 400), N("Y", 700), N("Width", 120)], [OFILE], "Add signature"),
  ("Extract Tables", "Pull tables out as CSV text.", pdf_tables, [PDF], [T("CSV", 14)], "Extract tables"),
  ("Compare PDFs", "Show which lines of text differ between two PDFs.", pdf_compare, [PDF, PDF2], [T("Differences", 14)], "Compare PDFs"),
 ],
 "Text Tools": [
  ("Word Counter", "Count words, characters, sentences and reading time.", t_count, [T("Your text", 10)], [T("Result", 8)], "Count"),
  ("Case Converter", "Change the capitalization style.", t_case, [T("Your text", 6), D("Style", ["UPPERCASE", "lowercase", "Title Case", "Sentence case", "snake_case", "kebab-case", "camelCase"])], [T("Result", 6)], "Convert"),
  ("Remove Duplicate Lines", "Keep the first copy of each line.", t_dedupe, [T("Your text", 8), C("Ignore capitals", True)], [T("Result", 8)], "Remove duplicates"),
  ("Sort Lines", "Reorder lines of text.", t_sort, [T("Your text", 8), D("Order", ["A to Z", "Z to A", "Shortest first", "Reverse order", "Shuffle"])], [T("Result", 8)], "Sort"),
  ("Text Diff", "Compare two texts line by line.", t_diff, [T("Original", 8), T("Changed", 8)], [T("Differences", 12)], "Compare"),
  ("Find and Replace (Regex)", "Use plain text or a regular expression.", t_regex, [T("Your text", 8), T("Find", 1), T("Replace with", 1), C("Ignore capitals")], [T("Result", 8)], "Replace"),
  ("Text to PDF", "Turn plain text into a PDF.", t_pdf, [T("Your text", 10)], [OFILE], "Create PDF"),
  ("Markdown to HTML", "Convert Markdown and see the preview.", t_md, [T("Markdown", 10)], [lambda: gr.HTML(label="Preview"), T("HTML code", 8)], "Convert"),
  ("Readability Score", "Check how easy your English text is to read.", t_read, [T("Your text", 10)], [T("Score", 4)], "Score text"),
  ("Language Detector", "Find out which language a text is written in.", t_lang, [T("Your text", 6)], [T("Likely languages", 4)], "Detect language"),
  ("AI Summarizer", "Shorten a long text with Gemini.", t_sum, [T("Your text", 10), D("Length", ["3 sentences", "one paragraph", "5 bullet points"]), KEY], [T("Summary", 10)], "Summarize"),
  ("AI Translator", "Translate text with Gemini.", t_trans, [T("Your text", 8), T("Translate into", 1, value="Hindi"), KEY], [T("Translation", 8)], "Translate"),
 ],
 "Utilities": [
  ("Hash Generator", "Get MD5, SHA-1, SHA-256 and SHA-512 hashes.", u_hash, [T("Text", 4)], [T("Hashes", 6)], "Generate hashes"),
  ("Base64", "Encode text to Base64 or decode it back.", u_b64, [T("Text", 5), D("Action", ["Encode", "Decode"])], [T("Result", 5)], "Run"),
  ("JSON Formatter", "Pretty print, minify or validate JSON.", u_json, [T("JSON", 8), D("Action", ["Pretty", "Minify", "Validate"])], [T("Result", 8)], "Run"),
  ("Password Generator", "Create a random password on your computer.", u_pw, [S("Length", 8, 64, 16), C("Include symbols", True), C("Include numbers", True)], [T("Password", 1)], "Generate password"),
  ("Unit Converter", "Length, weight, data size and temperature.", u_unit, [N("Value", 1), D("From", _ALLU, "km"), D("To", _ALLU, "mi")], [T("Result", 2)], "Convert"),
  ("Color Converter", "Enter #RRGGBB, #RGB or r,g,b.", u_color, [T("Color", 1, value="#14213D")], [T("Formats", 5)], "Convert color"),
  ("UUID Generator", "Create unique IDs.", u_uuid, [S("How many", 1, 50, 5), D("Version", ["v4 (random)", "v1 (time based)"])], [T("UUIDs", 8)], "Generate UUIDs"),
  ("Lorem Ipsum", "Create placeholder text.", u_lorem, [S("Paragraphs", 1, 10, 3)], [T("Text", 10)], "Generate text"),
  ("Barcode Generator", "Make a Code 128 barcode.", u_barcode, [T("Text or numbers", 1, value="SMARTDOC-001")], [lambda: gr.Image(type="filepath", label="Barcode")], "Generate barcode"),
  ("Timestamp Converter", "Enter a Unix timestamp, an ISO date, or the word now.", u_time, [T("Timestamp or date", 1, value="now")], [T("Result", 3)], "Convert"),
 ],
}

def build_extra_tabs():
    """Call inside `with gr.Tabs():` to add the four tool groups as top-level tabs."""
    for group, tools in GROUPS.items():
        with gr.Tab(group):
            with gr.Tabs():
                for name, desc, fn, ins, outs, label in tools:
                    with gr.Tab(name):
                        gr.Markdown(desc)
                        with gr.Row():
                            with gr.Column():
                                comps = [f() for f in ins]
                                btn = gr.Button(label, elem_classes="scan-btn")
                            with gr.Column():
                                oc = [f() for f in outs]
                        btn.click(fn, comps, oc if len(oc) > 1 else oc[0])

# ===== end extra tools =====

# --- Fix for Windows Terminal ---
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

# --- Configuration ---
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
os.makedirs("/tmp", exist_ok=True)
if os.name == 'nt': os.makedirs(r"C:\tmp", exist_ok=True)

# --- Core Helpers ---
def check_quality(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()
    bright = np.mean(gray)
    msg = []
    if blur < 50: msg.append("Warning: Blurry image.")
    if bright < 60: msg.append("Warning: Too dark.")
    return "\n".join(msg) if msg else "Quality is perfect!"

def apply_filter(img, filter_type):
    if filter_type == "Original": return img
    if filter_type == "Grayscale": return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    if filter_type == "Vintage":
        sepia_matrix = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]])
        return np.clip(cv2.transform(img, sepia_matrix), 0, 255).astype(np.uint8)
    if filter_type == "Blueprint":
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        blue_img = np.zeros_like(img)
        blue_img[:] = (30, 50, 150)
        blue_img[thresh == 0] = (255, 255, 255)
        return cv2.cvtColor(blue_img, cv2.COLOR_BGR2RGB)
    return img

# --- SELF-CONTAINED SCANNER ---
def process_scan(img, mode, progress=gr.Progress()):
    if img is None: raise gr.Error("Please upload an image first.")
    q_msg = check_quality(img)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    progress(0.3, desc="Processing image...")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    if mode == "bw":
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 15)
        result = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
    elif mode == "color":
        result = cv2.detailEnhance(bgr, sigma_s=10, sigma_r=0.15)
    else: # magic
        gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

    progress(1.0, desc="Done!")
    return img, cv2.cvtColor(result, cv2.COLOR_BGR2RGB), q_msg

def generate_pdf(img):
    if img is None: raise gr.Error("Scan an image first.")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    img_p = f"/tmp/scan_{ts}.jpg"; pdf_p = f"/tmp/scan_{ts}.pdf"
    cv2.imwrite(img_p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    with open(pdf_p, "wb") as f: f.write(img2pdf.convert(img_p))
    os.remove(img_p)
    return pdf_p

def do_ocr_and_speech(img):
    if img is None: raise gr.Error("Upload an image.")
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    try:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
        text = pytesseract.image_to_string(thresh)
        if not text.strip(): return "No text found.", None
        audio_p = os.path.join(tempfile.gettempdir(), f"audio_{datetime.now().strftime('%H%M%S')}.mp3")
        gTTS(text=text, lang='en').save(audio_p)
        return text, audio_p
    except Exception as e:
        return f"Error: {str(e)}", None

def ai_autopilot(img, question, api_key):
    if img is None: raise gr.Error("Upload an image.")
    if not api_key.strip(): raise gr.Error("Please paste your Gemini API Key.")
    try:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        tmp = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False); tmp.close()
        cv2.imwrite(tmp.name, bgr)
        client = genai.Client(api_key=api_key.strip())
        with open(tmp.name, "rb") as f:
            image_bytes = f.read()
        prompt = f"Look at the image, determine the document type, extract key data. Question: {question}"
        models_to_try = ['gemini-3.5-flash-lite', 'gemini-3.8-flash']
        last_error = None
        for model_name in models_to_try:
            try:
                response = client.models.generate_content(model=model_name, contents=[types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg'), prompt])
                os.unlink(tmp.name)
                return response.text
            except Exception as e:
                last_error = e
                time.sleep(1)
        os.unlink(tmp.name)
        return f"Error: All models are currently busy. ({str(last_error)})"
    except Exception as e:
        return f"Error: {str(e)}"

def extract_sig(img):
    if img is None: raise gr.Error("Upload an image.")
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
    sig = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    return cv2.bitwise_not(sig)

def compare_docs(img1, img2):
    if img1 is None or img2 is None: raise gr.Error("Upload both images.")
    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY); gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
    score, diff = ssim(gray1, gray2, full=True)
    diff = (diff * 255).astype("uint8")
    thresh = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = img1.copy()
    for c in contours:
        if cv2.contourArea(c) > 50:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(result, (x, y), (x + w, y + h), (255, 0, 0), 2)
    return result, f"Similarity: {score*100:.2f}%"

def privacy_blur(img):
    if img is None: raise gr.Error("Upload an image.")
    data = pytesseract.image_to_data(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), output_type=pytesseract.Output.DICT)
    out = img.copy()
    for i in range(len(data['text'])):
        if int(data['conf'][i]) > 60 and len(data['text'][i].strip()) > 0:
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            roi = out[y:y+h, x:x+w]
            if roi.size > 0: out[y:y+h, x:x+w] = cv2.GaussianBlur(roi, (25, 25), 30)
    return out

def fix_orientation(img, rotation):
    if img is None: raise gr.Error("Upload an image.")
    if rotation == "180": return cv2.rotate(img, cv2.ROTATE_180)
    elif rotation == "90 CW": return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif rotation == "90 CCW": return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotation == "Flip": return cv2.flip(img, 1)
    return img

def scan_barcode(img):
    if img is None: raise gr.Error("Upload an image.")
    barcodes = decode(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    out = img.copy(); text_results = []
    for barcode in barcodes:
        x, y, w, h = barcode.rect
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 3)
        text_results.append(f"Type: {barcode.type} | Data: {barcode.data.decode('utf-8')}")
    return out, "\n".join(text_results) if text_results else "No barcodes found."

def auto_enhance(img):
    if img is None: raise gr.Error("Upload an image.")
    return cv2.addWeighted(img, 1.5, cv2.GaussianBlur(img, (0, 0), 3.0), -0.5, 0)

def remove_watermark(img, x, y, w, h):
    if img is None: raise gr.Error("Upload an image first.")
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    x, y, w, h = int(x), int(y), int(w), int(h)
    mask[y:y+h, x:x+w] = 255
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)

def generate_qr(text):
    if not text.strip(): raise gr.Error("Enter some text first.")
    qr = qrcode.QRCode(version=1, box_size=10, border=5)
    qr.add_data(text)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    out_path = f"/tmp/qr_{datetime.now().strftime('%H%M%S')}.png"
    img.save(out_path)
    return out_path

# --- PDF Tools ---
def split_pdf(pdf_file, page_num):
    if pdf_file is None: raise gr.Error("Upload a PDF.")
    reader = PdfReader(pdf_file.name); writer = PdfWriter()
    try: writer.add_page(reader.pages[int(page_num) - 1])
    except IndexError: raise gr.Error("Page out of range.")
    out_path = f"/tmp/split_{datetime.now().strftime('%H%M%S')}.pdf"
    with open(out_path, "wb") as f: writer.write(f)
    return out_path

def merge_pdfs(pdf_files):
    if not pdf_files or len(pdf_files) < 2: raise gr.Error("Upload at least 2 PDFs.")
    out_path = f"/tmp/merged_{datetime.now().strftime('%H%M%S')}.pdf"
    writer = PdfWriter()
    for pdf in pdf_files:
        for page in PdfReader(pdf.name).pages: writer.add_page(page)
    with open(out_path, "wb") as f: writer.write(f)
    return out_path

def compress_pdf(pdf_file):
    if pdf_file is None: raise gr.Error("Upload a PDF.")
    out_path = f"/tmp/compressed_{datetime.now().strftime('%H%M%S')}.pdf"
    try:
        doc = pymupdf.open(pdf_file.name); new_doc = pymupdf.open()
        for page_num in range(len(doc)):
            pix = doc.load_page(page_num).get_pixmap(dpi=72)
            img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
            _, encimg = cv2.imencode('.jpg', img_np, [int(cv2.IMWRITE_JPEG_QUALITY), 30])
            img_pdf = pymupdf.open("jpeg", encimg.tobytes()); rect = img_pdf[0].rect; img_pdf.close()
            new_doc.new_page(width=rect.width, height=rect.height).insert_image(rect, stream=encimg.tobytes())
        new_doc.save(out_path, garbage=4, deflate=True)
        new_doc.close(); doc.close()
        if os.path.getsize(out_path) > os.path.getsize(pdf_file.name):
            os.remove(out_path); return pdf_file.name
        return out_path
    except Exception as e: raise gr.Error(f"Failed: {str(e)}")

def rotate_pdf(pdf_file, angle):
    if pdf_file is None: raise gr.Error("Upload a PDF.")
    reader = PdfReader(pdf_file.name); writer = PdfWriter()
    for page in reader.pages:
        page.rotate(int(angle)); writer.add_page(page)
    out_path = f"/tmp/rotated_{datetime.now().strftime('%H%M%S')}.pdf"
    with open(out_path, "wb") as f: writer.write(f)
    return out_path

def protect_pdf(pdf_file, password):
    if pdf_file is None: raise gr.Error("Upload a PDF.")
    if not password.strip(): raise gr.Error("Enter a password.")
    reader = PdfReader(pdf_file.name); writer = PdfWriter()
    for page in reader.pages: writer.add_page(page)
    writer.encrypt(password)
    out_path = f"/tmp/protected_{datetime.now().strftime('%H%M%S')}.pdf"
    with open(out_path, "wb") as f: writer.write(f)
    return out_path

def watermark_pdf(pdf_file, watermark_text):
    if pdf_file is None: raise gr.Error("Upload a PDF.")
    if not watermark_text.strip(): raise gr.Error("Enter watermark text.")
    doc = pymupdf.open(pdf_file.name)
    for page in doc:
        # insert_text(rotate=...) only accepts 0/90/180/270, so tilt the text with a matrix instead
        r = page.rect
        pt = pymupdf.Point(r.width * 0.15, r.height * 0.8)
        page.insert_text(pt, watermark_text, fontsize=50, color=(1, 0, 0),
                         morph=(pt, pymupdf.Matrix(45)), overlay=True)
    out_path = f"/tmp/watermarked_{datetime.now().strftime('%H%M%S')}.pdf"
    doc.save(out_path); doc.close()
    return out_path

def images_to_pdf(img_files):
    if not img_files: raise gr.Error("Upload at least 1 image.")
    out_path = f"/tmp/images_{datetime.now().strftime('%H%M%S')}.pdf"
    with open(out_path, "wb") as f:
        f.write(img2pdf.convert([f.name for f in img_files]))
    return out_path

# --- Conversion Tools ---
def pdf_to_word(pdf_file):
    if pdf_file is None: raise gr.Error("Upload a PDF.")
    out_path = f"/tmp/converted_{datetime.now().strftime('%H%M%S')}.docx"
    try:
        cv = Converter(pdf_file.name)
        cv.convert(out_path, start=0, end=None)
        cv.close()
        return out_path
    except Exception as e: raise gr.Error(f"Conversion failed: {str(e)}")

def pdf_to_ppt(pdf_file):
    if pdf_file is None: raise gr.Error("Upload a PDF.")
    out_path = f"/tmp/converted_{datetime.now().strftime('%H%M%S')}.pptx"
    try:
        prs = Presentation()
        doc = pymupdf.open(pdf_file.name)
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            pix = page.get_pixmap(dpi=150)
            img_path = f"/tmp/page_{page_num}.png"
            pix.save(img_path)
            blank_slide_layout = prs.slide_layouts[6]
            slide = prs.slides.add_slide(blank_slide_layout)
            slide.shapes.add_picture(img_path, Inches(0), Inches(0), width=prs.slide_width, height=prs.slide_height)
            os.remove(img_path)
        prs.save(out_path); doc.close()
        return out_path
    except Exception as e: raise gr.Error(f"Conversion failed: {str(e)}")

# --- UI & CSS (new frontend) ---

THEME = gr.themes.Base(
    primary_hue="teal",
    neutral_hue="slate",
    radius_size=gr.themes.sizes.radius_md,
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "monospace"],
).set(
    body_background_fill="#EEF1F4",
    body_text_color="#14213D",
    block_background_fill="#FFFFFF",
    block_border_color="#D5DBE3",
    block_label_background_fill="#FFFFFF",
    input_background_fill="#F7F9FB",
    button_primary_background_fill="#14213D",
    button_primary_background_fill_hover="#0B7F7A",
    button_primary_text_color="#FFFFFF",
)

# Keeps Gradio in light mode so the palette never flips on dark-mode systems.
FORCE_LIGHT_JS = "() => { document.body.classList.remove('dark'); }"

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --paper: #EEF1F4;
  --sheet: #FFFFFF;
  --ink: #14213D;
  --ink-soft: #55627C;
  --line: #D5DBE3;
  --scan: #0B9C95;
  --scan-deep: #0B7F7A;
  --mark: #FFD83D;
}

html, body, .gradio-container {
  background: var(--paper) !important;
  color: var(--ink) !important;
  font-family: 'IBM Plex Sans', system-ui, sans-serif !important;
}
.gradio-container { max-width: 1240px !important; margin: 0 auto !important; padding: 20px 20px 48px !important; }
footer { display: none !important; }

/* ---------- Hero: one memorable moment (a scan line passes over the page, once) ---------- */
#hero {
  display: grid; grid-template-columns: 1.4fr 1fr; gap: 32px; align-items: center;
  padding: 44px 48px; margin-bottom: 20px;
  background: var(--sheet); border: 1px solid var(--line); border-radius: 20px;
  position: relative; overflow: hidden;
}
#hero h1 {
  font-family: 'Bricolage Grotesque', sans-serif !important;
  font-weight: 800; font-size: clamp(2.4rem, 5vw, 4rem); line-height: 1.02;
  letter-spacing: -0.03em; margin: 0 0 14px; color: var(--ink) !important;
}
#hero p { margin: 0; max-width: 46ch; font-size: 1.08rem; line-height: 1.55; color: var(--ink-soft) !important; }
#hero .facts { display: flex; gap: 28px; margin-top: 26px; }
#hero .facts b { display: block; font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.7rem; color: var(--ink); }
#hero .facts span { font-size: .85rem; color: var(--ink-soft); }

#hero .doc {
  position: relative; justify-self: center; width: 210px; aspect-ratio: 3/4;
  background: #FAFBFC; border: 1px solid var(--line); border-radius: 8px;
  padding: 22px 18px; transform: rotate(3deg);
  box-shadow: 0 1px 0 var(--line), 0 18px 30px -22px rgba(20,33,61,.45);
}
#hero .doc i { display: block; height: 7px; border-radius: 4px; background: #DDE3EA; margin-bottom: 11px; }
#hero .doc i:nth-child(3n) { width: 70%; }
#hero .doc i.hl { background: var(--mark); }
#hero .doc::after {
  content: ""; position: absolute; left: -10px; right: -10px; top: 0; height: 3px;
  background: var(--scan); box-shadow: 0 0 18px 4px rgba(11,156,149,.45);
  animation: sweep 2.4s ease-in-out 0.4s 1 forwards; opacity: 0;
}
@keyframes sweep { 0% { top: 0; opacity: 1; } 90% { opacity: 1; } 100% { top: 100%; opacity: 0; } }

/* ---------- Tabs ---------- */
div[role="tablist"] {
  background: var(--sheet) !important; border: 1px solid var(--line) !important;
  border-radius: 14px !important; padding: 5px !important; gap: 2px !important;
}
button[role="tab"] {
  border: none !important; border-radius: 10px !important; background: transparent !important;
  color: var(--ink-soft) !important; font-weight: 500 !important; padding: 9px 16px !important;
}
button[role="tab"]:hover { color: var(--ink) !important; background: var(--paper) !important; }
button[role="tab"][aria-selected="true"] {
  color: var(--ink) !important; background: var(--mark) !important; font-weight: 600 !important;
}

/* ---------- Panels & inputs ---------- */
.block, .form, .panel { border-radius: 14px !important; border: 1px solid var(--line) !important; box-shadow: none !important; background: var(--sheet) !important; }
input, textarea, select { background: #F7F9FB !important; border: 1px solid var(--line) !important; color: var(--ink) !important; border-radius: 10px !important; }
input:focus, textarea:focus, select:focus { border-color: var(--scan) !important; outline: 2px solid rgba(11,156,149,.25) !important; }
label span, .prose, .prose p, .prose li { color: var(--ink-soft) !important; }
h1, h2, h3, h4, .prose h1, .prose h2, .prose h3 {
  font-family: 'Bricolage Grotesque', sans-serif !important; color: var(--ink) !important; letter-spacing: -0.01em;
}
.prose code { background: #E3F4F3 !important; color: var(--scan-deep) !important; border-radius: 6px; padding: 1px 6px; }

/* ---------- Buttons ---------- */
button.primary, .scan-btn {
  background: var(--ink) !important; color: #fff !important; border: none !important;
  border-radius: 10px !important; font-weight: 600 !important; padding: 11px 20px !important;
  transition: background .15s ease !important;
}
button.primary:hover, .scan-btn:hover { background: var(--scan-deep) !important; }
button:focus-visible, [role="tab"]:focus-visible { outline: 3px solid var(--mark) !important; outline-offset: 2px; }
button.secondary { background: var(--sheet) !important; color: var(--ink) !important; border: 1px solid var(--line) !important; border-radius: 10px !important; }

/* ---------- Home: tools grouped by job, not 15 identical cards ---------- */
.group { margin: 26px 0 8px; }
.group h3 { margin: 0 0 4px; font-size: 1.25rem; }
.group > p { margin: 0 0 12px; font-size: .95rem; color: var(--ink-soft) !important; }
.tools { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 0; border: 1px solid var(--line); border-radius: 14px; overflow: hidden; background: var(--sheet); }
.tool { padding: 16px 18px; border-right: 1px solid var(--line); border-bottom: 1px solid var(--line); margin: 0 -1px -1px 0; }
.tool b { display: block; font-weight: 600; color: var(--ink); margin-bottom: 3px; }
.tool span { font-size: .88rem; line-height: 1.45; color: var(--ink-soft); }

@media (max-width: 760px) {
  #hero { grid-template-columns: 1fr; padding: 28px 22px; }
  #hero .doc { display: none; }
}
@media (prefers-reduced-motion: reduce) {
  #hero .doc::after { animation: none; opacity: 0; }
}
"""

HERO_HTML = """
<div id="hero">
  <div>
    <h1>SmartDoc AI</h1>
    <p>Scan, clean, read, redact and convert documents in one place. Drop in a photo or a PDF and pick what to do with it.</p>
    <div class="facts">
      <div><b>72</b><span>tools</span></div>
      <div><b>OCR</b><span>read text aloud</span></div>
      <div><b>PDF</b><span>split, merge, convert</span></div>
    </div>
  </div>
  <div class="doc" aria-hidden="true">
    <i></i><i></i><i class="hl"></i><i></i><i></i><i></i><i class="hl"></i><i></i><i></i><i></i><i></i>
  </div>
</div>
"""

def _group(title, blurb, tools):
    items = "".join(f'<div class="tool"><b>{n}</b><span>{d}</span></div>' for n, d in tools)
    return f'<section class="group"><h3>{title}</h3><p>{blurb}</p><div class="tools">{items}</div></section>'

DASHBOARD_HTML = (
    _group("Scan and fix", "Start with a photo of a page.", [
        ("Smart Scan", "Clean up a photo as black and white, color or magic."),
        ("Creative Filters", "Grayscale, vintage and blueprint looks."),
        ("Fix Orientation", "Rotate or flip a sideways photo."),
        ("Auto Enhance", "Sharpen faded or blurry text."),
        ("Watermark Remover", "Erase a marked area from an image."),
        ("QR Generator", "Turn text or a link into a QR code."),
    ])
    + _group("Read and extract", "Get the words and data out of an image.", [
        ("OCR and Speech", "Pull out the text and hear it read aloud."),
        ("AI Auto-Pilot", "Identify the document and extract key data with Gemini."),
        ("Signature Isolator", "Lift pen ink off a printed page."),
        ("Barcode Scanner", "Read QR codes and barcodes."),
    ])
    + _group("Protect and compare", "Hide private details and spot edits.", [
        ("Text Blur", "Blur every readable word to redact it."),
        ("Compare Documents", "Mark what changed between two versions."),
    ])
    + _group("PDF toolkit", "Work with PDF files directly.", [
        ("Images to PDF", "Combine images into one PDF."),
        ("Split and Merge", "Extract a page or join several files."),
        ("Compress and Rotate", "Shrink the file size or turn pages."),
        ("Protect and Watermark", "Add a password or stamp text on each page."),
        ("Convert PDF", "Export to Word or PowerPoint."),
    ])
)


with gr.Blocks(title="SmartDoc AI") as demo:
    gr.HTML(HERO_HTML)

    with gr.Tabs():
        with gr.Tab("Home"):
            gr.HTML(DASHBOARD_HTML)

        with gr.Tab("How to Use"):
            gr.Markdown("# How to use SmartDoc AI\nPick a tab, upload a file, press the button. Results appear on the right.\n\n### Scanning\n* **Smart Scan:** Upload a photo of a page and choose black and white, color or magic.\n* **Creative Filters:** Vintage, grayscale or blueprint.\n* **Fix Orientation:** Rotate or flip a sideways photo.\n* **Auto Enhance:** Sharpen blurry text.\n* **Watermark Remover:** Enter the X, Y, width and height of the area to erase.\n* **QR Generator:** Turn text or a link into a QR code.\n\n### Extraction and AI\n* **OCR & Speech:** Extract text and play it aloud.\n* **AI Auto-Pilot:** Paste a Gemini API key, upload a document and get its type and key data.\n* **Signature Isolator:** Lift pen ink off a printed page.\n* **Barcode Scanner:** Read QR codes and barcodes.\n\n### Security\n* **Text Blur:** Blur every readable word.\n* **Compare Documents:** Mark differences with red boxes.\n\n### PDF toolkit\n* **Images to PDF, Split, Merge, Compress, Rotate, Protect, Watermark, Convert to Word or PowerPoint.**")

        with gr.Tab("Architecture"):
            gr.Markdown("# How it works\n\n### Smart Scan\n1. Grayscale conversion\n2. Thresholding or detail enhancement\n3. Result shown next to the original\n\n### Extraction and AI\n* **OCR:** Tesseract LSTM neural network.\n* **Speech:** Google `gTTS` creates an MP3.\n* **AI Auto-Pilot:** Gemini multimodal vision.\n\n### Security and compare\n* **Text Blur:** Tesseract word boxes, then Gaussian blur.\n* **Compare:** Structural Similarity Index (SSIM) difference map.")

        with gr.Tab("Scanning"):
            with gr.Tab("Smart Scan"):
                with gr.Row():
                    with gr.Column():
                        in_img = gr.Image(label="Upload Photo", type="numpy", height=400)
                        q_box = gr.Textbox(label="Quality Check", interactive=False)
                        mode_rad = gr.Radio(["bw", "color", "magic"], value="bw", label="Scan Mode")
                        scan_btn = gr.Button("Scan Document", elem_classes="scan-btn")
                    with gr.Column():
                        out_img = gr.Image(label="Scanned Result", type="numpy", height=400)
                        pdf_btn = gr.Button("Generate PDF", elem_classes="scan-btn")
                        pdf_file = gr.File(label="Download PDF")
                scan_btn.click(process_scan, [in_img, mode_rad], [in_img, out_img, q_box])
                pdf_btn.click(generate_pdf, out_img, pdf_file)

            with gr.Tab("Creative Filters"):
                with gr.Row():
                    with gr.Column():
                        f_in = gr.Image(label="Upload Image", type="numpy")
                        f_type = gr.Dropdown(["Original", "Grayscale", "Vintage", "Blueprint"], value="Vintage", label="Filter")
                        f_btn = gr.Button("Apply Filter", elem_classes="scan-btn")
                    with gr.Column():
                        f_out = gr.Image(label="Result", type="numpy")
                f_btn.click(apply_filter, [f_in, f_type], f_out)

            with gr.Tab("Fix Orientation"):
                with gr.Row():
                    with gr.Column():
                        rot_in = gr.Image(label="Upload Image", type="numpy")
                        rot_type = gr.Radio(["180", "90 CW", "90 CCW", "Flip"], value="180", label="Rotation")
                        rot_btn = gr.Button("Rotate Image", elem_classes="scan-btn")
                    with gr.Column():
                        rot_out = gr.Image(label="Result", type="numpy")
                rot_btn.click(fix_orientation, [rot_in, rot_type], rot_out)

            with gr.Tab("Auto Enhance"):
                with gr.Row():
                    with gr.Column():
                        en_in = gr.Image(label="Upload Image", type="numpy")
                        en_btn = gr.Button("Sharpen Image", elem_classes="scan-btn")
                    with gr.Column():
                        en_out = gr.Image(label="Result", type="numpy")
                en_btn.click(auto_enhance, en_in, en_out)

            with gr.Tab("Watermark Remover"):
                with gr.Row():
                    with gr.Column():
                        wm_in = gr.Image(label="Upload Image with Watermark", type="numpy")
                        gr.Markdown("**Enter the area to erase, in pixels:**")
                        with gr.Row():
                            wm_x = gr.Number(label="X", value=0)
                            wm_y = gr.Number(label="Y", value=0)
                        with gr.Row():
                            wm_w = gr.Number(label="Width", value=100)
                            wm_h = gr.Number(label="Height", value=100)
                        wm_btn = gr.Button("Remove Watermark", elem_classes="scan-btn")
                    with gr.Column():
                        wm_out = gr.Image(label="Result", type="numpy")
                wm_btn.click(remove_watermark, [wm_in, wm_x, wm_y, wm_w, wm_h], wm_out)

            with gr.Tab("QR Generator"):
                with gr.Row():
                    with gr.Column():
                        qr_text = gr.Textbox(label="Text or URL", lines=3, placeholder="Enter text to encode...")
                        qr_btn = gr.Button("Generate QR Code", elem_classes="scan-btn")
                    with gr.Column():
                        qr_out = gr.Image(label="QR Code")
                qr_btn.click(generate_qr, qr_text, qr_out)

        with gr.Tab("AI"):
            with gr.Tab("OCR & Speech"):
                with gr.Row():
                    with gr.Column():
                        o_in = gr.Image(label="Upload Document", type="numpy")
                        o_btn = gr.Button("Extract Text and Read Aloud", elem_classes="scan-btn")
                    with gr.Column():
                        o_text = gr.Textbox(label="Text", lines=10)
                        o_audio = gr.Audio(label="Audio", type="filepath")
                o_btn.click(do_ocr_and_speech, o_in, [o_text, o_audio])

            with gr.Tab("AI Auto-Pilot"):
                with gr.Row():
                    with gr.Column():
                        ai_in = gr.Image(label="Upload Document", type="numpy")
                        ai_key = gr.Textbox(label="Gemini API Key", type="password", placeholder="Paste your AIza... key here")
                        ai_question = gr.Textbox(label="Optional: ask a specific question", placeholder="Leave blank to extract all key data")
                        ai_btn = gr.Button("Run Auto-Pilot", elem_classes="scan-btn")
                    with gr.Column():
                        ai_out = gr.Markdown(label="Auto-Pilot Results")
                ai_btn.click(ai_autopilot, [ai_in, ai_question, ai_key], ai_out)

            with gr.Tab("Signature Isolator"):
                with gr.Row():
                    with gr.Column():
                        s_in = gr.Image(label="Upload Document", type="numpy")
                        s_btn = gr.Button("Isolate Signature", elem_classes="scan-btn")
                    with gr.Column():
                        s_out = gr.Image(label="Result", type="numpy")
                s_btn.click(extract_sig, s_in, s_out)

            with gr.Tab("Barcode Scanner"):
                with gr.Row():
                    with gr.Column():
                        bar_in = gr.Image(label="Upload Barcode or QR", type="numpy")
                        bar_btn = gr.Button("Scan Code", elem_classes="scan-btn")
                    with gr.Column():
                        bar_out = gr.Image(label="Detected", type="numpy")
                        bar_text = gr.Textbox(label="Data")
                bar_btn.click(scan_barcode, bar_in, [bar_out, bar_text])

        with gr.Tab("Security"):
            with gr.Tab("Text Blur (Redaction)"):
                with gr.Row():
                    with gr.Column():
                        p_in = gr.Image(label="Upload Document", type="numpy")
                        p_btn = gr.Button("Blur Text", elem_classes="scan-btn")
                    with gr.Column():
                        p_out = gr.Image(label="Result", type="numpy")
                p_btn.click(privacy_blur, p_in, p_out)

            with gr.Tab("Compare Documents"):
                with gr.Row():
                    with gr.Column():
                        c_img1 = gr.Image(label="Original", type="numpy")
                        c_img2 = gr.Image(label="Modified", type="numpy")
                        c_btn = gr.Button("Compare Documents", elem_classes="scan-btn")
                    with gr.Column():
                        c_out = gr.Image(label="Differences", type="numpy")
                        c_score = gr.Textbox(label="Score")
                c_btn.click(compare_docs, [c_img1, c_img2], [c_out, c_score])

        with gr.Tab("PDF Suite"):
            with gr.Tab("Images to PDF"):
                img_files = gr.File(label="Upload Images", file_count="multiple", file_types=["image"])
                i2p_btn = gr.Button("Convert to PDF", elem_classes="scan-btn")
                i2p_out = gr.File(label="Download PDF")
                i2p_btn.click(images_to_pdf, img_files, i2p_out)

            with gr.Tab("Split PDF"):
                pdf_in = gr.File(label="Upload PDF")
                page_num = gr.Number(label="Page Number", value=1)
                split_btn = gr.Button("Extract Page", elem_classes="scan-btn")
                split_out = gr.File(label="Download")
                split_btn.click(split_pdf, [pdf_in, page_num], split_out)

            with gr.Tab("Merge PDFs"):
                merge_in = gr.File(label="Upload Multiple PDFs", file_count="multiple", file_types=[".pdf"], height=200)
                merge_btn = gr.Button("Merge PDFs", elem_classes="scan-btn")
                merge_out = gr.File(label="Download Merged PDF")
                merge_btn.click(merge_pdfs, inputs=merge_in, outputs=merge_out)

            with gr.Tab("Compress PDF"):
                comp_in = gr.File(label="Upload PDF")
                comp_btn = gr.Button("Compress PDF", elem_classes="scan-btn")
                comp_out = gr.File(label="Download")
                comp_btn.click(compress_pdf, comp_in, comp_out)

            with gr.Tab("Rotate PDF"):
                rot_pdf_in = gr.File(label="Upload PDF")
                rot_angle = gr.Radio(["90", "180", "270"], value="90", label="Angle")
                rot_pdf_btn = gr.Button("Rotate PDF", elem_classes="scan-btn")
                rot_pdf_out = gr.File(label="Download")
                rot_pdf_btn.click(rotate_pdf, [rot_pdf_in, rot_angle], rot_pdf_out)

            with gr.Tab("Protect PDF"):
                prot_in = gr.File(label="Upload PDF")
                prot_pwd = gr.Textbox(label="Password", type="password")
                prot_btn = gr.Button("Lock PDF", elem_classes="scan-btn")
                prot_out = gr.File(label="Download Locked PDF")
                prot_btn.click(protect_pdf, [prot_in, prot_pwd], prot_out)

            with gr.Tab("Watermark PDF"):
                wm_pdf_in = gr.File(label="Upload PDF")
                wm_text = gr.Textbox(label="Watermark Text")
                wm_pdf_btn = gr.Button("Add Watermark", elem_classes="scan-btn")
                wm_pdf_out = gr.File(label="Download")
                wm_pdf_btn.click(watermark_pdf, [wm_pdf_in, wm_text], wm_pdf_out)

            with gr.Tab("Convert PDF"):
                gr.Markdown("### Convert a PDF to another format")
                conv_in = gr.File(label="Upload PDF")
                with gr.Row():
                    word_btn = gr.Button("Convert to Word (.docx)", elem_classes="scan-btn")
                    ppt_btn = gr.Button("Convert to PowerPoint (.pptx)", elem_classes="scan-btn")
                conv_out = gr.File(label="Download Converted File")
                word_btn.click(pdf_to_word, conv_in, conv_out)
                ppt_btn.click(pdf_to_ppt, conv_in, conv_out)

        build_extra_tabs()  # adds 50 more tools: Image Studio, PDF Plus, Text Tools, Utilities

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=THEME,
        css=CUSTOM_CSS,
        js=FORCE_LIGHT_JS,
        allowed_paths=[r"C:\tmp", "/tmp"],
    )
