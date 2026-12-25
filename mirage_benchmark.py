#!/usr/bin/env python3
"""Benchmark Cactus Mirage on your own images: speed, memory, detection and OCR.

  python mirage_benchmark.py images/ --labels labels.json --runs 5
"""
import argparse, json, platform, re, statistics, sys, time
from pathlib import Path

try:
    import resource  # macOS and Linux only
except ImportError:
    resource = None

from PIL import Image, ImageDraw, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def words(s):
    return re.findall(r"\w+", str(s).lower())


def name_match(pred, label):
    """True if the predicted noun is the label or an alias: "red car" and "man in a hat" match, "car wheel" does not."""
    head = words(re.split(r"\b(?:in|on|with|of|wearing|riding|holding|at|near)\b", str(pred).lower())[0])
    names = map(words, [label["name"], *label.get("aliases", [])])
    return any(n and head[-len(n):] == n for n in names)


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def inside(box, region):
    """Share of box that lies in region."""
    w = min(box[2], region[2]) - max(box[0], region[0])
    h = min(box[3], region[3]) - max(box[1], region[1])
    size = (box[2] - box[0]) * (box[3] - box[1])
    return w * h / size if w > 0 and h > 0 and size > 0 else 0.0


def score(result, label, threshold, classes):
    """One-to-one matching, best overlap first. Returns ({class: [tp, fp, fn]}, text_hits, text_total)."""
    classes = {c: al for c, al in classes.items() if c in label.get("check", classes)}
    objects = [{**o, "aliases": [*o.get("aliases", []), *classes.get(o["name"], [])]} for o in label.get("objects", [])]
    wanted = [o for o in objects if not o.get("ignore")]
    ignored = [o for o in objects if o.get("ignore")]
    preds = result.get("objects") or []
    pairs = []
    for i, p in enumerate(preds):
        for j, want in enumerate(wanted):
            if name_match(p.get("name", ""), want):
                overlap = 1.0 if not want.get("bbox") else iou(p["bbox"], want["bbox"]) if p.get("bbox") else 0.0
                if overlap >= threshold:
                    pairs.append((overlap, i, j))
    used, found = set(), set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used and j not in found:
            used.add(i)
            found.add(j)
    counts = {}
    for j, want in enumerate(wanted):
        counts.setdefault(want["name"], [0, 0, 0])[0 if j in found else 2] += 1
    for i, p in enumerate(preds):
        if i in used:
            continue
        name = p.get("name", "")
        kinds = [c for c, al in classes.items() if name_match(name, {"name": c, "aliases": al})]
        if classes and not kinds:
            continue  # not a class being scored
        if p.get("bbox") and any(name_match(name, o) and inside(p["bbox"], o["bbox"]) >= 0.5 for o in ignored):
            continue
        counts.setdefault(kinds[0] if kinds else "other", [0, 0, 0])[1] += 1
    read = " ".join(w for t in result.get("text") or [] for w in words(t.get("string", "")))
    text = label.get("text", [])
    return counts, sum(f" {' '.join(words(t))} " in f" {read} " for t in text), len(text)


def overlay(path, result, out):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    draw, (w, h) = ImageDraw.Draw(im), im.size
    for items, key, color in ((result.get("objects"), "name", "red"), (result.get("text"), "string", "blue")):
        for o in items or []:
            if not o.get("bbox"):
                continue
            x1, y1, x2, y2 = (v * s / 1000 for v, s in zip(o["bbox"], (w, h, w, h)))
            draw.rectangle((x1, y1, max(x1, x2), max(y1, y2)), outline=color, width=max(2, w // 300))
            tag = str(o.get(key, "")).encode("latin-1", "replace").decode("latin-1")
            draw.text((x1 + 4, y1 + 4), tag, fill=color, font_size=max(12, w // 45))
    im.save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path, help="an image or a folder of images")
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--runs", type=int, default=5, help="timed runs per image")
    ap.add_argument("--conf", type=float, help="minimum object score (engine default if omitted)")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--full", action="store_true", help="full description, not only objects and text")
    ap.add_argument("--out", type=Path, default=Path("mirage_results"))
    a = ap.parse_args()
    if a.runs < 1:
        ap.error("--runs must be at least 1")

    paths = [a.images] if a.images.is_file() else sorted(p for p in a.images.glob("*") if p.suffix.lower() in EXTS)
    if not paths:
        sys.exit(f"No images found in {a.images}")
    labels = json.loads(a.labels.read_text(encoding="utf-8")) if a.labels else {}
    classes = labels.pop("_classes", {})
    missing = set(labels) - {p.name for p in paths}
    if missing:
        sys.exit(f"Labels without an image: {sorted(missing)}")

    import cactus
    settings = {} if a.full else {"sections": ["objects", "text"], "fields": ["bbox", "score"]}
    if a.conf is not None:
        settings["conf"] = a.conf
    print("Loading Mirage (the first run downloads the engine and weights)...")
    model = cactus.Mirage()
    model.describe(str(paths[0]), **settings)  # warm-up, not timed

    a.out.mkdir(parents=True, exist_ok=True)
    all_ms, per_class, hit, total, rows = [], {}, 0, 0, {}
    for p in paths:
        with Image.open(p) as im:  # decode once so only the model is timed
            image = ImageOps.exif_transpose(im).convert("RGB")
        ms = []
        for _ in range(a.runs):
            t = time.perf_counter()
            result = model.describe(image, **settings)
            ms.append((time.perf_counter() - t) * 1000)
        all_ms += ms
        rows[p.name] = {"median_ms": round(statistics.median(ms), 1), "result": result}
        overlay(p, result, a.out / f"{p.name}.overlay.png")
        names = ", ".join(str(o.get("name")) for o in result.get("objects") or []) or "nothing"
        print(f"{p.name}: {statistics.median(ms):.0f} ms | {names}")
        if p.name in labels:
            counts, h, t = score(result, labels[p.name], a.iou, classes)
            hit, total = hit + h, total + t
            for c, n in counts.items():
                per_class[c] = [x + y for x, y in zip(per_class.get(c, [0, 0, 0]), n)]

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else 0
    summary = {
        "machine": f"{platform.system()} {platform.machine()}", "images": len(paths), "runs_per_image": a.runs,
        "median_ms": round(statistics.median(all_ms), 1),
        "p95_ms": round(sorted(all_ms)[max(0, -(-95 * len(all_ms) // 100) - 1)], 1),
        "peak_process_mb": round(peak / (1024 ** 2 if sys.platform == "darwin" else 1024), 1) if resource else None,
    }
    if labels:
        tp, fp, fn = (sum(n[k] for n in per_class.values()) for k in range(3))
        summary |= {"labelled_images": len(labels), "iou_threshold": a.iou,
                    "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                    "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                    "text_found": f"{hit}/{total}",
                    "per_class": {c: dict(zip(("found", "false_alarms", "missed"), n)) for c, n in per_class.items()}}
    (a.out / "results.json").write_text(json.dumps({"summary": summary, "images": rows}, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2) + f"\nOverlays and results.json are in {a.out}/")


if __name__ == "__main__":
    main()
