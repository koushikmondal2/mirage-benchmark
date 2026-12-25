# mirage-benchmark

Test [Cactus Mirage](https://cactuscompute.com/blog/mirage), a 22 MB vision model, on your own photos. The script measures speed, memory, object detection and text reading, and saves a copy of each photo with the model's boxes drawn on it.

This is an independent test and isn't affiliated with Cactus Compute. The script was built with Claude's help.

## Quick start

Needs Python 3.9 or later.

```bash
git clone https://github.com/koushikmondal2/mirage-benchmark.git
cd mirage-benchmark && mkdir -p images
python3 -m venv .venv && source .venv/bin/activate
pip install -U cactus-compute

curl -o images/stop.jpg https://cactuscompute.com/mirage/coco-231049.jpg
python mirage_benchmark.py images/ --labels labels.json
```

On Windows, create the `images` folder by hand and activate with `.venv\Scripts\activate`.

With the included `labels.json` you should see precision and recall of 1.0, and `text_found` of `0/1`, because Mirage gets the accent in ARRÊT wrong. The first run downloads the model. Set `CACTUS_TELEMETRY=0` to turn off the package's anonymous usage counts.

## Use your own photos

Put them in `images/` and add an entry for each to `labels.json`. File names must match exactly, including capitals.

```json
{
  "_classes": {
    "sandal": ["slipper", "flip flop", "shoe"],
    "watch": ["smartwatch", "band"]
  },
  "shoe_shop.jpg": {
    "check": ["sandal", "watch"],
    "objects": [
      {"name": "sandal", "bbox": [295, 103, 648, 745]},
      {"name": "watch", "bbox": [18, 563, 242, 722]},
      {"name": "sandal", "bbox": [0, 0, 1000, 289], "ignore": true}
    ],
    "text": ["power"]
  }
}
```

| Field | Meaning |
| --- | --- |
| `_classes` | Kinds of object to score, each with other accepted names. Anything else is skipped. |
| `check` | Optional. Limits which classes are scored in this photo. |
| `bbox` | Optional. Left, top, right, bottom, from 0 to 1000. A find must overlap it by at least 50%. |
| `ignore` | Optional. Finds of that class in this area aren't counted as false alarms. |
| `text` | Optional. Words the model should read. |

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--labels` | none | Answer key. Without it, only speed and memory are measured. |
| `--runs` | 5 | Timed runs per photo |
| `--iou` | 0.5 | Minimum box overlap |
| `--conf` | engine default | Minimum object score |
| `--full` | off | Ask for the full description, not only objects and text |
| `--out` | `mirage_results` | Output folder |

## Reading the results

Recall is the share of labelled objects found. Precision is the share of finds that are correct, but only for the classes you score. If Mirage calls a shoe a "cup" and you don't score cups, precision won't show it. Always look at the pictures in the output folder too.
