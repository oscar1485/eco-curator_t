import os
import argparse
import sys

from . import __version__
from .core import SUBJECTS, curate, make_masks


def _progress(done, total, speed):
    print(f"\r{done}/{total} photographs ({speed:.1f} per second)", end="", file=sys.stderr, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="eco-curator", description="Reproducible curation of wildlife photographs.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("curate", help="crop the animal, discard poor photographs and near-duplicates, and split")
    c.add_argument("photos", help="folder with one subfolder per class")
    c.add_argument("--out", required=True, help="output folder")
    c.add_argument("--subject", default="bird", choices=sorted(SUBJECTS), help="default: bird (the only one validated)")
    c.add_argument("--detector", default="yolov8m.pt", help="default: yolov8m.pt (as in the article); yolov8n.pt is about 3x faster but misses more birds, so use it only for quick tests")
    c.add_argument("--view", default="crop", choices=["crop", "full"], help="export the crop or the full photograph")
    c.add_argument("--min-sharpness", type=float)
    c.add_argument("--min-brightness", type=float)
    c.add_argument("--min-confidence", type=float)
    c.add_argument("--min-area", type=float)
    m = sub.add_parser("masks", help="write original, animal-only and background-only versions to test a classifier")
    m.add_argument("project", help="output folder of a previous curate")
    m.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    a = ap.parse_args(argv)
    try:
        if a.command == "curate":
            th = {k: getattr(a, k) for k in ("min_sharpness", "min_brightness", "min_confidence", "min_area")
                  if getattr(a, k) is not None}
            t = curate(a.photos, a.out, a.subject, a.detector, a.view, th, _progress)
            print("\n" + t.attrs["summary"].to_string())
            print(f"\nAccepted photographs: {os.path.join(a.out, 'dataset')}\nReason for every photograph: {os.path.join(a.out, 'decisions.csv')}")
        else:
            t = make_masks(a.project, a.split)
            print(f"{len(t) // 3} photographs in 3 versions: {a.project}/masks/{a.split}")
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        sys.exit(f"eco-curator: {e}")


if __name__ == "__main__":
    main()
