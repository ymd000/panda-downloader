#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["tifffile", "imagecodecs", "matplotlib", "numpy"]
# ///
import sys
import numpy as np
import tifffile
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

CLASSES = [
    (0, "non_gland",  (1.00, 1.00, 1.00)),  # 白
    (1, "non_cancer", (0.40, 0.00, 0.60)),  # 紫
    (2, "GP3",        (0.00, 0.80, 1.00)),  # シアン
    (3, "GP4",        (0.20, 0.80, 0.00)),  # 緑
    (4, "GP5",        (1.00, 0.00, 0.00)),  # 赤
]
CMAP = ListedColormap([c for _, _, c in CLASSES])

path = sys.argv[1] if len(sys.argv) > 1 else None
if not path:
    print("Usage: uv run scripts/preview.py <file.tiff> [level]")
    sys.exit(1)

level = int(sys.argv[2]) if len(sys.argv) > 2 else 0

with tifffile.TiffFile(path) as tif:
    n_levels = len(tif.series[0].levels)
    print(f"Levels: {n_levels}")
    for i, lv in enumerate(tif.series[0].levels):
        print(f"  [{i}] {lv.shape}")

img = tifffile.imread(path, series=0, level=level)
print(f"Loaded level {level}: {img.shape} {img.dtype}  min={img.min()}  max={img.max()}")

# mask: R チャンネルに 0-4 のクラス値
is_mask = img.max() <= 10
mask = img[:, :, 0] if (is_mask and img.ndim == 3) else img

fig, ax = plt.subplots(figsize=(8, 8))
if is_mask:
    ax.imshow(mask, cmap=CMAP, vmin=0, vmax=4, interpolation="nearest")
    patches = [mpatches.Patch(color=c, label=f"{v}: {name}") for v, name, c in CLASSES]
    ax.legend(handles=patches, loc="lower right", fontsize=9)
else:
    ax.imshow(img)

ax.set_title(f"{path}  level={level}")
ax.axis("off")
plt.tight_layout()
plt.show()
