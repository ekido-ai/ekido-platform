"""The sample rows a bulk run may use, all made up by us. Phone owners can read the rows they are given, so nothing else goes to phones.

The device service keeps its own list and refuses anything outside it, so a mistake here alone can't leak a customer's row. Make that list with:

    python -m ekido_platform.bulk_samples > samples.txt
"""

from __future__ import annotations

import csv
import hashlib
import io
from functools import cache
from itertools import islice, product, zip_longest

from ekido_core.recipes import recipe

RECIPE_ID = "product-descriptions"
INPUT_COLUMN = "attributes"
MAX_ROWS = 5000

COLOURS = ("navy", "green", "red", "white", "black", "maroon", "olive", "grey", "beige", "teal", "mustard", "peach", "lavender", "brown", "pink",
           "turquoise", "cream", "orange", "purple", "silver", "yellow")
PRODUCTS = (
    ("t-shirt", "cotton", ("S", "M", "L"), ("crew neck", "short sleeves", "ribbed collar", "straight hem")),
    ("kurti", "cotton", ("S", "M", "L"), ("round neck", "three-quarter sleeves", "side slits", "straight hem")),
    ("water bottle", "stainless steel", ("500 ml", "750 ml", "1 litre"), ("screw cap", "carry loop", "wide opening", "matte finish")),
    ("mug", "ceramic", ("200 ml", "300 ml", "400 ml"), ("curved handle", "glossy finish", "round base", "straight sides")),
    ("notebook", "paper", ("A5", "A4", "B5"), ("ruled pages", "plain pages", "grid pages", "spiral binding")),
    ("cushion cover", "cotton", ("30 x 30 cm", "40 x 40 cm", "45 x 45 cm"), ("zip closure", "plain weave", "envelope closure", "printed front")),
    ("backpack", "polyester", ("12 litres", "18 litres", "24 litres"), ("zip closure", "side pocket", "top handle", "padded straps")),
    ("scarf", "cotton", ("150 x 50 cm", "160 x 60 cm", "180 x 70 cm"), ("fringed ends", "plain weave", "striped pattern", "stitched edges")),
    ("tote bag", "canvas", ("small", "medium", "large"), ("long handles", "zip closure", "inside pocket", "flat base")),
    ("pencil pouch", "canvas", ("small", "medium", "large"), ("zip closure", "flat base", "wrist loop", "inside divider")),
    ("desk lamp", "aluminium", ("24 cm", "31 cm", "38 cm"), ("adjustable arm", "touch dimmer", "round base", "matte finish")),
    ("yoga mat", "natural rubber", ("170 cm", "180 cm", "190 cm"), ("textured surface", "carrying strap", "rounded corners", "non-slip backing")),
    ("storage basket", "bamboo", ("20 cm", "28 cm", "36 cm"), ("woven sides", "folding handles", "flat base", "fitted lid")),
    ("picture frame", "oak wood", ("10 x 15 cm", "13 x 18 cm", "20 x 25 cm"), ("standing support", "wall mount", "matte finish", "slim border")),
    ("lunch box", "borosilicate glass", ("600 ml", "900 ml", "1200 ml"), ("locking lid", "divided compartment", "carry loop", "rounded corners")),
    ("plant pot", "terracotta", ("12 cm", "18 cm", "24 cm"), ("drainage hole", "matching saucer", "ribbed sides", "wide opening")),
    ("door mat", "coconut fibre", ("40 x 60 cm", "45 x 75 cm", "60 x 90 cm"), ("non-slip backing", "brushed surface", "striped pattern", "stitched edges")),
    ("bed sheet", "linen", ("single", "double", "king"), ("elastic corners", "breathable weave", "plain weave", "stitched edges")),
    ("travel umbrella", "recycled nylon", ("80 cm", "95 cm", "110 cm"), ("automatic opening", "wind-resistant ribs", "wrist loop", "curved handle")),
    ("serving tray", "acacia wood", ("25 cm", "35 cm", "45 cm"), ("raised edges", "cutout handles", "glossy finish", "rounded corners")),
)


@cache
def rows() -> tuple[str, ...]:
    """5,000 different products, mixed so that the first rows are not all t-shirts."""
    by_product = [
        [f"name: {name}; material: {material}; colour: {colour}; size: {size}; feature: {feature}" for colour, feature, size in product(COLOURS, features, sizes)]
        for name, material, sizes, features in PRODUCTS
    ]
    return tuple(islice((row for group in zip_longest(*by_product) for row in group if row), MAX_ROWS))


@cache
def known() -> frozenset[str]:
    return frozenset(rows())


def prompt(row: str) -> str:
    return recipe(RECIPE_ID).prompt(row)


@cache
def sample_csv() -> str:
    out = io.StringIO()
    writer = csv.writer(out, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writerow([INPUT_COLUMN])
    writer.writerows([row] for row in rows())
    return out.getvalue()


if __name__ == "__main__":
    for row in rows():
        print(hashlib.sha256(prompt(row).encode()).hexdigest())
