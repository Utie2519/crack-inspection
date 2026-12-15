"""Turn a binary crack mask into measurements: length, width, severity.

How it works
  1. Split the mask into separate cracks (connected components).
  2. Skeletonize each crack -> 1-pixel centreline. Length = centreline length.
  3. Distance transform -> distance from each crack pixel to the nearest
     background pixel. On the centreline, width ~= 2 * distance - 1.
  4. Convert pixels to millimetres with the ground sampling distance (GSD),
     from the pinhole camera model: GSD = distance_to_surface / focal_px.
  5. Grade severity from the maximum width.

No deep learning here, so it can be tested on any mask (even hand-drawn).
"""
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize

# Width thresholds in mm. These are PLACEHOLDERS: check the inspection
# standard for your surface type (concrete bridge deck, asphalt, wall) and
# cite it in your write-up.
SEVERITY_MM = [(1.0, "hairline"), (3.0, "moderate"), (float("inf"), "severe")]


def gsd_from_camera(distance_mm: float, focal_mm: float, sensor_width_mm: float,
                    image_width_px: int) -> float:
    """Millimetres per pixel for a camera facing the surface straight on.

    focal_px = focal_mm * image_width_px / sensor_width_mm  (pinhole model)
    GSD      = distance_mm / focal_px
    """
    focal_px = focal_mm * image_width_px / sensor_width_mm
    return distance_mm / focal_px


def gsd_from_reference(known_length_mm: float, measured_length_px: float) -> float:
    """Millimetres per pixel from an object of known size in the photo
    (a ruler, a coin, a marker card)."""
    return known_length_mm / measured_length_px


@dataclass
class Crack:
    id: int
    length_px: float
    max_width_px: float
    mean_width_px: float
    area_px: int
    bbox: tuple  # x, y, w, h
    length_mm: float | None = None
    max_width_mm: float | None = None
    mean_width_mm: float | None = None
    severity: str | None = None


def skeleton_length(skel: np.ndarray) -> float:
    """Length of a 1-px skeleton.

    Simply counting steps (1 for straight, sqrt(2) for diagonal) overestimates
    slanted cracks by up to ~8%, because a pixel staircase is longer than the
    line it follows. We use the Vossepoel-Smeulders (1982) estimator instead:

        L = 0.980 * n_even + 1.406 * n_odd - 0.091 * n_corners

    n_even = straight links, n_odd = diagonal links, n_corners = places where
    the path changes direction. Error is a few % at any angle.
    """
    s = (skel > 0).astype(np.int16)
    if s.sum() == 0:
        return 0.0
    p = np.pad(s, 1)
    h, w = s.shape
    n_even = n_odd = 0
    sum_dx = np.zeros_like(s)
    sum_dy = np.zeros_like(s)
    degree = np.zeros_like(s)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nb = p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] * s
            k = int(nb.sum())
            if dx == 0 or dy == 0:
                n_even += k
            else:
                n_odd += k
            sum_dx += dx * nb
            sum_dy += dy * nb
            degree += nb
    n_even //= 2  # every link was seen from both ends
    n_odd //= 2
    # A path pixel with 2 neighbours is a corner unless they are opposite.
    n_corners = int(((degree == 2) & ((sum_dx != 0) | (sum_dy != 0))).sum())
    length = 0.980 * n_even + 1.406 * n_odd - 0.091 * n_corners
    return float(max(length, 1.0))  # a lone pixel still has length ~1


_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def prune_spurs(skel: np.ndarray, max_spur_px: float) -> np.ndarray:
    """Remove short side branches (spurs) from a skeleton.

    Thick shapes skeletonize with little branches poking into their corners,
    which inflate the measured length. Any branch that runs from a free end to
    a junction and is shorter than max_spur_px is deleted. Branches that are
    not attached to a junction (i.e. the crack itself) are always kept.
    """
    sk = skel.astype(bool).copy()
    h, w = sk.shape

    def neighbours(y, x):
        return [(y + dy, x + dx) for dy, dx in _NB
                if 0 <= y + dy < h and 0 <= x + dx < w and sk[y + dy, x + dx]]

    for _ in range(3):  # a few passes: removing a spur can expose another
        changed = False
        ends = [(y, x) for y, x in zip(*np.nonzero(sk)) if len(neighbours(y, x)) == 1]
        for start in ends:
            if not sk[start]:
                continue
            path, prev, cur = [start], None, start
            while True:
                nbs = [p for p in neighbours(*cur) if p != prev and p not in path[-3:]]
                if len(nbs) != 1:
                    hit_junction = len(nbs) > 1
                    break
                prev, cur = cur, nbs[0]
                if len(neighbours(*cur)) > 2:   # reached a junction
                    hit_junction = True
                    break
                path.append(cur)
                if len(path) > max_spur_px:
                    hit_junction = False
                    break
            if hit_junction and len(path) <= max_spur_px:
                for p in path:
                    sk[p] = False
                changed = True
        if not changed:
            break
    return sk


def severity_for(width_mm: float) -> str:
    for limit, name in SEVERITY_MM:
        if width_mm < limit:
            return name
    return SEVERITY_MM[-1][1]


def measure_cracks(mask: np.ndarray, mm_per_px: float | None = None,
                   min_area_px: int = 30, join_gap_px: int = 12) -> list[Crack]:
    """mask: HxW, nonzero = crack. Returns one Crack per physical crack.

    The model's mask often has small breaks along one real crack. Pieces that
    are closer than join_gap_px are grouped into one crack. Length and width
    are still measured on the predicted pixels only, so the gaps themselves
    are not counted as crack.
    """
    m = (mask > 0).astype(np.uint8)
    # Close tiny gaps so one physical crack is not split into many pieces.
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    if join_gap_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (join_gap_px, join_gap_px))
        group_mask = cv2.dilate(m, k)
    else:
        group_mask = m
    n, labels, stats, _ = cv2.connectedComponentsWithStats(group_mask, connectivity=8)

    cracks = []
    for i in range(1, n):
        gx, gy, gw, gh = (int(v) for v in stats[i, :4])
        comp = (labels[gy:gy + gh, gx:gx + gw] == i) & (m[gy:gy + gh, gx:gx + gw] > 0)
        area = int(comp.sum())
        if area < min_area_px:
            continue  # noise
        ys, xs = np.nonzero(comp)
        x, y = gx + int(xs.min()), gy + int(ys.min())
        w, h = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        comp = comp[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        skel = skeletonize(comp)
        d = dist[y:y + h, x:x + w]
        # Spurs are at most about one crack-width long; prune them first.
        skel = prune_spurs(skel, max_spur_px=max(3.0, 1.5 * float(np.percentile(2 * d[skel], 90))))
        widths = np.clip(2 * d[skel] - 1, 1, None)
        c = Crack(
            id=len(cracks) + 1,
            length_px=skeleton_length(skel),
            max_width_px=float(np.percentile(widths, 95)),  # 95th pct: robust to junction blobs
            mean_width_px=float(widths.mean()),
            area_px=area,
            bbox=(x, y, w, h),
        )
        if mm_per_px:
            c.length_mm = c.length_px * mm_per_px
            c.max_width_mm = c.max_width_px * mm_per_px
            c.mean_width_mm = c.mean_width_px * mm_per_px
            c.severity = severity_for(c.max_width_mm)
        cracks.append(c)
    return cracks


SEVERITY_COLORS = {"hairline": (0, 200, 255), "moderate": (0, 140, 255),
                   "severe": (0, 0, 255), None: (0, 255, 255)}  # BGR


def draw_overlay(image_bgr: np.ndarray, mask: np.ndarray, cracks: list[Crack]) -> np.ndarray:
    """Red mask + labelled boxes coloured by severity."""
    out = image_bgr.copy()
    red = np.zeros_like(out)
    red[mask > 0] = (0, 0, 255)
    out = cv2.addWeighted(out, 1.0, red, 0.5, 0)
    scale = max(out.shape[:2]) / 1000
    for c in cracks:
        x, y, w, h = c.bbox
        col = SEVERITY_COLORS.get(c.severity, (0, 255, 255))
        cv2.rectangle(out, (x, y), (x + w, y + h), col, max(1, int(2 * scale)), cv2.LINE_AA)
        if c.max_width_mm is not None:
            label = f"#{c.id} {c.severity} w={c.max_width_mm:.1f}mm L={c.length_mm:.0f}mm"
        else:
            label = f"#{c.id} w={c.max_width_px:.1f}px L={c.length_px:.0f}px"
        cv2.putText(out, label, (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * max(scale, 0.8), col, max(1, int(1.5 * scale)), cv2.LINE_AA)
    return out


def cracks_to_rows(cracks: list[Crack]) -> list[dict]:
    return [asdict(c) for c in cracks]
