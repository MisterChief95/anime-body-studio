"""Fit Blender Studio's CC0 stylized female base mesh to docs/references/body_turnaround.jpg.

Quads, UVs and face sets are kept. Vertices only move, except on the bust, where a round
edge loop is inset around each breast.
Run inside Blender 5.1+, from a saved or empty scene. The source body and eyes are appended
from the bundle (download "Human Base Meshes" from blender.org/download/demo-files and
unzip it under `assets/`) if the scene does not already hold them. The result is written to
objects named `ABS_Body` and `ABS_Eye.L/R`.

    blender --background --python tools/blender/fit_body.py -- --out assets/work/body_fit.blend

Every number below was read by eye from the reference sheet or from an orthographic
render of the source mesh. Blender axes: +X is the character's left, -Y is forward, Z is up.
"""
import glob
import os
import sys

import bmesh
import bpy
import mathutils
import numpy as np

SOURCE = "GEO-body_female_stylized"
EYES = ("GEO-body_female_stylized.eye.L", "GEO-body_female_stylized.eye.R")

# Reference sheet calibration (pixels).
PPM, FLOOR, FRONT_CX, SIDE_CX = 397.5, 706.0, 210.5, 809.0
rz = lambda py: (FLOOR - py) / PPM
ry = lambda px: -(px - SIDE_CX) / PPM

# Torso and neck rows: (pixel y, half width px, side back px, side front px)
# Widths come from a silhouette mask of the sheet; rows 195-228 leave the arms out.
TORSO = [(170, 19, 798, 837), (185, 40, 791, 835), (195, 58, 788, 842), (205, 65, 786, 847),
         (228, 54, 786, 864), (242, 49.5, 789, 873), (258, 47.5, 793, 872), (272, 44.5, 794, 868),
         (298, 40, 794, 867), (322, 47.5, 800, 866), (348, 57.5, 784, 866), (362, 61, 779, 863),
         (375, 64.5, 779, 859), (395, 67, 785, 858)]
# Image-left leg rows: (pixel y, outer px, inner px, side back px, side front px)
LEG = [(410, 144, 207, 792, 857), (440, 148, 205, 793, 854), (470, 153, 200, 797, 848),
       (500, 159, 198, 801, 843), (520, 160, 198, 799, 840), (545, 157, 193, 790, 831),
       (560, 154, 193, 786, 828), (590, 157, 192, 784, 825), (620, 161, 187, 792, 822),
       (660, 164, 186, 796, 823), (675, 164, 186, 796, 826)]
# Height landmarks, source z -> reference z.
TORSO_Z = ([0.70, 0.799, 1.021, 1.116, 1.153, 1.190, 1.295, 1.335],
           [0.68, 0.772, 1.026, 1.097, 1.167, 1.202, 1.303, 1.366])
LEG_Z = ([0.0, 0.082, 0.462, 0.799, 0.90], [0.0, 0.078, 0.468, 0.772, 0.875])

# Left arm joints (x, y, z): source then target.
ARM_S = np.array([(0.127, 0.011, 1.211), (0.237, 0.016, 1.074), (0.327, -0.016, 0.890), (0.336, -0.015, 0.715)])
ARM_T = np.array([(0.127, -0.010, 1.248), (0.225, 0.003, 1.039), (0.321, -0.040, 0.853), (0.353, -0.058, 0.702)])
# Target arm thickness at (segment, t): (front width px, side depth px)
ARM_SIZE = [[(0.0, 33, 34), (0.4, 31, 30), (0.75, 30, 28), (1.0, 31, 26)],
            [(0.0, 31, 26), (0.45, 26, 21), (1.0, 19, 18)]]

HEAD_SETS = {27, 28, 29, 37, 44, 45, 47, 48}
ARM_SETS = {262, 263}
HAND_SETS = set(range(272, 287)) | {359}
LEG_SETS = {256, 257}
FOOT_SETS = {288} | set(range(316, 323))
TORSO_P, HEAD_P, ARM_P, HAND_P, LEG_P, FOOT_P = range(6)


def part_of(face_set):
    for part, sets in ((HEAD_P, HEAD_SETS), (ARM_P, ARM_SETS), (HAND_P, HAND_SETS),
                       (LEG_P, LEG_SETS), (FOOT_P, FOOT_SETS)):
        if face_set in sets:
            return part
    return TORSO_P


def smooth(values, edges, degree, rounds, amount=0.5):
    for _ in range(rounds):
        acc = np.zeros_like(values)
        np.add.at(acc, edges[:, 0], values[edges[:, 1]])
        np.add.at(acc, edges[:, 1], values[edges[:, 0]])
        values = values * (1 - amount) + amount * acc / degree[:, None]
    return values


def extents(pts, z, axis, band=0.014):
    for grow in (1, 2, 4, 8):
        sel = pts[np.abs(pts[:, 2] - z) < band * grow]
        if len(sel) >= 8:
            break
    return sel[:, axis].min(), sel[:, axis].max()


def fit_column(P, src_pts, z_map, rows, is_leg):
    """Slice-wise remap of a vertical part; P holds |x|, y, z."""
    zs_land, zt_land = z_map
    table = []
    for row in rows:
        zt = rz(row[0])
        zs = np.interp(zt, zt_land, zs_land)
        if is_leg:
            _, outer, inner, back, front = row
            tx0, tx1 = (FRONT_CX - inner) / PPM, (FRONT_CX - outer) / PPM
            sx0, sx1 = extents(src_pts, zs, 0)
        else:
            _, half, back, front = row
            tx0, tx1 = -half / PPM, half / PPM
            hi = np.abs(extents(src_pts, zs, 0)).max()
            sx0, sx1 = -hi, hi
        sy0, sy1 = extents(src_pts, zs, 1)
        table.append((zs, sx0, sx1, sy0, sy1, tx0, tx1, ry(front), ry(back)))
    t = np.array(sorted(table))
    col = lambda i, z: np.interp(z, t[:, 0], t[:, i])
    z = P[:, 2]
    sx0, sx1, sy0, sy1, tx0, tx1, ty0, ty1 = (col(i, z) for i in range(1, 9))
    out = np.empty_like(P)
    out[:, 0] = tx0 + (P[:, 0] - sx0) * (tx1 - tx0) / (sx1 - sx0)
    out[:, 1] = ty0 + (P[:, 1] - sy0) * (ty1 - ty0) / (sy1 - sy0)
    out[:, 2] = np.interp(z, zs_land, zt_land)
    return out


def frame(a, b):
    """Axis, in-plane normal and depth direction of a limb segment."""
    d = b - a
    length = np.linalg.norm(d)
    d = d / length
    depth = np.array((0.0, 1.0, 0.0)) - d * d[1]
    depth /= np.linalg.norm(depth)
    return d, np.cross(d, depth), depth, length


def fit_arm(P, arm_pts):
    results, dists = [], []
    for seg in range(2):
        a, b = ARM_S[seg], ARM_S[seg + 1]
        ta, tb = ARM_T[seg], ARM_T[seg + 1]
        d, n, dep, L = frame(a, b)
        td, tn, tdep, tL = frame(ta, tb)
        rel_src = arm_pts - a
        ts_src = rel_src @ d / L
        ratios = []
        for t, width, depth in ARM_SIZE[seg]:
            for grow in (1, 2, 4):
                sel = rel_src[np.abs(ts_src - np.clip(t, 0.08, 0.92)) < 0.08 * grow]
                if len(sel) >= 8:
                    break
            sw = np.ptp(sel @ n)
            sd = np.ptp(sel @ dep)
            # Front view measures horizontally, so correct for the arm's slant.
            ratios.append((t, width / PPM * abs(td[2]) / sw, depth / PPM / sd))
        ratios = np.array(ratios)
        rel = P - a
        t = rel @ d / L
        kn = np.interp(t, ratios[:, 0], ratios[:, 1])
        kd = np.interp(t, ratios[:, 0], ratios[:, 2])
        results.append(ta + np.outer(t * tL, td) + np.outer((rel @ n) * kn, tn) + np.outer((rel @ dep) * kd, tdep))
        dists.append(np.linalg.norm(rel - np.outer(np.clip(t, 0, 1) * L, d), axis=1))
    w = np.clip(0.5 + (dists[0] - dists[1]) / 0.03, 0, 1)[:, None]
    return results[0] * (1 - w) + results[1] * w


def rotation_between(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), a @ b
    k = np.array(((0, -v[2], v[1]), (v[2], 0, -v[0]), (-v[1], v[0], 0)))
    return np.eye(3) + k + k @ k / (1 + c)


def fit_hand(P):
    s0, s1, t0, t1 = ARM_S[2], ARM_S[3], ARM_T[2], ARM_T[3]
    scale = np.linalg.norm(t1 - t0) / np.linalg.norm(s1 - s0)
    return t0 + (P - s0) @ rotation_between(s1 - s0, t1 - t0).T * scale


def fit_head(P):
    s_origin = np.array((0.0, -0.028, 1.335))
    t_origin = np.array((0.0, ry(825.5), 1.366))
    Q = P.copy()
    # Shrink the ears towards their attachment before scaling the head.
    out = np.clip((np.abs(Q[:, 0]) - 0.082) / 0.012, 0, 1)
    ear = out * ((Q[:, 2] > 1.37) & (Q[:, 2] < 1.52) & (Q[:, 1] > -0.06))
    anchor = np.array((0.085, 0.005, 1.44))
    local = Q.copy()
    local[:, 0] = np.abs(local[:, 0])
    local -= anchor
    local[:, 0] *= np.sign(Q[:, 0] + 1e-9)
    Q -= local * (0.28 * ear)[:, None]
    return t_origin + (Q - s_origin) * np.array((0.90, 0.91, (1.61 - 1.366) / (1.614 - 1.335)))


def fit_foot(P):
    return P + np.array((0.089 - 0.068, 0.0, 0.0))


def evaluate(co, weights, groups):
    """Blend the per-part maps. Everything is computed on the +X side and mirrored."""
    side = np.where(co[:, 0] < 0, -1.0, 1.0)
    P = co.copy()
    P[:, 0] = np.abs(P[:, 0])
    maps = [fit_column(P, groups["torso"], TORSO_Z, TORSO, False), fit_head(P),
            fit_arm(P, groups["arm"]), fit_hand(P),
            fit_column(P, groups["leg"], LEG_Z, LEG, True), fit_foot(P)]
    out = sum(m * weights[:, i:i + 1] for i, m in enumerate(maps))
    out[:, 0] *= side
    out[np.abs(co[:, 0]) < 1e-5, 0] = 0.0
    return out


# Silhouette corrections, read from the sheet's mask. (pixel y, half width px)
# The sheet's smooth flare, eased by about 1 px where the outer hip read as too prominent.
HIP_WIDTH = [(280, 42.5), (286, 41.5), (292, 40.6), (298, 39.9), (304, 40.6), (310, 42), (316, 44.6),
             (322, 46.9), (328, 49.4), (334, 51.5), (340, 53.5), (346, 55.4), (352, 57.3), (358, 59.1),
             (364, 60.8), (370, 62.6), (376, 64.2), (382, 65.4), (388, 66.6), (394, 67), (410, 66.5),
             (430, 64.5)]
# Jaw and cheek taper: (height z, width factor). Smooth on purpose, so no ledges form.
JAW = ([1.335, 1.355, 1.385, 1.420, 1.460, 1.505], [1.0, 0.94, 0.89, 0.91, 0.96, 1.0])


def ramp(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def band_values(pts, z, axis):
    for grow in (1, 2, 4):
        sel = pts[np.abs(pts[:, 2] - z) < 0.01 * grow]
        if len(sel) >= 6:
            break
    return sel[:, axis]


def width_ratio(co, select, rows, z):
    """Reference / model half width at each height, linearly interpolated over `z`."""
    pts = np.abs(co[select])
    zs = np.array([rz(py) for py, _ in rows])
    ratio = np.array([half / PPM / band_values(pts, zr, 0).max() for zr, (_, half) in zip(zs, rows)])
    order = np.argsort(zs)
    return np.interp(z, zs[order], ratio[order])


def snap_hips(co, limbs):
    """Widen or narrow the outer side of the hips; the inner thighs stay put."""
    x, z = np.abs(co[:, 0]), co[:, 2]
    k = width_ratio(co, limbs < 0.5, HIP_WIDTH, z)
    window = ramp(0.66, 0.74, z) * (1 - ramp(0.98, 1.08, z)) * (1 - limbs)
    half = np.interp(z, *zip(*sorted((rz(py), w / PPM) for py, w in HIP_WIDTH)))
    outer = ramp(0.25, 0.9, x / half)
    co[:, 0] *= 1 + (k - 1) * window * outer


def soften_hips(co, limbs, amount=0.45):
    """Pull the hips' boxy corners in towards an elliptical cross-section.

    Points on the front, side and back extremes do not move, so both silhouettes hold.
    """
    body = limbs < 0.5
    zs = np.arange(0.70, 1.06, 0.01)
    dims = []
    for z in zs:
        sel = co[body & (np.abs(co[:, 2] - z) < 0.012)]
        dims.append((np.abs(sel[:, 0]).max(), sel[:, 1].min(), sel[:, 1].max()))
    dims = np.array(dims)
    padded = np.pad(dims, ((3, 3), (0, 0)), mode="edge")
    dims = np.stack([np.convolve(padded[:, i], np.ones(7) / 7, mode="valid") for i in range(3)], axis=1)

    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    half, front, back = (np.interp(z, zs, dims[:, i]) for i in range(3))
    centre = (front + back) / 2
    r = np.hypot(x / half, (y - centre) / ((back - front) / 2))
    # Only the front and sides: the buttocks are two lobes, not an ellipse.
    side = 1 - ramp(0.0, 0.05, y - centre)
    window = ramp(0.76, 0.83, z) * (1 - ramp(0.95, 1.03, z)) * (1 - limbs) * side
    shrink = 1 - np.clip(r - 1, 0, None) / np.maximum(r, 1) * amount * window
    co[:, 0] = x * shrink
    co[:, 1] = centre + (y - centre) * shrink


def taper_jaw(co, head_weight):
    co[:, 0] *= 1 + (np.interp(co[:, 2], *JAW) - 1) * head_weight


def rebuild_neck(source, fitted, edges, degree, rounds=400):
    """Re-solve the neck's displacement from the fitted head and torso around it."""
    x, y, z = np.abs(source[:, 0]), source[:, 1], source[:, 2]
    free = (z > 1.255) & (z < 1.355) & (x < 0.075) & ~((y < -0.08) & (z > 1.31))
    disp = fitted - source
    for _ in range(rounds):
        disp[free] = smooth(disp, edges, degree, 1, 1.0)[free]
    out = source + disp
    # The sheet's nape sits a little further back than the blend gives.
    back = ramp(-0.01, 0.04, y) * (1 - ramp(0.035, 0.065, x))
    out[:, 1] += 0.015 * ramp(1.25, 1.31, out[:, 2]) * (1 - ramp(1.355, 1.41, out[:, 2])) * back
    return out


def relax(co, edges, degree, mask, rounds):
    """Taubin smoothing (no shrinkage) limited to `mask`."""
    for _ in range(rounds):
        for amount in (0.5, -0.53):
            avg = smooth(co, edges, degree, 1, 1.0)
            co = co + (avg - co) * (amount * mask)[:, None]
    return co


def make(name, source, coords):
    old = bpy.data.objects.get(name)
    if old:
        bpy.data.objects.remove(old)
    obj = source.copy()
    obj.data = source.data.copy()
    obj.name = obj.data.name = name
    obj.parent = None
    obj.matrix_world.identity()
    obj.location = (0, 0, 0)
    obj.data.vertices.foreach_set("co", coords.astype(np.float32).ravel())
    obj.data.polygons.foreach_set("use_smooth", np.ones(len(obj.data.polygons), dtype=bool))
    obj.data.update()
    bpy.context.scene.collection.objects.link(obj)
    obj.hide_render = False
    source.hide_render = True
    source.hide_set(True)
    return obj


# Bust, per side (mirrored), read from the front and side of the sheet. Metres.
BUST_X, BUST_Z = 0.064, 1.154
BUST_HALF_WIDTH, BUST_ABOVE, BUST_BELOW = 0.053, 0.062, 0.047  # a teardrop: longer above
BUST_APEX_Y = -0.157
BUST_SPLAY = 0.22  # how far each dome points away from the midline


def bust_radius(x, z):
    """1 on the outline of either breast, below 1 inside it."""
    height = np.where(z > BUST_Z, BUST_ABOVE, BUST_BELOW)
    return np.hypot((np.abs(x) - BUST_X) / BUST_HALF_WIDTH, (z - BUST_Z) / height)


def onto_outline(vert, radius):
    """Slide a vertex in the front plane until it sits at `radius` around its breast."""
    side = 1.0 if vert.co.x > 0 else -1.0
    centre = np.array((side * BUST_X, BUST_Z))
    offset = np.array((vert.co.x, vert.co.z)) - centre
    offset *= radius / max(float(bust_radius(vert.co.x, vert.co.z)), 1e-6)
    vert.co.x, vert.co.z = centre + offset


def rebuild_bust(obj):
    """Give each breast a round edge loop, then shape two separate domes on the chest wall."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    faces = []
    for face in bm.faces:
        c = face.calc_center_median()
        if face.normal.y < -0.35 and abs(c.x) > 0.008 and bust_radius(c.x, c.z) < 1.0:
            faces.append(face)
    ring = bmesh.ops.inset_region(bm, faces=faces, thickness=0.006, use_even_offset=True)["faces"]

    inner = set(faces)
    disc = inner | set(ring)
    disc_verts = {v for f in disc for v in f.verts}
    inner_verts = {v for f in inner for v in f.verts}
    outer = [v for v in disc_verts if any(f not in disc for f in v.link_faces)]
    loop = [v for v in inner_verts if any(f not in inner for f in v.link_faces)]
    fixed = set(outer) | set(loop)
    for v in outer:
        onto_outline(v, 1.04)
    for v in loop:
        onto_outline(v, 0.86)

    # Even out the grid inside each loop and the faces just outside it.
    around = {e.other_vert(v) for v in outer for e in v.link_edges} - disc_verts
    around = [v for v in around if abs(v.co.x) > 1e-4]
    movable = [v for v in disc_verts if v not in fixed] + around
    for _ in range(60):
        moves = []
        for v in movable:
            nb = [e.other_vert(v).co for e in v.link_edges]
            moves.append((sum(n.x for n in nb) / len(nb), sum(n.z for n in nb) / len(nb)))
        for v, (x, z) in zip(movable, moves):
            v.co.x, v.co.z = x, z

    # Chest wall: the depth the surrounding surface would have without any breast.
    wall = [v for v in disc_verts if v not in set(outer)]
    for _ in range(400):
        depths = [sum(e.other_vert(v).co.y for e in v.link_edges) / len(v.link_edges) for v in wall]
        for v, y in zip(wall, depths):
            v.co.y = y

    apex_wall = float(np.mean([v.co.y for v in wall if bust_radius(v.co.x, v.co.z) < 0.3]))
    projection = apex_wall - BUST_APEX_Y
    for v in wall:
        r = float(bust_radius(v.co.x, v.co.z))
        # A long soft slope above, a tighter fold underneath.
        under = min(1.0, max(0.0, (BUST_Z - v.co.z) / BUST_BELOW + 0.5))
        lift = projection * max(0.0, 1.0 - r * r) ** (1.5 - 0.6 * under)
        v.co.y -= lift
        v.co.x += BUST_SPLAY * lift * (1.0 if v.co.x > 0 else -1.0)

    # Taubin smoothing over each breast and its surroundings; less under it, to keep the fold.
    region = {v: 1.0 for v in disc_verts | set(around)}
    for _ in range(2):
        for v in list(region):
            for e in v.link_edges:
                region.setdefault(e.other_vert(v), 0.5)
    for _ in range(14):
        for amount in (0.5, -0.53):
            moves = []
            for v, weight in region.items():
                nb = [e.other_vert(v).co for e in v.link_edges]
                avg = sum(nb, mathutils.Vector()) / len(nb)
                fold = 0.3 if v.co.z < BUST_Z - 0.6 * BUST_BELOW else 1.0
                moves.append((v, (avg - v.co) * (amount * weight * fold)))
            for v, step in moves:
                v.co += step
    for v in bm.verts:
        if abs(v.co.x) < 1e-5:
            v.co.x = 0.0

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def world_coords(obj):
    m = np.array(obj.matrix_world)
    co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]


def load_source():
    """Append the source body and eyes if needed, with the body centred on the origin."""
    if SOURCE not in bpy.data.objects:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        pattern = os.path.join(root, "assets", "human-base-meshes-bundle-*", "*.blend")
        bundles = sorted(glob.glob(pattern))
        if not bundles:
            raise SystemExit(f"Human Base Meshes bundle not found: {pattern}")
        with bpy.data.libraries.load(bundles[-1]) as (_, data):
            data.objects = [SOURCE, *EYES]
        for obj in data.objects:
            bpy.context.scene.collection.objects.link(obj)
    bpy.data.objects[SOURCE].location = (0, 0, 0)


def main():
    load_source()
    bpy.context.view_layer.update()
    body = bpy.data.objects[SOURCE]
    mesh = body.data
    co = world_coords(body)
    n = len(co)
    sets = mesh.attributes[".sculpt_face_set"].data

    weights = np.zeros((n, 6))
    for face in mesh.polygons:
        weights[list(face.vertices), part_of(sets[face.index].value)] += 1
    weights /= weights.sum(axis=1)[:, None]
    # The face sets for the jaw and mouth interior are shared with the neck: split by height.
    head = (co[:, 2] > 1.34) | ((co[:, 2] > 1.315) & (co[:, 1] < -0.085))
    weights[head] = 0
    weights[head, HEAD_P] = 1
    hard = weights.argmax(axis=1)

    edges = np.array([e.vertices for e in mesh.edges])
    degree = np.bincount(edges.ravel(), minlength=n).astype(float)
    weights = smooth(weights, edges, degree, 14)
    weights /= weights.sum(axis=1)[:, None]

    right_side = co[:, 0] >= -1e-5
    groups = {"torso": co[hard == TORSO_P], "arm": co[(hard == ARM_P) & right_side],
              "leg": co[(hard == LEG_P) & right_side]}

    fitted = evaluate(co, weights, groups)
    # Smooth the displacement, not the positions, so surface detail survives the seams.
    disp = smooth(fitted - co, edges, degree, 6)
    result = co + disp
    result[:, 2] -= result[:, 2].min()

    limbs = weights[:, ARM_P] + weights[:, HAND_P]
    result = rebuild_neck(co, result, edges, degree)
    taper_jaw(result, weights[:, HEAD_P])
    for _ in range(2):
        snap_hips(result, limbs)
    soften_hips(result, limbs)
    x, z = np.abs(result[:, 0]), result[:, 2]
    hips = ramp(0.72, 0.78, z) * (1 - ramp(0.98, 1.05, z)) * ramp(0.06, 0.11, x) * (1 - limbs)
    result = relax(result, edges, degree, hips, 60)
    result[np.abs(co[:, 0]) < 1e-5, 0] = 0.0
    rebuild_bust(make("ABS_Body", body, result))

    for eye_name, short in zip(EYES, ("ABS_Eye.L", "ABS_Eye.R")):
        eye = bpy.data.objects[eye_name]
        make(short, eye, fit_head(world_coords(eye)))


main()
if "--out" in sys.argv:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[sys.argv.index("--out") + 1]))
