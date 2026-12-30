"""Procedural Sri Lankan brass pahana (standing oil lamp), rendered with Blender Cycles.

  python pahana.py --out lamp.png --width 3840 --samples 512

Units are decimetres-ish; z is up; the camera looks from -y.
Tiers carry 6 + 4 + 3 + 2 = 15 unlit wicks. Wick tips are ray-cast against the scene to
prove they are visible, and their pixel positions are written next to the image.
"""
import argparse, json, math, os, time
import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage import measure

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--width", type=int, default=960)
ap.add_argument("--samples", type=int, default=64)
ap.add_argument("--quality", type=float, default=0.5, help="mesh density, 1 = final")
ap.add_argument("--crop", nargs="*", default=[], help="also render x0,y0,x1,y1 details (fractions from bottom-left) at --crop-width")
ap.add_argument("--crop-width", type=int, default=3840)
ap.add_argument("--flames", help="instead of the lamp, render the light cast by each flame into this folder")
ap.add_argument("--check", action="store_true", help="report wick and flame visibility, render nothing")
ap.add_argument("--light", action="store_true", help="bright silver room, transparent background with floor shadow")
A = ap.parse_args()
Q = A.quality
T0 = time.time()
rng = np.random.default_rng(7)

CAM_ELEV = 21.0          # degrees above horizontal
FRONT = -90 + 38         # lamp's front (cockerel) sits 38 deg off the camera axis
# (floor z, radius, wick angles measured from the camera axis)
TIERS = [
    (3.65, 2.30, [23 + 60 * k for k in range(6)]),
    (6.62, 1.76, [36 + 90 * k for k in range(4)]),
    (9.06, 1.31, [-20 + 120 * k for k in range(3)]),
    (11.14, 0.97, [68, 248]),
]
FLAME = 1.15             # flame size relative to the 10-wick lamp
if os.environ.get("PAHANA_TIERS"):          # try other spacings without editing the file
    TIERS = eval(os.environ["PAHANA_TIERS"])
SPOUT = 0.34


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ mesh helpers
def make_mesh(name, verts, faces, mat, cav=None):
    verts = np.asarray(verts, np.float32)
    faces = np.asarray(faces, np.int32)
    n, k = faces.shape
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(n * k)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(0, n * k, k, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(n, bool))
    me.update(calc_edges=True)
    me.materials.append(mat)
    if cav is not None:
        me.attributes.new('cav', 'FLOAT', 'POINT').data.foreach_set('value', np.asarray(cav, np.float32).ravel())
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def grid_faces(rows, cols):
    """Quads for a rows x cols grid that wraps around in the column direction."""
    i = np.arange(rows - 1)[:, None] * cols
    j = np.arange(cols)[None]
    j2 = (j + 1) % cols
    return np.stack([i + j, i + j2, i + cols + j2, i + cols + j], -1).reshape(-1, 4)


class Profile:
    """Lathe profile written the way a turner would: beads, coves, steps."""

    def __init__(self, r, z):
        self.p = [(r, z)]
        self.bands = []

    @property
    def r(self): return self.p[-1][0]
    @property
    def z(self): return self.p[-1][1]

    def curve(self, f, n=60):
        r0, z0 = self.p[-1]
        for t in np.linspace(0, 1, n + 1)[1:]:
            self.p.append(f(t, r0, z0))
        return self

    def to(self, r, z):
        return self.curve(lambda t, a, b: (a + (r - a) * t, b + (z - b) * t), 20)

    def up(self, h): return self.to(self.r, self.z + h)

    def bead(self, h, out, skew=1.0):
        return self.curve(lambda t, a, b: (a + out * math.sin(math.pi * t ** skew), b + h * t))

    def cove(self, h, inn): return self.bead(h, -inn)

    def ess(self, r, h):
        return self.curve(lambda t, a, b: (a + (r - a) * (0.5 - 0.5 * math.cos(math.pi * t)), b + h * t))

    def disc(self, out, h):
        """Thin sharp collar."""
        r = self.r
        return self.to(r + out, self.z + 0.02).bead(h, 0.025).to(r, self.z + 0.02)

    def band(self, fn, build):
        i = len(self.p) - 1
        build(self)
        self.bands.append((i, len(self.p) - 1, fn))
        return self

    def solve(self, ds, bevel=0.011):
        p = np.array(self.p, float)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        keep = np.r_[True, np.diff(s) > 1e-9]
        fine = np.arange(0, s[-1], 0.002)
        r = np.interp(fine, s[keep], p[keep, 0])
        z = np.interp(fine, s[keep], p[keep, 1])
        r = ndimage.gaussian_filter1d(r, bevel / 0.002, mode="nearest")
        z = ndimage.gaussian_filter1d(z, bevel / 0.002, mode="nearest")
        S = np.linspace(0, fine[-1], int(fine[-1] / ds) + 2)
        r, z = np.interp(S, fine, r), np.interp(S, fine, z)
        dr, dz = np.gradient(r), np.gradient(z)
        ln = np.hypot(dr, dz) + 1e-12
        return S, r, z, dz / ln, -dr / ln, [(s[a], s[b], fn) for a, b, fn in self.bands]


def lathe(name, prof, nth, ds, mat, warp=None):
    S, r, z, nr, nz, bands = prof.solve(ds / Q)
    nth = int(nth * Q)
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    D = np.zeros((len(S), nth))
    for s0, s1, fn in bands:
        m = (S >= s0) & (S <= s1)
        if m.any():
            t = (S[m] - s0) / (s1 - s0)
            D[m] += fn(th[None], t[:, None], r[m][:, None], s1 - s0)
    # recesses: how far a point sits below its carved surroundings
    k = max(2, 0.05 / (ds / Q))
    cav = np.clip((ndimage.gaussian_filter(D, k, mode=("nearest", "wrap")) - D) / 0.013, 0, 1)
    R = r[:, None] + D * nr[:, None]
    Z = z[:, None] + D * nz[:, None]
    if warp:
        R, Z = warp(R, Z, th[None])
    V = np.stack([R * np.cos(th), R * np.sin(th), Z], -1).reshape(-1, 3)
    return make_mesh(name, V, grid_faces(len(S), nth), mat, cav)


# ------------------------------------------------------------------ relief carving
def cell(th, n, phase=0.0):
    """Position inside a repeat, -1..1."""
    return ((th * n / (2 * np.pi) + phase) % 1.0) * 2 - 1


def petal(x, t):
    """One lotus petal (pala peti): wide at t=0, pointed at t=1."""
    w = np.clip(1 - np.clip(t, 0, 1) ** 2.6, 0, 1) ** 0.75 * (0.80 + 0.18 * np.sin(np.pi * np.clip(t * 1.25, 0, 1)))
    ins = w - np.abs(x)
    body = np.sqrt(np.clip(1 - (1 - np.clip(ins / 0.42, 0, 1)) ** 2, 0, 1))
    groove = np.exp(-((ins - 0.20) / 0.045) ** 2) * 0.30
    rib = np.exp(-(x / 0.06) ** 2) * smooth(0.95, 0.6, t) * 0.22
    return np.where(ins > 0, 0.18 + 0.82 * body - groove + rib, 0)


def petals(n, amp, tip_up=True):
    def fn(th, t, r, L):
        q = t if tip_up else 1 - t
        a = petal(cell(th, n), q / 0.90)
        b = petal(cell(th, n, 0.5), q) * 0.52
        return amp * np.maximum(a, b)
    return fn


def pearls(n):
    def fn(th, t, r, L):
        x = cell(th, n) * (np.pi * r / n)
        y = (t - 0.5) * L
        rad = np.minimum(L / 2, np.pi * r / n) * 0.93
        return np.sqrt(np.clip(rad ** 2 - x ** 2 - y ** 2, 0, None)) * 0.85
    return fn


def flutes(n, amp, twist):
    def fn(th, t, r, L):
        w = smooth(0, 0.12, t) * smooth(1, 0.88, t)
        return amp * w * (np.abs(np.sin(0.5 * n * (th + twist * t))) - 0.55)
    return fn


def vine_map(h=360, w=900):
    """One repeat of a liyawela scroll as a rounded height field."""
    im = Image.new("L", (w * 3, h), 0)
    d = ImageDraw.Draw(im)

    def stroke(pts, w0, w1):
        pts = np.asarray(pts, float)
        for k, (x, y) in enumerate(pts):
            q = (w0 + (w1 - w0) * k / len(pts)) / 2
            d.ellipse([x - q, y - q, x + q, y + q], fill=255)

    def leaf(x, y, ang, ln, wd):
        t = np.linspace(0, 1, 30)
        b = wd * np.sin(np.pi * t ** 0.75) * (1 - t * 0.3)
        bend = 0.22 * ln * t ** 2
        up = np.stack([t * ln, bend + b], -1)
        dn = np.stack([t * ln, bend - b], -1)[::-1]
        P = np.r_[up, dn]
        c, s = math.cos(ang), math.sin(ang)
        d.polygon([(x + c * a - s * b_, y + s * a + c * b_) for a, b_ in P], fill=255)

    amp = 0.33 * h
    for rep in range(-1, 4):
        ox = rep * w
        X = np.linspace(0, w, 1400)
        stroke(np.stack([ox + X, h / 2 + amp * np.sin(2 * np.pi * X / w)], -1), 24, 24)
        for half, sg in ((0.25, 1), (0.75, -1)):
            # a tendril leaves the stem and curls into the hollow of the wave, ending in a bud
            cx, cy = ox + half * w, h / 2 - sg * 0.17 * h
            a = np.linspace(0, 2 * np.pi * 1.2, 900)
            rad = 0.27 * h * (1 - 0.72 * a / a[-1])
            stroke(np.stack([cx - 1.25 * rad * np.cos(a), cy + sg * rad * np.sin(a)], -1), 21, 14)
            d.ellipse([cx - 21, cy - 21, cx + 21, cy + 21], fill=255)
            f = -sg   # leaves fan out from the outside of the curl and along the stem
            for x, y, ang, ln, wd in ((cx - 0.31 * h, cy, math.pi + 0.5 * f, 92, 25),
                                      (cx + 0.33 * h, cy, -0.5 * f, 92, 25),
                                      (cx + 0.22 * h, cy + f * 0.20 * h, 0.55 * f, 80, 21),
                                      (cx - 0.22 * h, cy + f * 0.20 * h, math.pi - 0.55 * f, 80, 21)):
                leaf(x, y, ang, ln, wd)
    m = np.asarray(im)[:, w:2 * w] > 127
    m3 = np.concatenate([m, m, m], 1)
    e = ndimage.distance_transform_edt(m3)[:, w:2 * w]
    e = np.sqrt(np.clip(1 - (1 - np.clip(e / 15, 0, 1)) ** 2, 0, 1))
    return ndimage.gaussian_filter(e, 2.0, mode=("nearest", "wrap"))


VINE = vine_map()


def vine(n, amp):
    def fn(th, t, r, L):
        h, w = VINE.shape
        u = ((th * n / (2 * np.pi)) % 1.0) * w
        v = (1 - np.clip((t - 0.04) / 0.92, 0, 1)) * (h - 1)
        u, v = np.broadcast_arrays(u, v)
        return amp * ndimage.map_coordinates(VINE, [v, u], order=1, mode="grid-wrap")
    return fn


# ------------------------------------------------------------------ materials
def nodes_of(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree, m.node_tree.nodes, m.node_tree.links


def ramp(nt, src, stops):
    n = nt.nodes.new("ShaderNodeValToRGB")
    el = n.color_ramp.elements
    while len(el) < len(stops):
        el.new(0.5)
    for e, (p, c) in zip(el, stops):
        e.position = p
        e.color = (*c, 1) if len(c) == 3 else c
    nt.links.new(src, n.inputs[0])
    return n.outputs[0]


def noise(nt, vec, scale, detail=4, rough=0.55, stretch=(1, 1, 1)):
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = stretch
    nt.links.new(vec, mp.inputs[0])
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    nt.links.new(mp.outputs[0], n.inputs["Vector"])
    return n.outputs["Fac"]


def math_node(nt, op, a, b):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    for i, v in enumerate((a, b)):
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs[0]


def mix_col(nt, fac, a, b, mode="MIX"):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    n.blend_type = mode
    for sock, v in ((n.inputs[0], fac), (n.inputs[6], a), (n.inputs[7], b)):
        if isinstance(v, (int, float)):
            sock.default_value = v
        elif isinstance(v, tuple):
            sock.default_value = (*v, 1)
        else:
            nt.links.new(v, sock)
    return n.outputs[2]


def brass():
    m, nt, N, L = nodes_of("AntiqueBrass")
    b = N["Principled BSDF"]
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    geo = N.new("ShaderNodeNewGeometry")
    at = N.new("ShaderNodeAttribute")
    at.attribute_name = "cav"
    cloud = noise(nt, co, 1.7, 6, 0.6)
    fine = noise(nt, co, 14, 5, 0.65)
    speck = noise(nt, co, 55, 3, 0.6)
    # warm variation in the alloy, then tarnish settled in the recesses
    col = ramp(nt, cloud, [(0.32, (0.70, 0.445, 0.150)), (0.68, (0.86, 0.610, 0.255))])
    cav = ramp(nt, at.outputs["Fac"], [(0.08, (0, 0, 0)), (0.90, (0.95,) * 3)])
    pt = ramp(nt, geo.outputs["Pointiness"], [(0.455, (1, 1, 1)), (0.500, (0, 0, 0))])
    grime = math_node(nt, "MULTIPLY", math_node(nt, "MAXIMUM", cav, pt),
                      ramp(nt, fine, [(0.25, (0.55,) * 3), (0.7, (0.95,) * 3)]))
    col = mix_col(nt, grime, col, (0.115, 0.050, 0.014))
    spots = ramp(nt, speck, [(0.66, (0, 0, 0)), (0.76, (0.45,) * 3)])
    col = mix_col(nt, spots, col, (0.36, 0.18, 0.05))
    L.new(col, b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = 1.0
    rough = math_node(nt, "ADD", ramp(nt, cloud, [(0.3, (0.15,) * 3), (0.7, (0.25,) * 3)]),
                      math_node(nt, "MULTIPLY", fine, 0.09))
    rough = math_node(nt, "ADD", rough, math_node(nt, "MULTIPLY", grime, 0.28))
    L.new(rough, b.inputs["Roughness"])
    # lathe marks, hand-polishing hairlines, slight casting unevenness
    turn = noise(nt, co, 1.0, 3, 0.7, (0.25, 0.25, 60))
    hair = noise(nt, co, 9, 2, 0.5, (1, 14, 1.5))
    dent = noise(nt, co, 3.2, 2, 0.5)
    h = math_node(nt, "ADD", math_node(nt, "MULTIPLY", turn, 0.0020), math_node(nt, "MULTIPLY", hair, 0.0012))
    h = math_node(nt, "ADD", h, math_node(nt, "MULTIPLY", dent, 0.016))
    h = math_node(nt, "ADD", h, math_node(nt, "MULTIPLY", speck, 0.0007))
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.65
    bp.inputs["Distance"].default_value = 1.0
    L.new(h, bp.inputs["Height"])
    L.new(bp.outputs[0], b.inputs["Normal"])
    return m


def oil():
    m, nt, N, L = nodes_of("CoconutOil")
    N.remove(N["Principled BSDF"])
    tr = N.new("ShaderNodeBsdfTransparent")
    tr.inputs[0].default_value = (0.985, 0.87, 0.60, 1)
    gl = N.new("ShaderNodeBsdfGlossy")
    gl.inputs["Roughness"].default_value = 0.02
    fr = N.new("ShaderNodeFresnel")
    fr.inputs[0].default_value = 1.47
    mx = N.new("ShaderNodeMixShader")
    L.new(fr.outputs[0], mx.inputs[0])
    L.new(tr.outputs[0], mx.inputs[1])
    L.new(gl.outputs[0], mx.inputs[2])
    L.new(mx.outputs[0], N["Material Output"].inputs[0])
    return m


def cotton():
    m, nt, N, L = nodes_of("CottonWick")
    b = N["Principled BSDF"]
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    L.new(ramp(nt, noise(nt, co, 9, 4), [(0.3, (0.80, 0.72, 0.58)), (0.7, (0.93, 0.89, 0.80))]), b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.9
    b.inputs["Sheen Weight"].default_value = 0.35
    b.inputs["Subsurface Weight"].default_value = 0.25
    b.inputs["Subsurface Scale"].default_value = 0.03
    return m


def stage_mat():
    m, nt, N, L = nodes_of("CharcoalStage")
    b = N["Principled BSDF"]
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    cl = noise(nt, co, 0.22, 6, 0.6)
    L.new(ramp(nt, cl, [(0.3, (0.011, 0.0105, 0.010)), (0.7, (0.019, 0.0175, 0.016))]), b.inputs["Base Color"])
    L.new(ramp(nt, noise(nt, co, 0.9, 7, 0.65), [(0.3, (0.27,) * 3), (0.7, (0.40,) * 3)]), b.inputs["Roughness"])
    # faint charcoal glow behind the lamp, continuous across floor and wall
    win = N.new("ShaderNodeTexCoord").outputs["Window"]
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (-0.5 * 1.25, -0.56 * 1.15, 0)
    mp.inputs["Scale"].default_value = (1.25, 1.15, 0)
    L.new(win, mp.inputs[0])
    gr = N.new("ShaderNodeTexGradient")
    gr.gradient_type = "SPHERICAL"
    L.new(mp.outputs[0], gr.inputs[0])
    lp = N.new("ShaderNodeLightPath")
    sm = math_node(nt, "POWER", gr.outputs["Fac"], 1.7)
    L.new(math_node(nt, "MULTIPLY", sm, lp.outputs["Is Camera Ray"]), b.inputs["Emission Strength"])
    b.inputs["Emission Color"].default_value = (0.027, 0.0235, 0.0205, 1)
    return m


# ------------------------------------------------------------------ lamp parts
def build_base(mat):
    p = Profile(2.02, 0.0)
    p.to(2.12, 0.03).bead(0.15, 0.05).to(2.06, 0.20)
    p.band(pearls(104), lambda q: q.up(0.115))
    p.to(1.98, 0.335).up(0.03)
    p.band(petals(36, 0.055, False), lambda q: q.ess(1.66, 0.30))
    p.to(1.62, 0.70).bead(0.09, 0.05).to(1.56, 0.81)
    p.band(vine(9, 0.062), lambda q: q.up(0.44))
    p.to(1.61, 1.26).bead(0.08, 0.045).to(1.50, 1.36)
    p.band(pearls(96), lambda q: q.up(0.085))
    p.to(1.42, 1.46)
    p.band(petals(18, 0.075, False),
           lambda q: q.curve(lambda t, a, b: (0.50 + (a - 0.50) * math.cos(t * math.pi / 2) ** 0.92,
                                              b + 0.66 * math.sin(t * math.pi / 2)), 90))
    p.to(0.40, p.z + 0.02)
    return lathe("Base", p, 2000, 0.0062, mat), p.z


def build_stem(z0, mat):
    p = Profile(0.42, z0 - 0.04)

    def section(top, r, flare, npet, spiral):
        """Turned knops, fluted vase, then a lotus calyx that carries the tray."""
        H = top - p.z
        u = H / 1.42
        p.bead(0.10 * u, 0.09).to(r, p.z + 0.02).cove(0.13 * u, 0.05).disc(0.13, 0.05 * u)
        p.band(flutes(14, 0.050, spiral), lambda q: q.bead(0.42 * u, 0.20, 0.80))
        p.disc(0.09, 0.04 * u)
        p.band(pearls(int(2 * math.pi * (r + 0.02) / 0.085)), lambda q: q.up(0.085 * u))
        p.disc(0.13, 0.05 * u).cove(0.13 * u, 0.045).bead(0.09 * u, 0.08)
        left = top - p.z
        p.band(petals(npet, 0.050, True),
               lambda q: q.curve(lambda t, a, b: (a + (flare - a) * t ** 1.9, b + left * math.sin(t * math.pi / 2) ** 0.9), 70))

    def mound(floor, r1, h, npet):
        """Lotus rising from the tray floor."""
        p.to(0.22, p.z + 0.005).to(0.22, floor - 0.02).to(r1, floor)
        p.band(pearls(int(2 * math.pi * r1 / 0.10)), lambda q: q.up(0.10))
        p.band(petals(npet, 0.045, False), lambda q: q.ess(0.27, h))

    # per tier: stem radius, calyx flare, petals, flute twist, then the lotus mound's radius, height, petals
    shape = [(0.30, 0.86, 16, 1.5, 0.60, 0.26, 14), (0.27, 0.68, 14, -1.5, 0.48, 0.22, 12),
             (0.23, 0.52, 12, 1.5, 0.40, 0.18, 10), (0.20, 0.42, 10, -1.5, 0.34, 0.16, 9)]
    for (z, _, _), (rs, flare, npet, twist, rm, hm, nm) in zip(TIERS, shape):
        section(z, rs, flare, npet, twist)
        mound(z + 0.10, rm, hm, nm)
    # pedestal for the cockerel
    p.bead(0.08, 0.06).to(0.17, p.z + 0.02).cove(0.09, 0.03).disc(0.08, 0.035)
    p.band(petals(10, 0.038, True), lambda q: q.ess(0.36, 0.20))
    p.bead(0.06, 0.03)
    zt = p.z
    p.to(0.02, zt + 0.012)
    return lathe("Stem", p, 960, 0.0060, mat), zt


def spout_gain(th, R, angles):
    """1 at a wick spout, 0 between: a softly pointed lip."""
    g = np.zeros_like(th)
    half = 0.36 / R
    for a in angles:
        d = np.abs((th - math.radians(a) + np.pi) % (2 * np.pi) - np.pi)
        x = np.sqrt((d / half) ** 2 + 0.006) - 0.077
        g = np.maximum(g, np.clip(1 - x, 0, 1) ** 1.75)
    return g


def world_angles(angles):
    return [a - 90 for a in angles]   # camera sits on -y


def build_tray(i, z, R, angles, mat, oil_mat):
    ang = world_angles(angles)

    def warp(r, zz, th):
        g = spout_gain(th, R, ang)
        w = smooth(0.58 * R, 0.97 * R, r)
        return r + SPOUT * g * w, zz - 0.060 * g * w * smooth(z + 0.12, z + 0.34, zz)

    p = Profile(0.25, z - 0.012)
    p.to(0.62 * R, z - 0.012)
    p.bead(0.05, 0.03).to(0.66 * R, z + 0.035)
    p.curve(lambda t, a, b: (a + (R - 0.07 - a) * math.sin(t * math.pi / 2), b + 0.10 * (1 - math.cos(t * math.pi / 2))))
    p.bead(0.035, 0.03)
    p.band(petals(int(R * 42), 0.034, True), lambda q: q.to(R - 0.01, q.z + 0.17))
    p.curve(lambda t, a, b: (R - 0.045 + 0.062 * math.cos(math.pi * t - 0.5), b + 0.03 + 0.055 * math.sin(math.pi * t)), 50)
    p.curve(lambda t, a, b: (a - 0.13 * t, b + (z + 0.105 - b) * math.sin(t * math.pi / 2)), 40)
    for k in range(3):
        q = R * (0.80 - 0.13 * k)
        p.to(q, z + 0.10).to(q - 0.02, z + 0.115).to(q - 0.05, z + 0.10)
    p.to(0.24, z + 0.095)
    lathe(f"Tier_{i + 1}", p, 1500 if i == 0 else 1200, 0.0062, mat, warp)

    # oil pooled in the tray, following the spouts
    nth, nr = 720, 40
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)[None]
    rr = np.linspace(0.2, R - 0.115, nr)[:, None] * np.ones((1, nth))
    r2, _ = warp(rr, np.full_like(rr, z), th)
    V = np.stack([r2 * np.cos(th), r2 * np.sin(th), np.full_like(r2, z + 0.185)], -1).reshape(-1, 3)
    make_mesh(f"Oil_{i + 1}", V, grid_faces(nr, nth)[:, ::-1], oil_mat)


def tube(path, rad, sides):
    path = np.asarray(path, float)
    T = np.gradient(path, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    ref = np.array([0.31, 0.17, 0.93]) if abs(T[0, 2]) < 0.8 else np.array([0.93, 0.31, 0.17])
    N = np.empty_like(T)
    n = np.cross(T[0], ref)
    for k in range(len(T)):
        n = n - T[k] * n.dot(T[k])
        n /= np.linalg.norm(n) + 1e-12
        N[k] = n
    B = np.cross(T, N)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    rad = np.broadcast_to(rad, len(path))[:, None, None]
    V = path[:, None] + rad * (np.cos(a)[None, :, None] * N[:, None] + np.sin(a)[None, :, None] * B[:, None])
    return V.reshape(-1, 3), grid_faces(len(path), sides)


def build_wick(idx, z, R, ang, mat):
    """Three twisted cotton strands lying in the oil, over the spout, tip standing up."""
    a = math.radians(ang)
    er, et = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
    ez = np.array([0, 0, 1.0])
    lip, lipz = R + SPOUT - 0.05, z + 0.355
    ctl = np.array([[0.50 * R, z + 0.19], [0.72 * R, z + 0.185], [0.90 * R, z + 0.215], [lip - 0.10, lipz + 0.045],
                    [lip + 0.015, lipz + 0.115], [lip + 0.035, lipz + 0.25], [lip + 0.02, lipz + 0.40]])
    from scipy.interpolate import CubicSpline
    u = np.r_[0, np.cumsum(np.hypot(*np.diff(ctl, axis=0).T))]
    s = np.linspace(0, u[-1], 170)
    c2 = CubicSpline(u, ctl)(s)
    side = 0.035 * np.sin(s * 3.1 + idx) * smooth(u[-1], u[-1] * 0.6, s)
    mid = c2[:, :1] * er + side[:, None] * et + c2[:, 1:] * ez
    T = np.gradient(mid, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    B = np.cross(T, et)
    N = np.cross(B, T)
    Vs, Fs, off = [], [], 0

    def add(v, f):
        nonlocal off
        Vs.append(v)
        Fs.append(f + off)
        off += len(v)

    end = smooth(u[-1], u[-1] - 0.12, s)
    for k in range(3):
        ph = 2 * np.pi * (s / 0.23 + k / 3)
        hr = 0.028 + 0.008 * (1 - end)
        add(*tube(mid + (hr * np.cos(ph))[:, None] * N + (hr * np.sin(ph))[:, None] * B, 0.030 * (0.35 + 0.65 * end), 12))
    # loose fibres along the twist and a frayed tip
    for k in range(int(260 * max(Q, 0.4))):
        tip = k % 4 == 0
        j = rng.integers(158, 169) if tip else rng.integers(60, 166)
        q = rng.uniform(0, 2 * np.pi)
        out = math.cos(q) * N[j] + math.sin(q) * B[j]
        ln = rng.uniform(0.05, 0.11) if tip else rng.uniform(0.025, 0.07)
        dr = (T[j] * rng.uniform(0.8, 1.6) + out * rng.uniform(0.1, 0.6)) if tip else (out * 0.6 + T[j] * rng.uniform(-0.6, 1))
        t = np.linspace(0, 1, 6)[:, None]
        curl = rng.normal(0, 0.3, 3)
        add(*tube(mid[j] + out * (0.016 if tip else 0.046) + ln * (dr * t + curl * t ** 2), 0.0028 if tip else 0.0017, 4))
    make_mesh(f"Wick_{idx:02d}", np.concatenate(Vs), np.concatenate(Fs), mat)
    return mid


# ------------------------------------------------------------------ cockerel (kukula)
def cockerel(mat, zbase):
    h = 0.0125 if Q < 0.8 else 0.0075
    import hashlib, inspect, tempfile
    key = hashlib.sha1((inspect.getsource(cockerel) + str(h)).encode()).hexdigest()[:12]
    cache = os.path.join(tempfile.gettempdir(), f"pahana_cockerel_{key}.npz")
    if os.path.exists(cache):
        c = np.load(cache)
        return place_cockerel(c["v"], c["t"], mat, zbase)
    lo, hi = np.array([-1.12, -0.42, -0.03]), np.array([0.68, 0.42, 1.56])
    ax = [np.arange(l, u, h, dtype=np.float32) for l, u in zip(lo, hi)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")

    def cone(a, b, r0, r1, sy=1.0):
        """Tapered capsule; sy < 1 flattens it sideways about its own mid-plane."""
        a, b = np.array(a, float), np.array(b, float)
        yc = a[1]
        d = (b - a) * [1, 1 / sy, 1]
        px, py, pz = X - a[0], (Y - yc) / sy, Z - a[2]
        t = np.clip((px * d[0] + py * d[1] + pz * d[2]) / (d @ d), 0, 1)
        return (np.sqrt((px - t * d[0]) ** 2 + (py - t * d[1]) ** 2 + (pz - t * d[2]) ** 2) - (r0 + (r1 - r0) * t)) * (sy if sy < 1 else 1)

    def smin(a, b, k):
        q = np.clip(k - np.abs(a - b), 0, None) / k
        return np.minimum(a, b) - q * q * k * 0.25

    # body, breast, neck, head
    f = cone((-0.27, 0, 0.70), (0.10, 0, 0.62), 0.17, 0.245)
    f = smin(f, cone((0.10, 0, 0.62), (0.21, 0, 0.74), 0.24, 0.20), 0.10)
    f = smin(f, cone((0.20, 0, 0.76), (0.30, 0, 1.02), 0.185, 0.115), 0.12)
    f = smin(f, cone((0.30, 0, 1.02), (0.33, 0, 1.18), 0.112, 0.098), 0.06)
    # hackle feathers on the neck, scale feathers on the breast
    phi = np.arctan2(Y, (X - 0.18 - 0.42 * np.clip(Z - 0.75, 0, 0.45)))
    hack = np.abs(np.sin(phi * 8 + 2.2 * np.sin(Z * 26))) - 0.5
    f = f - 0.013 * hack * smooth(0.74, 0.84, Z) * smooth(1.14, 1.05, Z) * smooth(-0.02, 0.06, X)
    row = np.floor(X / 0.075)
    fx = X / 0.075 - row
    fy = (np.arctan2(Y, Z - 0.62) * 0.25 / 0.075 + 0.5 * (row % 2)) % 1.0 - 0.5
    scale = np.clip(1 - np.sqrt((fx - 0.15) ** 2 + (fy * 1.5) ** 2), 0, 1)
    f = f - 0.018 * scale * smooth(0.86, 0.76, Z) * smooth(0.36, 0.44, Z)
    f = smin(f, cone((0.325, 0, 1.19), (0.365, 0, 1.20), 0.105, 0.088), 0.04)
    f = smin(f, cone((0.43, 0, 1.205), (0.575, 0, 1.165), 0.055, 0.010), 0.03)
    for sg in (-1, 1):
        f = smin(f, cone((0.415, sg * 0.030, 1.12), (0.425, sg * 0.036, 1.03), 0.024, 0.044, 0.6), 0.015)
        eye = np.sqrt((X - 0.385) ** 2 + (Y - sg * 0.083) ** 2 + (Z - 1.225) ** 2)
        f = np.minimum(f, np.maximum(eye - 0.026, -(eye - 0.012)))
    # comb
    for x0, x1, zt, r in ((0.43, 0.475, 1.345, 0.022), (0.385, 0.405, 1.415, 0.026), (0.33, 0.325, 1.44, 0.028),
                          (0.275, 0.245, 1.41, 0.026), (0.23, 0.175, 1.335, 0.024)):
        f = smin(f, cone((x0, 0, 1.25), (x1, 0, zt), 0.050, r * 0.6, 0.55), 0.018)
    # wings with layered quills
    for sg in (-1, 1):
        wx, wz = X + 0.06, Z - 0.67 + 0.10 * (X + 0.06)
        e = np.sqrt((wx / 0.34) ** 2 + ((np.abs(Y) - 0.185) / 0.085) ** 2 + (wz / 0.175) ** 2)
        w = (e - 1) * 0.085
        quill = np.abs(np.sin((wz + 0.45 * (wx + 0.3) ** 2) * 62))
        cov = np.clip(1 - np.sqrt(((wx * 11) % 1 - 0.3) ** 2 + (((wz * 13) + 0.5 * np.floor(wx * 11)) % 1 - 0.5) ** 2 * 1.6), 0, 1)
        w = w - 0.011 * np.where(wx < 0.05, quill, cov * 1.2)
        f = smin(f, np.where(Y * sg > 0, w, 9), 0.018)
    # sickle tail
    tail = [((-0.30, 0.80), (-0.42, 1.36), (-0.88, 1.52), (-1.02, 0.86), 0.070, 0.0),
            ((-0.32, 0.77), (-0.48, 1.22), (-0.84, 1.32), (-0.93, 0.76), 0.066, 0.045),
            ((-0.32, 0.77), (-0.48, 1.22), (-0.84, 1.32), (-0.93, 0.76), 0.066, -0.045),
            ((-0.34, 0.73), (-0.52, 1.06), (-0.76, 1.10), (-0.82, 0.66), 0.062, 0.080),
            ((-0.34, 0.73), (-0.52, 1.06), (-0.76, 1.10), (-0.82, 0.66), 0.062, -0.080),
            ((-0.34, 0.69), (-0.52, 0.90), (-0.66, 0.90), (-0.70, 0.58), 0.056, 0.105),
            ((-0.34, 0.69), (-0.52, 0.90), (-0.66, 0.90), (-0.70, 0.58), 0.056, -0.105)]
    for P0, P1, P2, P3, r, y in tail:
        P = np.array([P0, P1, P2, P3])
        n = 18
        t = np.linspace(0, 1, n)[:, None]
        C = (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3]
        rad = r * (0.75 + 0.45 * np.sin(np.pi * t[:, 0] ** 0.8)) * np.where(t[:, 0] > 0.75, 1 - (t[:, 0] - 0.75) * 3.0, 1)
        g = None
        for k in range(n - 1):
            q = cone((C[k, 0], y, C[k, 1]), (C[k + 1, 0], y, C[k + 1, 1]), rad[k], rad[k + 1], 0.55)
            g = q if g is None else np.minimum(g, q)
        # central quill line: thin raised rib along the curve
        rib = None
        for k in range(n - 1):
            q = cone((C[k, 0], y, C[k, 1]), (C[k + 1, 0], y, C[k + 1, 1]), 0.012, 0.012, 1.0)
            rib = q if rib is None else np.minimum(rib, q)
        side = np.abs(Y - y) > rad.max() * 0.25
        g = g - np.where(side, 0.010 * smooth(0.055, 0.0, np.abs(rib - 0.012)), 0)
        f = smin(f, g, 0.022)
    # legs and feet on a small round plinth
    for sg in (-1, 1):
        y = sg * 0.10
        f = smin(f, cone((-0.02, y, 0.50), (0.00, y, 0.30), 0.115, 0.052), 0.05)
        f = smin(f, cone((0.00, y, 0.30), (0.03, y, 0.05), 0.040, 0.036), 0.03)
        f = smin(f, cone((-0.01, y, 0.17), (-0.085, y, 0.19), 0.022, 0.008), 0.02)
        for q in (-0.5, 0, 0.5, math.pi):
            ln = 0.17 if abs(q) < 1 else 0.10
            f = smin(f, cone((0.03, y, 0.045), (0.03 + ln * math.cos(q), y + ln * math.sin(q), 0.022), 0.032, 0.016), 0.02)
    pl = np.maximum(np.sqrt((X - 0.0) ** 2 + Y ** 2) - 0.30, np.abs(Z - 0.0) - 0.022)
    f = smin(f, pl, 0.02)
    f = ndimage.gaussian_filter(f.astype(np.float32), 0.7)
    v, t, _, _ = measure.marching_cubes(f, 0.0, spacing=(h, h, h))
    v += lo
    np.savez(cache, v=v, t=t)
    return place_cockerel(v, t, mat, zbase)


def place_cockerel(v, t, mat, zbase):
    a = math.radians(FRONT)
    sc = 1.25
    V = np.stack([math.cos(a) * v[:, 0] - math.sin(a) * v[:, 1],
                  math.sin(a) * v[:, 0] + math.cos(a) * v[:, 1], v[:, 2]], -1) * sc + [0, 0, zbase + 0.015]
    ob = make_mesh("Cockerel", V, t[:, ::-1], mat)
    return ob, V[:, 2].max()


# ------------------------------------------------------------------ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
MB, MO, MC, MS = brass(), oil(), cotton(), stage_mat()

_, zb = build_base(MB)
_, zt = build_stem(zb, MB)
wicks, idx = [], 0
for i, (z, R, angs) in enumerate(TIERS):
    build_tray(i, z, R, angs, MB, MO)
    for a in world_angles(angs):
        idx += 1
        wicks.append((idx, i + 1, build_wick(idx, z, R, a, MC)))
assert len(wicks) == 15
log("lamp built")
_, top = cockerel(MB, zt)
log(f"cockerel built, lamp height {top:.2f}")

# seamless charcoal sweep
y = np.r_[np.linspace(-60, 26, 40), 26 + 14 * np.sin(np.linspace(0, np.pi / 2, 30)), np.full(8, 40)]
zz = np.r_[np.zeros(40), 14 - 14 * np.cos(np.linspace(0, np.pi / 2, 30)), np.linspace(16, 60, 8)]
x = np.linspace(-80, 80, 3)
V = np.array([[a, b, c] for b, c in zip(y, zz) for a in x])
F = [[r * 3 + c, r * 3 + c + 1, (r + 1) * 3 + c + 1, (r + 1) * 3 + c] for r in range(len(y) - 1) for c in range(2)]
make_mesh("Stage", V, F, MS)


def area(name, loc, target, w, h, power, col, cam=False, spread=180):
    l = bpy.data.lights.new(name, "AREA")
    l.shape, l.size, l.size_y, l.energy, l.color = "RECTANGLE", w, h, power, col
    l.spread = math.radians(spread)
    o = bpy.data.objects.new(name, l)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    o.visible_camera = cam
    sc.collection.objects.link(o)
    return o


C = (0, 0, 6.6)
area("Key", (-10, -9, 11), C, 4, 9, 3000, (1.0, 0.85, 0.65))
area("RimRight", (10, 5, 7), C, 1.6, 11, 1700, (1.0, 0.78, 0.52))
area("RimLeft", (-9, 8, 8), C, 1.6, 10, 1200, (1.0, 0.80, 0.56))
area("StripFront", (6.5, -13, 5), C, 0.8, 10, 620, (1.0, 0.86, 0.68))
area("Top", (0, 1, 19), C, 7, 7, 1300, (1.0, 0.86, 0.66))
area("LowBounce", (-3, -12, 1.2), (0, 0, 2.5), 9, 1.6, 170, (1.0, 0.66, 0.36))

# the strips shape the metal only; on the glossy floor they would read as stray glare
only = bpy.data.collections.new("LampOnly")
for o in sc.objects:
    if o.type == "MESH" and o.name != "Stage":
        only.objects.link(o)
for n in ("Key", "RimRight", "RimLeft", "StripFront", "LowBounce"):
    bpy.data.objects[n].light_linking.receiver_collection = only

w = bpy.data.worlds.new("World")
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.030, 0.024, 0.018, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.5

if A.light:
    # a pale studio: broken-up silver surroundings keep contrast in the brass
    nt = w.node_tree
    n = noise(nt, nt.nodes.new("ShaderNodeTexCoord").outputs["Generated"], 1.6, 3, 0.55, (1, 1, 0.55))
    nt.links.new(ramp(nt, n, [(0.36, (0.035, 0.028, 0.026)), (0.50, (0.34, 0.31, 0.32)), (0.66, (1.0, 0.95, 0.93))]),
                 nt.nodes["Background"].inputs[0])
    nt.nodes["Background"].inputs[1].default_value = 0.85
    st = bpy.data.materials.new("SilverStage")
    st.use_nodes = True
    st.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.50, 0.48, 0.51, 1)
    st.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.55
    stage = bpy.data.objects["Stage"]
    stage.data.materials.clear()
    stage.data.materials.append(st)
    stage.is_shadow_catcher = not A.flames
    sc.render.film_transparent = not A.flames
    for n, k in (("Key", 1.15), ("RimRight", 0.9), ("RimLeft", 0.9), ("StripFront", 1.3), ("Top", 0.9), ("LowBounce", 1.0)):
        bpy.data.lights[n].energy *= k
    # yellower gold, and oil-soaked wicks that stand out against a pale background
    for mat, tint in ((MB, (1.04, 1.13, 1.16)), (MC, (0.66, 0.47, 0.27))):
        for nd in mat.node_tree.nodes:
            if nd.type == "VALTORGB" and max(nd.color_ramp.elements[-1].color[:3]) - min(nd.color_ramp.elements[-1].color[:3]) > 0.05:
                for el in nd.color_ramp.elements:
                    el.color = [min(1, a * b) for a, b in zip(el.color[:3], tint)] + [1]

cam_d = bpy.data.cameras.new("Camera")

cam = bpy.data.objects.new("Camera", cam_d)
sc.collection.objects.link(cam)
sc.camera = cam
cam_d.lens, cam_d.sensor_width = 85, 36
dist, e = 77.5, math.radians(CAM_ELEV)
tgt = Vector((0, 0, 6.68))
cam.location = tgt + Vector((0, -dist * math.cos(e), dist * math.sin(e)))
cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
cam_d.clip_end = 400
K = 61 / dist * FLAME                                      # flame and mask sizes as fractions of image width
FH, MW, MH = 0.0245 * K, 0.030 * K, 0.045 * K
cam_d.dof.use_dof = True
cam_d.dof.focus_distance = dist - 1.0
cam_d.dof.aperture_fstop = 0.50   # scene is ~10x life size, so this is a mild falloff

r = sc.render
r.engine = "CYCLES"
r.resolution_x, r.resolution_y = A.width, A.width * 9 // 16
r.image_settings.file_format = "PNG"
r.image_settings.color_depth = "8"
r.filepath = os.path.abspath(A.out)
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - High Contrast" if A.light else "AgX - Medium High Contrast"
sc.view_settings.exposure = 0.28 if A.light else 0.25
cy = sc.cycles
cy.samples = A.samples
cy.use_adaptive_sampling = True
cy.adaptive_threshold = 0.01
cy.use_denoising = True
cy.denoiser = "OPENIMAGEDENOISE"
cy.denoising_use_gpu = True
cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
cy.max_bounces, cy.glossy_bounces, cy.transparent_max_bounces = 10, 8, 12
cy.sample_clamp_indirect = 8
cy.caustics_reflective = cy.caustics_refractive = False
pr = bpy.context.preferences.addons["cycles"].preferences
pr.compute_device_type = "OPTIX"
pr.get_devices()
for d in pr.devices:
    d.use = d.type == "OPTIX"
r.use_persistent_data = True
cy.device = "GPU" if any(d.use for d in pr.devices) else "CPU"

# ------------------------------------------------------------------ wick check
from bpy_extras.object_utils import world_to_camera_view
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
report = []
for idx, tier, mid in wicks:
    seen = 0
    for j in range(118, 169, 5):          # the part from the spout lip to the tip
        P = Vector(mid[j])
        d = P - cam.location
        hit, _, _, _, ob, _ = sc.ray_cast(dg, cam.location, d.normalized(), distance=d.length + 0.1)
        seen += bool(hit and ob.name == f"Wick_{idx:02d}")
    q = world_to_camera_view(sc, cam, Vector(mid[-1]))
    report.append(dict(id=idx, tier=tier, x=round(q.x, 5), y=round(1 - q.y, 5), visible=round(seen / 11, 2)))
    log(report[-1])
P = np.array([[c["x"] * 16, c["y"] * 9] for c in report])
gap = min(np.hypot(*(P[i] - P[j])) for i in range(len(report)) for j in range(i)) / 16
log(f"visible wicks: {sum(c['visible'] >= 0.8 for c in report)}/{len(report)}, closest pair {gap * 3840:.0f}px at 4K")
with open(os.path.splitext(r.filepath)[0] + ".wicks.json", "w") as fh:  # identical for every pass
    M = np.array(cam.matrix_world.inverted())
    pts = []
    for o in sc.objects:
        if o.type == "MESH" and o.name.split("_")[0] in ("Base", "Tier", "Cockerel", "Wick"):
            co = np.empty(len(o.data.vertices) * 3, np.float32)
            o.data.vertices.foreach_get("co", co)
            pts.append(co.reshape(-1, 3)[::5])
    pts = np.concatenate(pts)
    q = pts @ M[:3, :3].T + M[:3, 3]
    k = cam_d.lens / cam_d.sensor_width
    bx, by = 0.5 + k * q[:, 0] / -q[:, 2], 0.5 - k * 16 / 9 * q[:, 1] / -q[:, 2]
    box = dict(x0=bx.min(), x1=bx.max(), y0=by.min(), y1=by.max())
    log("lamp bounds", {a: round(float(b), 3) for a, b in box.items()})
    json.dump({"note": "wick tips as fractions of image width/height, origin top-left", "wicks": report,
               "flame": round(FH, 5), "tile": [round(MW, 5), round(MH, 5)],
               "box": {a: round(float(b), 4) for a, b in box.items()}}, fh, indent=1)


def flame_mask():
    """What hides each flame, one tile per wick."""
    # mask tiles span MW x MH of the image width, with the wick tip at (0.5, 0.2 from the bottom)
    nx, ny = 60, 90
    right, up = cam.matrix_world.col[0].xyz, cam.matrix_world.col[1].xyz
    fwd = -cam.matrix_world.col[2].xyz
    tiles = []
    for idx, tier, mid in wicks:
        tip = Vector(mid[-1])
        depth = (tip - cam.location).dot(fwd)
        span = depth * cam_d.sensor_width / cam_d.lens      # scene units across the image at the flame
        m = np.full((ny, nx), 255, np.uint8)
        for j in range(ny):
            for i in range(nx):
                P = tip + right * (((i + 0.5) / nx - 0.5) * MW * span) + up * ((0.8 - (j + 0.5) / ny) * MH * span)
                d = P - cam.location
                hit, _, _, _, ob, _ = sc.ray_cast(dg, cam.location, d.normalized(), distance=d.length - 0.25)
                if hit and ob.name != f"Wick_{idx:02d}":
                    m[j, i] = 0
        tiles.append(m)
        gy, gx = np.mgrid[0:ny, 0:nx]
        hgt = (0.8 - (gy + 0.5) / ny) * MH / FH                     # 0 at the wick tip, 1 at the flame's point
        body = (hgt > 0) & (hgt < 1) & (np.abs((gx + 0.5) / nx - 0.5) * MW < FH * 0.15)
        log(f"flame {idx}: {100 * (m[body] > 0).mean():.0f}% visible")
    return Image.fromarray(np.concatenate(tiles, 1))


def flame_passes(folder):
    """One linear EXR per wick with only that flame burning, plus a mask of what hides each flame."""
    os.makedirs(folder, exist_ok=True)
    for o in list(sc.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0
    MS.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = (0, 0, 0, 1)

    flame_mask().save(os.path.join(folder, "mask.png"))

    fm, nt, N, L = nodes_of("Flame")
    N.remove(N["Principled BSDF"])
    em = N.new("ShaderNodeEmission")
    em.inputs[0].default_value = (1.0, 0.47, 0.13, 1)
    em.inputs[1].default_value = 60
    L.new(em.outputs[0], N["Material Output"].inputs[0])
    r.resolution_x, r.resolution_y = A.width, A.width * 9 // 16
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "16"
    t = np.linspace(0, 1, 24)
    rad = 0.105 * FLAME * np.sin(np.pi * t ** 0.6) ** 0.9 * (1 - 0.35 * t) + 0.001
    for idx, tier, mid in wicks:
        path = np.stack([np.full(24, mid[-1][0]), np.full(24, mid[-1][1]), mid[-1][2] - 0.06 + 0.60 * FLAME * t], -1)
        ob = make_mesh("FlameLight", *tube(path, rad, 20), fm)
        ob.visible_camera = False
        r.filepath = os.path.join(os.path.abspath(folder), f"flame_{idx:02d}.exr")
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(ob)
        log("saved", r.filepath)


log("rendering on", cy.device)
if A.check:
    flame_mask()
    raise SystemExit
if A.flames:
    flame_passes(A.flames)
    raise SystemExit
bpy.ops.render.render(write_still=True)
log("saved", r.filepath)
for n, c in enumerate(A.crop):
    r.use_border = r.use_crop_to_border = True
    r.resolution_x, r.resolution_y = A.crop_width, A.crop_width * 9 // 16
    r.border_min_x, r.border_min_y, r.border_max_x, r.border_max_y = map(float, c.split(","))
    r.filepath = os.path.splitext(os.path.abspath(A.out))[0] + f"_crop{n}.png"
    bpy.ops.render.render(write_still=True)
    log("saved", r.filepath)
