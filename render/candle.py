"""The lighting candle that replaces the mouse pointer, in the same brass and light as the lamp.

  python candle.py --light --out candle.png --width 1024 --samples 512 --quality 1

Reuses the materials, studio lights and camera of pahana.py, then writes ../candle-assets.js.
The flame itself is drawn live by the page; here an unseen one lights the wax and the brass.
"""
import base64, io, os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "pahana.py"), encoding="utf-8").read()
a, b = src.index("_, zb = build_base(MB)"), src.index("# seamless charcoal sweep")
c = src.index("# ------------------------------------------------------------------ wick check")
exec(compile(src[:a], "pahana.py", "exec"))

# ------------------------------------------------------------------ brass holder, turned around z
p = Profile(0.015, 0.0)
p.ess(0.055, 0.03).bead(0.10, 0.035).to(0.045, p.z + 0.015).disc(0.035, 0.02)
p.band(flutes(10, 0.012, 0.8), lambda q: q.bead(0.34, 0.035, 0.8))
p.to(0.045, p.z + 0.01).disc(0.04, 0.02).cove(0.05, 0.008)
p.band(petals(12, 0.022, True), lambda q: q.curve(lambda t, r, z: (r + (0.33 - r) * t ** 1.5, z + 0.13 * t ** 0.8)))
p.band(pearls(52), lambda q: q.up(0.042))
floor = p.z - 0.045
p.to(0.300, p.z + 0.004).to(0.270, floor).to(0.150, floor - 0.012).to(0.142, floor + 0.03)
p.bead(0.10, 0.012).disc(0.022, 0.018).to(0.100, p.z + 0.004).to(0.095, p.z - 0.05)
holder = lathe("Tier_holder", p, 900, 0.0030, MB)

# ------------------------------------------------------------------ wax
Z0, H = floor + 0.02, 1.42
ZT = Z0 + H
q = Profile(0.124, Z0)
q.to(0.112, ZT - 0.012).ess(0.100, 0.012).ess(0.034, -0.045).to(0.002, q.z - 0.002)
DRIPS = [(-2.15, 0.50, 0.032, 0.030), (-1.50, 0.26, 0.028, 0.026), (-0.75, 0.78, 0.034, 0.032), (0.1, 0.36, 0.030, 0.028), (2.7, 0.56, 0.032, 0.030)]


def melt(R, Z, th):
    outer, s, D = smooth(0.086, 0.104, R), ZT - Z, 0
    for t0, ln, wd, amp in DRIPS:
        d = ((th - t0 + 0.05 * np.sin(s * 9 + t0) + np.pi) % (2 * np.pi) - np.pi) * 0.115 / wd
        bulb = np.exp(-((s - ln + 0.035) / 0.032) ** 2)
        D = np.maximum(D, amp * (0.62 + 0.6 * bulb) * np.sqrt(np.clip(1 - (d / (1 + 0.25 * bulb)) ** 2, 0, 1)) * smooth(ln + 0.012, ln - 0.03, s))
    top = smooth(0.10, 0.0, s)
    return R + D * outer + 0.0015 * np.sin(3 * th + Z * 11) * outer, Z + top * (0.010 * np.sin(th + 0.6) + 0.006 * np.sin(2 * th))


wm, nt, N, L = nodes_of("Wax")
bs = N["Principled BSDF"]
for k, v in {"Base Color": (0.62, 0.525, 0.345, 1), "Roughness": 0.34, "IOR": 1.44, "Subsurface Weight": 1.0,
             "Subsurface Radius": (1.0, 0.46, 0.20), "Subsurface Scale": 0.13, "Coat Weight": 0.15, "Coat Roughness": 0.2}.items():
    bs.inputs[k].default_value = v
# wax is translucent, so the last stretch under the flame glows
sep = N.new("ShaderNodeSeparateXYZ")
L.new(N.new("ShaderNodeTexCoord").outputs["Object"], sep.inputs[0])
deep = math_node(nt, "POWER", math_node(nt, "MAXIMUM", math_node(nt, "DIVIDE", math_node(nt, "SUBTRACT", sep.outputs[2], ZT - 0.62), 0.62), 0.0), 2.4)
L.new(math_node(nt, "MULTIPLY", deep, 0.55), bs.inputs["Emission Strength"])
bs.inputs["Emission Color"].default_value = (1.0, 0.42, 0.10, 1)
wax = lathe("Tier_wax", q, 420, 0.0035, wm, melt)

# ------------------------------------------------------------------ burnt wick
t = np.linspace(0, 1, 30)
mid = np.stack([0.018 * t ** 2, np.zeros(30), ZT - 0.05 + 0.150 * t], -1)
bm, nt, N, L = nodes_of("Burnt")
N["Principled BSDF"].inputs["Roughness"].default_value = 0.85
N["Principled BSDF"].inputs["Base Color"].default_value = (0.012, 0.008, 0.006, 1)
wick = make_mesh("Tier_wick", *tube(mid, 0.0135 * (1 - 0.35 * t ** 3) * (1 + 0.12 * np.sin(t * 40)), 14), bm)

# ------------------------------------------------------------------ lights and camera from the lamp scene
exec(compile(src[b:c], "pahana.py", "exec"))
bpy.data.objects.remove(bpy.data.objects["Stage"])
from mathutils import Matrix
from bpy_extras.object_utils import world_to_camera_view

SIDE, TIP_AT, TILT = 2.55, (0.27, 0.085), 29      # tile size in scene units, wick tip inside it, lean in degrees
bpy.context.view_layer.update()
right, up, back = (cam.matrix_world.col[i].xyz.copy() for i in range(3))
rot = Matrix.Rotation(math.radians(TILT), 4, back)
tip = tgt + right * (TIP_AT[0] - 0.5) * SIDE + up * (0.5 - TIP_AT[1]) * SIDE
place = Matrix.Translation(tip) @ rot @ Matrix.Translation(-Vector(mid[-1]))
for o in (holder, wax, wick):
    o.matrix_world = place

fm, nt, N, L = nodes_of("Flame")
N.remove(N["Principled BSDF"])
em = N.new("ShaderNodeEmission")
em.inputs[0].default_value = (1.0, 0.50, 0.16, 1)
em.inputs[1].default_value = float(os.environ.get("CANDLE_FLAME", 10))
L.new(em.outputs[0], N["Material Output"].inputs[0])
t = np.linspace(0, 1, 24)
path = np.stack([np.full(24, tip.x), np.full(24, tip.y), tip.z - 0.06 + 0.60 * FLAME * t], -1)
glow = make_mesh("FlameLight", *tube(path, 0.105 * FLAME * np.sin(np.pi * t ** 0.6) ** 0.9 * (1 - 0.35 * t) + 0.001, 20), fm)
glow.visible_camera = False

full = cam_d.sensor_width / cam_d.lens * dist       # scene units across the lamp picture
cam_d.lens = cam_d.sensor_width * dist / SIDE
cam_d.dof.use_dof = False
r.resolution_x = r.resolution_y = A.width
r.image_settings.color_mode = "RGBA"
bpy.context.view_layer.update()
at = world_to_camera_view(sc, cam, place @ Vector(mid[-1]))
bpy.ops.render.render(write_still=True)

im = Image.open(r.filepath).convert("RGBA").resize((640, 640), Image.LANCZOS)
log("edge alpha", max(np.asarray(im)[s].max() for s in [np.s_[0, :, 3], np.s_[-1, :, 3], np.s_[:, 0, 3], np.s_[:, -1, 3]]))
buf = io.BytesIO()
im.save(buf, "WEBP", quality=93, method=6)
data = dict(image="data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode(),
            tip=[round(at.x, 4), round(1 - at.y, 4)], size=round(SIDE / full, 5))
out = os.path.join(here, "..", "candle-assets.js")
with open(out, "w") as fh:
    fh.write("// generated by render/candle.py\nwindow.CANDLE = " + json.dumps(data) + ";\n")
log("candle-assets.js", os.path.getsize(out), {k: v for k, v in data.items() if k != "image"})
