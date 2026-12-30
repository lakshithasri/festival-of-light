"""3D gold "Happy New Year <year>" with a transparent background, to match the lamp.

  python greeting.py <year> <script font.ttf> <number font.ttf> <out.png> [width] [samples]
"""
import math, os, sys
import bpy
from mathutils import Vector

year, script_font, num_font, out = sys.argv[1:5]
width = int(sys.argv[5]) if len(sys.argv) > 5 else 900
samples = int(sys.argv[6]) if len(sys.argv) > 6 else 48
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def gold(name, col, rough):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Metallic"].default_value = 1
    b.inputs["Roughness"].default_value = rough
    return m


FACE, SIDE = gold("Face", (0.93, 0.62, 0.17), 0.22), gold("Side", (0.50, 0.19, 0.03), 0.22)


def text(body, font, size, loc, depth, bevel, shear=0.0, rot=0.0):
    cu = bpy.data.curves.new(body, "FONT")
    cu.body, cu.font, cu.size, cu.shear = body, bpy.data.fonts.load(os.path.abspath(font)), size, shear
    cu.align_x, cu.align_y = "CENTER", "BOTTOM_BASELINE"
    cu.extrude, cu.resolution_u = depth, 24
    ob = bpy.data.objects.new(body, cu)
    ob.location, ob.rotation_euler = loc, (math.radians(90), math.radians(-rot), 0)
    sc.collection.objects.link(ob)
    # voxel remesh + smoothing rounds the edges; a curve bevel spikes at this script's sharp corners
    rm = ob.modifiers.new("Remesh", "REMESH")
    rm.mode, rm.voxel_size, rm.use_smooth_shade = "VOXEL", 0.022, True
    sm = ob.modifiers.new("Round", "SMOOTH")
    sm.factor, sm.iterations = 0.5, bevel
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    mo = bpy.data.objects.new(body + "_mesh", me)
    mo.matrix_world = ob.matrix_world
    me.materials.clear()
    me.materials.append(FACE)
    me.materials.append(SIDE)
    for p in me.polygons:
        p.material_index = 0 if p.normal.z > 0.80 else 1
    sc.collection.objects.link(mo)
    bpy.data.objects.remove(ob)
    return mo


text("Happy", script_font, 3.0, (-0.95, 0, 4.75), 0.17, 9, rot=5)
text("New Year", script_font, 3.0, (0.35, 0, 2.75), 0.17, 9, rot=5)
text(year, num_font, 5.6, (0, 0.3, -0.55), 0.50, 16)


def area(loc, w, h, power, col):
    l = bpy.data.lights.new("L", "AREA")
    l.shape, l.size, l.size_y, l.energy, l.color = "RECTANGLE", w, h, power, col
    o = bpy.data.objects.new("L", l)
    o.location = loc
    o.rotation_euler = (Vector((0, 0, 3.2)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    o.visible_camera = False
    sc.collection.objects.link(o)


area((-8, -9, 11), 5, 8, 1500, (1, 0.93, 0.80))
area((9, -8, 6), 1.5, 10, 700, (1, 0.86, 0.66))
area((0, -4, 14), 12, 3, 800, (1, 0.95, 0.85))
area((0, -12, -3), 12, 2, 260, (1, 0.72, 0.42))
w = bpy.data.worlds.new("W")
sc.world = w
w.use_nodes = True
nt = w.node_tree
n = nt.nodes.new("ShaderNodeTexNoise")
n.inputs["Scale"].default_value = 2.2
nt.links.new(nt.nodes.new("ShaderNodeTexCoord").outputs["Generated"], n.inputs["Vector"])
r = nt.nodes.new("ShaderNodeValToRGB")
r.color_ramp.elements[0].position, r.color_ramp.elements[0].color = 0.38, (0.05, 0.035, 0.03, 1)
r.color_ramp.elements[1].position, r.color_ramp.elements[1].color = 0.64, (1, 0.94, 0.88, 1)
nt.links.new(n.outputs["Fac"], r.inputs[0])
nt.links.new(r.outputs[0], nt.nodes["Background"].inputs[0])
nt.nodes["Background"].inputs[1].default_value = 0.8

cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.lens = 70
cam.location = (0, -26, 5.2)
cam.rotation_euler = (Vector((0, 0, 3.45)) - cam.location).to_track_quat("-Z", "Y").to_euler()
R = sc.render
R.engine = "CYCLES"
R.resolution_x, R.resolution_y = width, int(width * 0.72)
R.film_transparent = True
R.image_settings.file_format, R.image_settings.color_mode = "PNG", "RGBA"
R.filepath = os.path.abspath(out)
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - High Contrast"
sc.view_settings.exposure = 0.3
c = sc.cycles
c.samples, c.use_denoising, c.denoising_use_gpu = samples, True, True
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "OPTIX"
p.get_devices()
for d in p.devices:
    d.use = d.type == "OPTIX"
c.device = "GPU"
bpy.ops.render.render(write_still=True)

from PIL import Image
im = Image.open(R.filepath)
im.crop(im.getchannel("A").point(lambda v: 255 * (v > 8)).getbbox()).save(R.filepath)
