#!/usr/bin/env python3
"""Headless Blender Cycles GPU/CPU render pipeline for 9:16 3D viral videos.

Supports:
  1. Loading an existing .blend file (from Google Drive or local project) and
     optionally importing extra .glb/.gltf/.fbx/.obj assets, applying portrait
     Cycles GPU/OptiX/CUDA + AgX + denoising overrides, and rendering resumable PNG frames.
  2. Building an original atmospheric Blender 3D diorama demo scene when no
     .blend file is supplied, matching cinematic dusk lighting, volumetric haze,
     shallow depth of field, and smooth portrait camera moves.

Run inside Blender:
  blender -b --python-exit-code 1 --python blender_render_pipeline.py -- --help
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import time

import bpy
from mathutils import Vector


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, help="Optional project.json configuration file")
    p.add_argument("--blend", type=Path, help="Input .blend scene file (omit for built-in atmospheric demo)")
    p.add_argument("--output-dir", type=Path, default=Path("./build/frames"), help="Output directory for PNG frames")
    p.add_argument("--save-blend", type=Path, help="Optional path to save the configured .blend file")
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=1920)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--duration", type=float, default=12.0, help="Duration in seconds for built-in demo scene")
    p.add_argument("--samples", type=int, default=48, help="Cycles samples per frame")
    p.add_argument("--start-frame", type=int, default=None)
    p.add_argument("--end-frame", type=int, default=None)
    p.add_argument("--preview-frames", type=str, default="", help="Comma-separated frame indices to render as stills")
    p.add_argument("--no-resume", action="store_true", help="Overwrite already rendered PNG frames")
    p.add_argument("--device", choices=["AUTO", "OPTIX", "CUDA", "CPU"], default="AUTO")
    p.add_argument("--no-volumetrics", action="store_true", help="Disable volumetric world haze for faster renders")
    return p.parse_args(argv)


def enum_ids(rna_obj, prop_name):
    prop = rna_obj.bl_rna.properties.get(prop_name)
    return [item.identifier for item in prop.enum_items] if prop else []


def configure_render_engine(scene, width, height, fps, samples, preferred_device="AUTO"):
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.use_persistent_data = True

    cycles = scene.cycles
    cycles.samples = samples
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = 0.02
    cycles.max_bounces = 8
    cycles.diffuse_bounces = 3
    cycles.glossy_bounces = 4
    cycles.transmission_bounces = 6
    cycles.volume_bounces = 1
    cycles.transparent_max_bounces = 8
    cycles.sample_clamp_indirect = 10.0

    # Color management: prefer AgX, then Filmic
    vt_items = enum_ids(scene.view_settings, "view_transform")
    if "AgX" in vt_items:
        scene.view_settings.view_transform = "AgX"
        look_items = enum_ids(scene.view_settings, "look")
        if "AgX - Medium High Contrast" in look_items:
            scene.view_settings.look = "AgX - Medium High Contrast"
    elif "Filmic" in vt_items:
        scene.view_settings.view_transform = "Filmic"
        look_items = enum_ids(scene.view_settings, "look")
        if "Medium High Contrast" in look_items:
            scene.view_settings.look = "Medium High Contrast"

    active_backend = "CPU"
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs and preferred_device != "CPU":
        cprefs = prefs.preferences
        order = [preferred_device] if preferred_device in ("OPTIX", "CUDA") else ["OPTIX", "CUDA"]
        for backend in order:
            try:
                cprefs.compute_device_type = backend
                cprefs.get_devices()
                gpu_devices = [d for d in cprefs.devices if d.type == backend]
                if gpu_devices:
                    for d in cprefs.devices:
                        d.use = d.type == backend
                    cycles.device = "GPU"
                    active_backend = backend
                    break
            except Exception as exc:
                print(f"[Cycles] Backend {backend} unavailable: {exc}", flush=True)

    if active_backend == "CPU":
        cycles.device = "CPU"
        scene.render.threads_mode = "AUTO"

    # Configure denoiser safely across Blender 4.x / 5.x builds
    denoisers = enum_ids(cycles, "denoiser")
    if active_backend == "OPTIX" and "OPTIX" in denoisers:
        cycles.use_denoising = True
        cycles.denoiser = "OPTIX"
    elif "OPENIMAGEDENOISE" in denoisers:
        cycles.use_denoising = True
        cycles.denoiser = "OPENIMAGEDENOISE"
        if hasattr(cycles, "denoising_input_passes"):
            passes = enum_ids(cycles, "denoising_input_passes")
            if "RGB_ALBEDO_NORMAL" in passes:
                cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    else:
        cycles.use_denoising = False

    print(
        f"[Cycles] Device={active_backend}, Resolution={width}x{height}@{fps}fps, "
        f"Samples={samples}, Denoise={cycles.use_denoising}",
        flush=True,
    )
    return active_backend


def ensure_nodes(mat):
    if getattr(mat, "node_tree", None) is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    return mat.node_tree


def set_bsdf_input(bsdf, names, value):
    for name in names:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return sock
    return None


def make_pbr_material(name, color, rough=0.45, metal=0.0, noise_scale=24.0, bump=0.06, emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name)
    nt = ensure_nodes(mat)
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")
    set_bsdf_input(bsdf, ["Base Color"], (*color, 1.0))
    set_bsdf_input(bsdf, ["Roughness"], rough)
    set_bsdf_input(bsdf, ["Metallic"], metal)

    if noise_scale > 0:
        coord = nodes.new("ShaderNodeTexCoord")
        tex = nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = noise_scale
        tex.inputs["Detail"].default_value = 4.0
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*(c * 0.65 for c in color), 1.0)
        ramp.color_ramp.elements[1].color = (*(min(1.0, c * 1.2) for c in color), 1.0)
        links.new(coord.outputs["Object"], tex.inputs["Vector"])
        links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

        if bump > 0:
            bump_node = nodes.new("ShaderNodeBump")
            bump_node.inputs["Strength"].default_value = bump
            bump_node.inputs["Distance"].default_value = 0.02
            links.new(tex.outputs["Fac"], bump_node.inputs["Height"])
            links.new(bump_node.outputs["Normal"], bsdf.inputs["Normal"])

    if emission is not None and emission_strength > 0:
        set_bsdf_input(bsdf, ["Emission Color", "Emission"], (*emission, 1.0))
        set_bsdf_input(bsdf, ["Emission Strength"], emission_strength)
    return mat


def iter_fcurves(obj):
    ad = getattr(obj, "animation_data", None)
    action = getattr(ad, "action", None)
    if not action:
        return
    if hasattr(action, "fcurves"):
        yield from action.fcurves
    elif hasattr(action, "layers"):
        for layer in action.layers:
            for strip in layer.strips:
                for slot in action.slots:
                    bag = strip.channelbag(slot)
                    if bag:
                        yield from bag.fcurves


def add_key(obj, frame, loc=None, rot=None, scale=None):
    for path, val in (("location", loc), ("rotation_euler", rot), ("scale", scale)):
        if val is not None:
            setattr(obj, path, val)
            obj.keyframe_insert(data_path=path, frame=frame)


def build_diorama_demo(scene, fps, duration, enable_volumetrics=True):
    """Build an original atmospheric workshop-at-dusk 3D diorama (hero chronometer + desk + vines)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    total_frames = max(1, round(fps * duration))
    scene.frame_start = 1
    scene.frame_end = total_frames

    # World: dark teal dusk ambient + optional gentle volumetric atmosphere
    world = bpy.data.worlds.new("DuskWorld")
    scene.world = world
    nt = ensure_nodes(world)
    nodes, links = nt.nodes, nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputWorld")
    bg = nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.015, 0.028, 0.042, 1.0)
    bg.inputs["Strength"].default_value = 0.85
    links.new(bg.outputs["Background"], out.inputs["Surface"])

    if enable_volumetrics:
        # Bounded volumetric haze box around the workshop desk (faster & cleaner than infinite world volume)
        bpy.ops.mesh.primitive_cube_add(size=10.0, location=(0.0, 0.0, 1.8))
        fog_box = bpy.context.active_object
        fog_box.name = "AtmosphereBox"
        fog_mat = bpy.data.materials.new("AtmosphereVol")
        fnt = ensure_nodes(fog_mat)
        fnt.nodes.clear()
        fout = fnt.nodes.new("ShaderNodeOutputMaterial")
        pvol = fnt.nodes.new("ShaderNodeVolumePrincipled")
        pvol.inputs["Color"].default_value = (0.45, 0.65, 0.72, 1.0)
        pvol.inputs["Density"].default_value = 0.022
        pvol.inputs["Anisotropy"].default_value = 0.45
        fnt.links.new(pvol.outputs["Volume"], fout.inputs["Volume"])
        fog_box.data.materials.append(fog_mat)

    # Materials
    wood = make_pbr_material("WarmWalnut", (0.14, 0.065, 0.032), rough=0.42, noise_scale=18.0, bump=0.08)
    brass = make_pbr_material("AgedBrass", (0.76, 0.56, 0.24), rough=0.25, metal=0.92, noise_scale=30.0, bump=0.04)
    steel = make_pbr_material("DarkSteel", (0.16, 0.18, 0.21), rough=0.32, metal=0.88, noise_scale=28.0, bump=0.05)
    paper = make_pbr_material("Parchment", (0.84, 0.76, 0.59), rough=0.82, noise_scale=42.0, bump=0.03)
    leaf = make_pbr_material("LushLeaf", (0.07, 0.24, 0.08), rough=0.48, noise_scale=32.0, bump=0.05)
    glow_cyan = make_pbr_material(
        "ChronoCore", (0.25, 0.85, 1.0), rough=0.15, metal=0.0, noise_scale=0.0,
        emission=(0.18, 0.78, 1.0), emission_strength=5.5,
    )
    glow_amber = make_pbr_material(
        "LampFilament", (1.0, 0.72, 0.32), rough=0.15, metal=0.0, noise_scale=0.0,
        emission=(1.0, 0.64, 0.24), emission_strength=8.0,
    )
    plaster = make_pbr_material("BrickWall", (0.11, 0.095, 0.09), rough=0.88, noise_scale=14.0, bump=0.18)

    # Desk + back wall
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.15))
    desk = bpy.context.active_object
    desk.name = "DeskTop"
    desk.scale = (4.8, 2.6, 0.3)
    desk.data.materials.append(wood)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 1.35, 1.8))
    wall = bpy.context.active_object
    wall.name = "WorkshopWall"
    wall.scale = (5.5, 0.2, 4.2)
    wall.data.materials.append(plaster)

    # Gyroscopic Brass Chronometer (hero centerpiece)
    base_root = bpy.data.objects.new("ChronometerRig", None)
    bpy.context.collection.objects.link(base_root)
    base_root.location = (0.0, 0.05, 0.0)

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.42, depth=0.1, location=(0.0, 0.05, 0.05))
    plinth = bpy.context.active_object
    plinth.name = "ChronoPlinth"
    plinth.data.materials.append(steel)

    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.045, depth=0.65, location=(0.0, 0.05, 0.38))
    stem = bpy.context.active_object
    stem.name = "ChronoStem"
    stem.data.materials.append(brass)

    rings = []
    for idx, (maj_r, min_r, tilt) in enumerate(((0.56, 0.038, (0.3, 0.0, 0.0)), (0.44, 0.032, (0.0, 0.4, 0.5)), (0.31, 0.024, (0.6, 0.2, 0.0)))):
        bpy.ops.mesh.primitive_torus_add(major_segments=64, minor_segments=20, major_radius=maj_r, minor_radius=min_r, location=(0.0, 0.05, 0.92))
        ring = bpy.context.active_object
        ring.name = f"GyroRing_{idx + 1}"
        ring.data.materials.append(brass if idx % 2 == 0 else steel)
        add_key(ring, 1, rot=tilt)
        turns = (idx + 1) * (duration / 6.0) * math.tau
        end_rot = (
            tilt[0] + (turns if idx == 0 else turns * 0.4),
            tilt[1] + (turns if idx == 1 else -turns * 0.35),
            tilt[2] + (turns if idx == 2 else turns * 0.5),
        )
        add_key(ring, total_frames, rot=end_rot)
        for fc in iter_fcurves(ring):
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
        rings.append(ring)

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.14, location=(0.0, 0.05, 0.92))
    core = bpy.context.active_object
    core.name = "ChronoEnergyCore"
    core.data.materials.append(glow_cyan)
    for f in range(1, total_frames + 1, max(1, fps // 4)):
        pulse = 1.0 + 0.12 * math.sin(2.0 * math.pi * (f / fps) * 0.8)
        add_key(core, f, scale=(pulse, pulse, pulse))

    # Parchment letter + pen on the foreground desk
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.38, -0.58, 0.006))
    letter = bpy.context.active_object
    letter.name = "LetterSheet"
    letter.scale = (0.56, 0.72, 0.008)
    letter.rotation_euler = (0.0, 0.0, 0.22)
    letter.data.materials.append(paper)

    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.016, depth=0.36, location=(-0.18, -0.62, 0.025))
    pen = bpy.context.active_object
    pen.name = "BrassPen"
    pen.rotation_euler = (math.pi / 2, 0.0, -0.55)
    pen.data.materials.append(brass)

    # Practical desk lamp on the right
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.16, depth=0.05, location=(0.82, -0.18, 0.025))
    lamp_base = bpy.context.active_object
    lamp_base.data.materials.append(steel)
    bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=0.22, radius2=0.07, depth=0.22, location=(0.68, -0.12, 1.08))
    shade = bpy.context.active_object
    shade.rotation_euler = (0.3, -0.55, 0.0)
    shade.data.materials.append(brass)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.05, location=(0.64, -0.14, 1.02))
    bulb = bpy.context.active_object
    bulb.data.materials.append(glow_amber)

    # Foliage clusters (soft lush leaves at frame edges for depth)
    rng = random.Random(707)
    for i in range(28):
        side = -1 if i < 16 else 1
        x = side * rng.uniform(0.68, 1.45)
        y = rng.uniform(-0.8, 0.9)
        z = rng.uniform(0.02, 0.95)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=rng.uniform(0.06, 0.14), location=(x, y, z))
        fol = bpy.context.active_object
        fol.scale = (1.3, 0.9, 0.45)
        fol.rotation_euler = (rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(0, math.tau))
        fol.data.materials.append(leaf)

    # Floating luminous dust motes
    for i in range(22):
        x0 = rng.uniform(-0.9, 0.9)
        y0 = rng.uniform(-0.7, 0.7)
        z0 = rng.uniform(0.2, 1.65)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.011, location=(x0, y0, z0))
        mote = bpy.context.active_object
        mote.name = f"DustMote_{i}"
        mote.data.materials.append(glow_amber if i % 2 == 0 else glow_cyan)
        add_key(mote, 1, loc=(x0, y0, z0))
        add_key(mote, total_frames, loc=(x0 + rng.uniform(-0.18, 0.18), y0 + rng.uniform(-0.1, 0.1), z0 + rng.uniform(0.12, 0.35)))

    # Motivated 3-point dusk lighting
    def add_light(name, ltype, loc, rot, energy, color, size=0.6):
        ldata = bpy.data.lights.new(name=name, type=ltype)
        ldata.energy = energy
        ldata.color = color
        if ltype == "AREA":
            ldata.size = size
        elif ltype == "SPOT":
            ldata.spot_size = math.radians(58)
            ldata.spot_blend = 0.45
            ldata.shadow_soft_size = size
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = rot
        return lobj

    add_light("WarmDeskSpot", "SPOT", (0.64, -0.14, 1.0), (math.radians(38), math.radians(34), math.radians(15)), 140.0, (1.0, 0.68, 0.34), size=0.18)
    add_light("CoolMoonRim", "AREA", (-1.8, 0.9, 2.2), (math.radians(65), 0.0, math.radians(-125)), 180.0, (0.32, 0.66, 1.0), size=1.4)
    add_light("CoreFill", "POINT", (0.0, -0.15, 0.92), (0, 0, 0), 22.0, (0.4, 0.92, 1.0), size=0.25)

    # Portrait 9:16 multi-shot cinematography with shallow DOF & timeline markers
    def aim(loc, target):
        return (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    def make_cam(name, start_f, end_f, loc_a, tgt_a, loc_b, tgt_b, lens, focus_obj, fstop):
        cdata = bpy.data.cameras.new(name)
        cdata.lens = lens
        cdata.dof.use_dof = True
        cdata.dof.focus_object = focus_obj
        cdata.dof.aperture_fstop = fstop
        cobj = bpy.data.objects.new(name, cdata)
        bpy.context.collection.objects.link(cobj)
        add_key(cobj, start_f, loc=loc_a, rot=aim(loc_a, tgt_a))
        add_key(cobj, end_f, loc=loc_b, rot=aim(loc_b, tgt_b))
        marker = scene.timeline_markers.new(name, frame=start_f)
        marker.camera = cobj
        return cobj

    f2 = max(2, round(total_frames * 0.34))
    f3 = max(f2 + 1, round(total_frames * 0.65))
    cam1 = make_cam(
        "Shot1_WideDesk", 1, max(2, f2 - 1),
        (-0.72, -2.65, 0.96), (0.04, -0.15, 0.60),
        (-0.22, -2.30, 0.90), (0.04, -0.05, 0.70),
        38.0, core, 2.8,
    )
    make_cam(
        "Shot2_LetterMacro", f2, max(f2 + 1, f3 - 1),
        (-0.75, -1.35, 0.38), (-0.24, -0.58, 0.04),
        (0.18, -1.25, 0.44), (-0.28, -0.54, 0.06),
        52.0, pen, 2.2,
    )
    make_cam(
        "Shot3_HeroPayoff", f3, max(f3 + 1, total_frames),
        (0.58, -1.95, 0.56), (0.0, 0.05, 0.84),
        (-0.48, -2.35, 1.18), (0.0, 0.05, 0.78),
        36.0, core, 2.6,
    )
    scene.camera = cam1
    return scene


def import_extra_assets(assets):
    for item in assets or []:
        path = Path(item.get("path", "")).expanduser()
        if not path.is_file():
            print(f"[Assets] Skipping missing asset: {path}", flush=True)
            continue
        ext = path.suffix.lower()
        before = set(bpy.data.objects)
        if ext in (".glb", ".gltf"):
            bpy.ops.import_scene.gltf(filepath=str(path))
        elif ext == ".fbx":
            bpy.ops.import_scene.fbx(filepath=str(path))
        elif ext == ".obj":
            bpy.ops.wm.obj_import(filepath=str(path))
        else:
            print(f"[Assets] Unsupported format: {path}", flush=True)
            continue
        imported = [obj for obj in bpy.data.objects if obj not in before]
        loc = item.get("location")
        scale = item.get("scale")
        rot = item.get("rotation_deg")
        for obj in imported:
            if obj.parent is None:
                if loc:
                    obj.location = loc
                if scale:
                    obj.scale = scale
                if rot:
                    obj.rotation_euler = [math.radians(a) for a in rot]
        print(f"[Assets] Imported {len(imported)} objects from {path.name}", flush=True)


def main():
    args = parse_args()
    cfg = {}
    if args.config and args.config.is_file():
        cfg = json.loads(args.config.read_text(encoding="utf-8"))

    blend_path = Path(args.blend or cfg.get("blend_file", "")) if (args.blend or cfg.get("blend_file")) else None
    width = cfg.get("width", args.width)
    height = cfg.get("height", args.height)
    fps = cfg.get("fps", args.fps)
    samples = cfg.get("samples", args.samples)
    duration = cfg.get("duration", args.duration)
    output_dir = Path(cfg.get("frames_dir", args.output_dir)).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if blend_path and blend_path.is_file():
        print(f"[Scene] Opening .blend: {blend_path}", flush=True)
        bpy.ops.wm.open_mainfile(filepath=str(blend_path))
        scene = bpy.context.scene
        import_extra_assets(cfg.get("assets", []))
    else:
        print("[Scene] No .blend supplied — generating atmospheric workshop demo scene.", flush=True)
        scene = build_diorama_demo(
            bpy.context.scene, fps=fps, duration=duration, enable_volumetrics=not args.no_volumetrics
        )

    configure_render_engine(scene, width, height, fps, samples, preferred_device=args.device)

    if args.save_blend:
        save_path = args.save_blend.resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_path))
        print(f"[Scene] Saved .blend -> {save_path}", flush=True)

    f_start = args.start_frame if args.start_frame is not None else scene.frame_start
    f_end = args.end_frame if args.end_frame is not None else scene.frame_end
    if args.preview_frames.strip():
        frames = [int(x.strip()) for x in args.preview_frames.split(",") if x.strip()]
    else:
        frames = list(range(f_start, f_end + 1))

    total = len(frames)
    rendered = 0
    skipped = 0
    t0 = time.monotonic()

    for idx, frame in enumerate(frames, 1):
        out_png = output_dir / f"frame_{frame:04d}.png"
        if not args.no_resume and out_png.is_file() and out_png.stat().st_size > 1024:
            with out_png.open("rb") as pf:
                hdr = pf.read(24)
            if len(hdr) == 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", hdr[16:24]) == (width, height):
                skipped += 1
                continue
        f_t0 = time.monotonic()
        scene.frame_set(frame)
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        rendered += 1
        dt = time.monotonic() - f_t0
        elapsed = time.monotonic() - t0
        avg = elapsed / rendered
        rem = (total - idx) * avg
        print(
            f"[Render] {idx}/{total} (frame {frame:04d}) -> {dt:.2f}s | avg {avg:.2f}s/f | ETA {rem/60:.1f}m",
            flush=True,
        )

    summary = {
        "frames_dir": str(output_dir),
        "total_target_frames": total,
        "rendered_now": rendered,
        "skipped_existing": skipped,
        "width": width,
        "height": height,
        "fps": fps,
        "samples": samples,
        "blender": bpy.app.version_string,
    }
    (output_dir / "render_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[Done]", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
