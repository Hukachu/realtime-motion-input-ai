"""Run in a NEW background Blender process, never in a user's live scene."""

import argparse
import json
import sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parent


def material(name, color, roughness=0.65):
    result = bpy.data.materials.new(name)
    result.use_nodes = True
    shader = next(node for node in result.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    return result


def ellipsoid(name, center, radii, surface, rig=None, bone=None):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, location=center)
    obj = bpy.context.object
    obj.name = name
    obj.scale = radii
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(surface)
    for face in obj.data.polygons:
        face.use_smooth = True
    if rig is not None:
        # Put vertices in armature space so rest transforms and pose transforms agree.
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        group = obj.vertex_groups.new(name=bone)
        group.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
        modifier = obj.modifiers.new("Original humanoid armature", "ARMATURE")
        modifier.object = rig
    return obj


def segment(name, first, second, radius, surface, rig):
    first, second = Vector(first), Vector(second)
    obj = ellipsoid(
        name,
        (first + second) / 2,
        (radius, radius, (second - first).length / 2 + radius * 0.35),
        surface,
    )
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = (second - first).to_track_quat("Z", "Y")
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    group = obj.vertex_groups.new(name=name)
    group.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    modifier = obj.modifiers.new("Original humanoid armature", "ARMATURE")
    modifier.object = rig


def joints(points):
    hips = points[[23, 24]].mean(axis=0)
    shoulders = points[[11, 12]].mean(axis=0)
    return {
        "torso": (hips, shoulders),
        "head": (shoulders, shoulders + [0, 0, 0.30]),
        "upper_arm_l": (points[11], points[13]),
        "forearm_l": (points[13], points[15]),
        "upper_arm_r": (points[12], points[14]),
        "forearm_r": (points[14], points[16]),
        "thigh_l": (points[23], points[25]),
        "shin_l": (points[25], points[27]),
        "thigh_r": (points[24], points[26]),
        "shin_r": (points[26], points[28]),
        "foot_l": (points[27], points[31]),
        "foot_r": (points[28], points[32]),
    }


def build_actor(points, style):
    skin = material("Original skin", (0.53, 0.29, 0.17) if style else (0.72, 0.47, 0.31))
    shirt = material("Original shirt", (0.40, 0.035, 0.075) if style else (0.025, 0.18, 0.46))
    pants = material("Original trousers", (0.055, 0.065, 0.09))
    shoe = material("Original trainers", (0.75, 0.77, 0.79))
    white = material("Eye whites", (0.92, 0.92, 0.88))
    dark = material("Hair and eyes", (0.025, 0.014, 0.008))
    bpy.ops.object.armature_add()
    rig = bpy.context.object
    rig.name = "Original articulated human rig"
    bpy.ops.object.mode_set(mode="EDIT")
    rig.data.edit_bones.remove(rig.data.edit_bones[0])
    endpoints = joints(points)
    for name, (first, second) in endpoints.items():
        bone = rig.data.edit_bones.new(name)
        bone.head, bone.tail = first, second
    bpy.ops.object.mode_set(mode="OBJECT")
    scale = np.linalg.norm(points[23] - points[25]) / 0.425
    pelvis, shoulders = points[[23, 24]].mean(axis=0), points[[11, 12]].mean(axis=0)
    ellipsoid(
        "Shirt torso",
        (pelvis + shoulders) / 2,
        (0.215 * scale, 0.125 * scale, 0.285 * scale),
        shirt,
        rig,
        "torso",
    )
    ellipsoid(
        "Trouser pelvis", pelvis, (0.158 * scale, 0.12 * scale, 0.14 * scale), pants, rig, "torso"
    )
    head = shoulders + [0, -0.008 * scale, 0.20 * scale]
    ellipsoid("Head", head, (0.105 * scale, 0.10 * scale, 0.145 * scale), skin, rig, "head")
    ellipsoid(
        "Neck",
        shoulders + [0, 0, 0.055 * scale],
        (0.055 * scale, 0.055 * scale, 0.085 * scale),
        skin,
        rig,
        "head",
    )
    ellipsoid(
        "Hair",
        head + [0, 0.015 * scale, 0.065 * scale],
        (0.108 * scale, 0.095 * scale, 0.095 * scale),
        dark,
        rig,
        "head",
    )
    for side in (-1, 1):
        eye = head + [side * 0.040 * scale, -0.090 * scale, 0.020 * scale]
        ellipsoid("Eye", eye, (0.023 * scale, 0.013 * scale, 0.014 * scale), white, rig, "head")
        ellipsoid(
            "Iris",
            eye + [0, -0.012 * scale, 0],
            (0.009 * scale, 0.004 * scale, 0.009 * scale),
            dark,
            rig,
            "head",
        )
        ellipsoid(
            "Ear",
            head + [side * 0.105 * scale, 0, 0],
            (0.021 * scale, 0.025 * scale, 0.038 * scale),
            skin,
            rig,
            "head",
        )
    ellipsoid(
        "Nose",
        head + [0, -0.104 * scale, -0.005 * scale],
        (0.019 * scale, 0.030 * scale, 0.032 * scale),
        skin,
        rig,
        "head",
    )
    ellipsoid(
        "Mouth",
        head + [0, -0.095 * scale, -0.052 * scale],
        (0.036 * scale, 0.006 * scale, 0.007 * scale),
        dark,
        rig,
        "head",
    )
    for name, (first, second) in endpoints.items():
        if name in ("torso", "head"):
            continue
        if name.startswith("foot"):
            ellipsoid(
                name,
                np.asarray(first) + [0, -0.045 * scale, -0.035 * scale],
                (0.062 * scale, 0.145 * scale, 0.045 * scale),
                shoe,
                rig,
                name,
            )
        else:
            radius = (
                0.073 if name.startswith("thigh") else 0.050 if name.startswith("shin") else 0.043
            ) * scale
            segment(
                name,
                first,
                second,
                radius,
                pants if "thigh" in name or "shin" in name else skin,
                rig,
            )
            ellipsoid(
                name + " joint",
                first,
                (radius, radius, radius),
                pants if "thigh" in name or "shin" in name else skin,
                rig,
                name,
            )
    for side, wrist, bone in (("l", 15, "forearm_l"), ("r", 16, "forearm_r")):
        ellipsoid(
            "Hand " + side,
            points[wrist] + [0, 0, -0.035 * scale],
            (0.035 * scale, 0.028 * scale, 0.070 * scale),
            skin,
            rig,
            bone,
        )
    return rig


def pose_actor(rig, points):
    for name, (first, second) in joints(points).items():
        rotation = (Vector(second) - Vector(first)).to_track_quat("Y", "Z")
        rig.pose.bones[name].matrix = (
            Matrix.Translation(Vector(first)) @ rotation.to_matrix().to_4x4()
        )
    bpy.context.view_layer.update()


def setup_scene(body):
    # This script is invoked only in a fresh --factory-startup background process.
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x, scene.render.resolution_y = 360, 640
    scene.render.resolution_percentage = 100
    scene.render.fps = 30
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.world.color = (0.35, 0.35, 0.35)
    floor = material("Original studio floor", (0.43, 0.45, 0.48))
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -0.01))
    bpy.context.object.data.materials.append(floor)
    for location, power, size in (((-3, -4, 5), 700, 5), ((3, -1, 3), 400, 4)):
        bpy.ops.object.light_add(type="AREA", location=location)
        light = bpy.context.object
        light.data.energy, light.data.shape, light.data.size = power, "DISK", size
        light.rotation_euler = (
            (Vector((0, 0, 1)) - light.location).to_track_quat("-Z", "Y").to_euler()
        )
    bpy.ops.object.camera_add(location=(0, -body["distance"], body["camera_height"]))
    camera = bpy.context.object
    camera.rotation_euler = (
        (Vector((0, 0, body["camera_height"])) - camera.location)
        .to_track_quat("-Z", "Y")
        .to_euler()
    )
    camera.data.lens = body["focal_pixels"] / 720 * 36
    camera.data.sensor_width = 36
    camera.data.sensor_fit = "HORIZONTAL"
    scene.camera = camera
    return scene


def main():
    if not bpy.app.background or "--factory-startup" not in sys.argv or bpy.data.filepath:
        raise RuntimeError("Run in a new Blender background process with --factory-startup")
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence", choices=("recovery", "mixed"))
    parser.add_argument("--style", type=int, default=0)
    parser.add_argument("--samples", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="Keep existing frames and render only missing ones"
    )
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    root = ROOT / "data" / args.sequence
    protocol = json.loads((root / "protocol.json").read_text())
    body = protocol["bodies"][args.style]
    archive = np.load(root / "world" / f"{body['identifier']}.npz")
    points = archive["points"]
    scene = setup_scene(body)
    rig = build_actor(points[0], args.style)

    output = root / ("samples" if args.samples else "renders") / body["identifier"]
    output.mkdir(parents=True, exist_ok=args.resume)
    frames = [0, 180, 390, 510, 550, 600] if args.samples else range(len(points))

    for frame in frames:
        scene.frame_set(frame + 1)
        pose_actor(rig, points[frame])
        frame_path = output / f"frame_{frame:04d}.png"
        if not args.resume or not frame_path.exists():
            scene.render.filepath = str(frame_path)
            bpy.ops.render.render(write_still=True)
    print("ORIGINAL_BLENDER_RENDER_COMPLETE", body["identifier"], len(frames))


if __name__ == "__main__":
    main()
