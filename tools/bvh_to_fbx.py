import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if not argv:
    sys.exit("usage: blender -b --python tools/bvh_to_fbx.py -- input.bvh [output.fbx]")
src = argv[0]
dst = argv[1] if len(argv) > 1 else src.rsplit(".", 1)[0] + ".fbx"

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_anim.bvh(filepath=src, global_scale=0.01, rotate_mode="NATIVE",
                        update_scene_fps=True, update_scene_duration=True)
bpy.ops.export_scene.fbx(filepath=dst, use_selection=False, bake_anim=True, add_leaf_bones=False,
                         armature_nodetype="NULL", object_types={"ARMATURE"},
                         apply_scale_options="FBX_SCALE_ALL", apply_unit_scale=True)
print("FBX written to", dst)
