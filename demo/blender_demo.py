import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "blender_addon"))

import mocap_live

try:
    mocap_live.register()
except ValueError:
    pass

for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)

arm = mocap_live.create_demo_character(bpy.context)
bpy.ops.mesh.primitive_plane_add(size=6)
bpy.context.view_layer.objects.active = arm
arm.select_set(True)
mocap_live.start_listener(arm, 39540)

for area in bpy.context.screen.areas if bpy.context.screen else []:
    if area.type == "VIEW_3D":
        for space in area.spaces:
            if space.type == "VIEW_3D":
                space.shading.type = "SOLID"
                space.shading.color_type = "MATERIAL"
print("MoCap demo ready: listening on UDP 39540 (Sidebar N > MoCap)")
