bl_info = {
    "name": "MoCap Live (ADB)",
    "author": "MoCap ADB",
    "version": (1, 0, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar > MoCap",
    "description": "Motion capture en vivo desde la cámara de un teléfono Android",
    "category": "Animation",
}

import json
import re
import socket

import bpy
import bmesh
from mathutils import Matrix, Quaternion, Vector

BONES = [
    ("Hips", None, "Spine"), ("Spine", "Hips", "Spine1"), ("Spine1", "Spine", "Neck"),
    ("Neck", "Spine1", "Head"), ("Head", "Neck", "HeadTop"),
    ("LeftShoulder", "Spine1", "LeftArm"), ("LeftArm", "LeftShoulder", "LeftForeArm"),
    ("LeftForeArm", "LeftArm", "LeftHand"), ("LeftHand", "LeftForeArm", "LeftHandEnd"),
    ("RightShoulder", "Spine1", "RightArm"), ("RightArm", "RightShoulder", "RightForeArm"),
    ("RightForeArm", "RightArm", "RightHand"), ("RightHand", "RightForeArm", "RightHandEnd"),
    ("LeftUpLeg", "Hips", "LeftLeg"), ("LeftLeg", "LeftUpLeg", "LeftFoot"),
    ("LeftFoot", "LeftLeg", "LeftToeBase"), ("LeftToeBase", "LeftFoot", "LeftToeEnd"),
    ("RightUpLeg", "Hips", "RightLeg"), ("RightLeg", "RightUpLeg", "RightFoot"),
    ("RightFoot", "RightLeg", "RightToeBase"), ("RightToeBase", "RightFoot", "RightToeEnd"),
]
FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
BODY_COUNT = len(BONES)
for _s in ("Left", "Right"):
    for _f in FINGERS:
        for _i in (1, 2, 3):
            BONES.append((f"{_s}Hand{_f}{_i}", f"{_s}Hand" if _i == 1 else f"{_s}Hand{_f}{_i - 1}",
                          f"{_s}Hand{_f}{_i + 1}"))
TAIL = {b[0]: b[2] for b in BONES}
REST = {
    "Hips": (0, 1.0, 0), "Spine": (0, 1.1, 0), "Spine1": (0, 1.3, 0), "Neck": (0, 1.5, 0),
    "Head": (0, 1.6, 0), "HeadTop": (0, 1.78, 0), "LeftShoulder": (0.03, 1.45, 0),
    "LeftArm": (0.18, 1.45, 0), "LeftForeArm": (0.46, 1.45, 0), "LeftHand": (0.72, 1.45, 0),
    "LeftHandEnd": (0.82, 1.45, 0), "LeftUpLeg": (0.1, 0.95, 0), "LeftLeg": (0.1, 0.52, 0),
    "LeftFoot": (0.1, 0.08, 0), "LeftToeBase": (0.1, 0.01, 0.13), "LeftToeEnd": (0.1, 0.01, 0.2),
}
_W = (0.72, 1.45, 0.0)
for _f, (_b, _lens) in {"Index": ((0.095, 0, 0.030), (0.040, 0.025, 0.020)),
                        "Middle": ((0.097, 0, 0.008), (0.045, 0.028, 0.022)),
                        "Ring": ((0.092, 0, -0.013), (0.042, 0.027, 0.021)),
                        "Pinky": ((0.085, 0, -0.032), (0.032, 0.020, 0.018))}.items():
    _p = [_W[0] + _b[0], _W[1] + _b[1], _W[2] + _b[2]]
    REST[f"LeftHand{_f}1"] = tuple(_p)
    for _i, _L in enumerate(_lens):
        _p = [_p[0] + _L, _p[1], _p[2]]
        REST[f"LeftHand{_f}{_i + 2}"] = tuple(_p)
_n = (0.7 ** 2 + 0.15 ** 2 + 0.7 ** 2) ** 0.5
_d = (0.7 / _n, -0.15 / _n, 0.7 / _n)
_p = [_W[0] + 0.022, _W[1] - 0.008, _W[2] + 0.022]
REST["LeftHandThumb1"] = tuple(_p)
for _i, _L in enumerate((0.040, 0.032, 0.026)):
    _p = [_p[0] + _d[0] * _L, _p[1] + _d[1] * _L, _p[2] + _d[2] * _L]
    REST[f"LeftHandThumb{_i + 2}"] = tuple(_p)
for _k in list(REST):
    if _k.startswith("Left"):
        _x, _y, _z = REST[_k]
        REST["Right" + _k[4:]] = (-_x, _y, _z)


def yup_to_blender(v):
    return Vector((v[0], -v[2], v[1]))


def quat_to_blender(q):
    x, y, z, w = q
    return Quaternion((w, x, -z, y))


def canon_dir(b):
    return (yup_to_blender(REST[TAIL[b]]) - yup_to_blender(REST[b])).normalized()


ALIASES = {
    "Hips": ["hips", "pelvis", "hip", "spine"],
    "Spine": ["spine", "spine01", "spine001", "abdomen"],
    "Spine1": ["spine1", "spine2", "chest", "spine02", "spine003", "spine03", "upperchest"],
    "Neck": ["neck", "neck01", "spine004"],
    "Head": ["head", "spine006"],
    "LeftShoulder": ["leftshoulder", "claviclel", "shoulderl", "lclavicle"],
    "LeftArm": ["leftarm", "upperarml", "leftupperarm", "lupperarm"],
    "LeftForeArm": ["leftforearm", "lowerarml", "forearml", "leftlowerarm", "lforearm"],
    "LeftHand": ["lefthand", "handl", "lhand"],
    "LeftUpLeg": ["leftupleg", "thighl", "leftupperleg", "lthigh"],
    "LeftLeg": ["leftleg", "calfl", "shinl", "leftlowerleg", "lcalf"],
    "LeftFoot": ["leftfoot", "footl", "lfoot"],
    "LeftToeBase": ["lefttoebase", "balll", "toel", "lefttoes", "ltoe"],
}
for _k in list(ALIASES):
    if _k.startswith("Left"):
        ALIASES["Right" + _k[4:]] = [re.sub(r"l$", "r", re.sub(r"^l(?=[a-z])", "r", a.replace("left", "right")))
                                     if "left" not in a else a.replace("left", "right") for a in ALIASES[_k]]


def _norm(name):
    n = name.lower()
    n = re.sub(r"^mixamorig\d*[:_]?", "", n)
    n = re.sub(r"^(def|org|bip\d*)[-_ .]", "", n)
    return re.sub(r"[^a-z0-9]", "", n)


def auto_map(arm_data):
    names = {b.name: _norm(b.name) for b in arm_data.bones}
    mapping = {}
    used = set()
    for canon in ALIASES:
        cands = ALIASES[canon]
        for alias in cands:
            hit = next((n for n, k in names.items() if k == alias and n not in used), None)
            if hit:
                mapping[canon] = hit
                used.add(hit)
                break
    fkeys = {"Thumb": r"thumb", "Index": r"index|pointer", "Middle": r"middle", "Ring": r"ring",
             "Pinky": r"pinky|little"}
    for side in ("Left", "Right"):
        if side + "Hand" not in mapping:
            continue
        hand = arm_data.bones[mapping[side + "Hand"]]
        for f, rx in fkeys.items():
            def is_f(b, rx=rx):
                n = b.name.lower()
                return re.search(rx, n) and not re.search(r"metacarpal|palm", n)
            start, queue = None, list(hand.children)
            while queue and start is None:
                b = queue.pop(0)
                if is_f(b):
                    start = b
                else:
                    queue.extend(b.children)
            c = start
            for i in (1, 2, 3):
                if c is None:
                    break
                mapping[f"{side}Hand{f}{i}"] = c.name
                c = next((k for k in c.children if is_f(k)), None)
    bones = arm_data.bones
    chest = next((bones[mapping[k]].parent for k in ("Neck", "LeftShoulder", "RightShoulder")
                  if k in mapping and bones[mapping[k]].parent), None)
    if chest and "Hips" in mapping and chest.name != mapping["Hips"]:
        chain = []
        c = chest
        while c and c.name != mapping["Hips"]:
            chain.insert(0, c)
            c = c.parent
        if c is not None and chain:
            mapping["Spine1"] = chest.name
            if len(chain) >= 2:
                mapping["Spine"] = chain[0].name
            else:
                mapping.pop("Spine", None)
    return mapping


def spine_blend(arm_data, mapping):
    if "Spine" not in mapping or "Spine1" not in mapping:
        return {}
    mids = []
    c = arm_data.bones[mapping["Spine1"]].parent
    while c and c.name != mapping["Spine"]:
        mids.insert(0, c.name)
        c = c.parent
    if c is None:
        return {}
    return {n: (i + 1) / (len(mids) + 1) for i, n in enumerate(mids)}


class _State:
    sock = None
    arm_name = ""
    bind = None
    last_msg = None
    frames = 0
    rec_t0 = None
    status = "Detenido"


S = _State()


def bind_armature(arm):
    data = arm.data
    mapping = auto_map(data)
    if "Hips" not in mapping:
        raise RuntimeError("No se encontró el hueso de cadera (Hips/pelvis)")
    Mw = arm.matrix_world
    Rw = Mw.to_3x3().normalized().to_quaternion()
    rest_q = {b.name: b.matrix_local.to_3x3().normalized().to_quaternion() for b in data.bones}
    rev = {v: k for k, v in mapping.items()}
    corr = {}
    for canon, bname in mapping.items():
        b = data.bones[bname]
        head = Mw @ b.head_local
        tail_bone = mapping.get(TAIL[canon])
        if tail_bone:
            tail = Mw @ data.bones[tail_bone].head_local
        else:
            kids = [c for c in b.children if "thumb" not in c.name.lower()] or list(b.children)
            tail = (Mw @ (sum((c.head_local for c in kids), Vector()) / len(kids))) if kids                 else Mw @ b.tail_local
        d = tail - head
        corr[bname] = d.normalized().rotation_difference(canon_dir(canon)) if d.length > 1e-6 else Quaternion()
    order = []

    def walk(b):
        order.append(b.name)
        for c in b.children:
            walk(c)
    for b in data.bones:
        if b.parent is None:
            walk(b)
    zs = [(Mw @ b.head_local).z for b in data.bones] + [(Mw @ b.tail_local).z for b in data.bones]
    hips = data.bones[mapping["Hips"]]
    hips_h = (Mw @ hips.head_local).z - min(zs)
    return {
        "mapping": mapping, "rev": rev, "rest_q": rest_q, "corr": corr, "order": order,
        "blend": spine_blend(data, mapping),
        "shapes": face_shapes(arm),
        "parent": {b.name: (b.parent.name if b.parent else None) for b in data.bones},
        "Rw": Rw, "Mw_inv3": Mw.inverted().to_3x3(), "hips": mapping["Hips"],
        "scale": max(0.1, hips_h) / 1.0,
    }


def _shape_norm(n):
    n = re.sub(r"^.*[.:|]", "", n.lower())
    n = re.sub(r"^(arkit|bs|blendshape\d*)_?", "", n)
    return re.sub(r"[_\s-]", "", n)


def face_shapes(arm):
    out = {}
    for ob in bpy.data.objects:
        if ob.type != "MESH" or not ob.data.shape_keys:
            continue
        uses = ob.parent == arm or any(m.type == "ARMATURE" and m.object == arm for m in ob.modifiers)
        if not uses:
            continue
        for kb in ob.data.shape_keys.key_blocks[1:]:
            out.setdefault(_shape_norm(kb.name), []).append((ob.name, kb.name))
    return out


def apply_face(B, face, keyframe=None):
    for name, v in face.items():
        for ob_name, kb_name in B["shapes"].get(_shape_norm(name), ()):
            ob = bpy.data.objects.get(ob_name)
            if ob is None:
                continue
            kb = ob.data.shape_keys.key_blocks.get(kb_name)
            if kb is None:
                continue
            kb.value = v
            if keyframe is not None:
                kb.keyframe_insert("value", frame=keyframe)


def apply_pose(arm, B, msg, keyframe=None):
    rot = msg.get("rot", {})
    Rw, Rw_inv = B["Rw"], B["Rw"].inverted()
    rest_q, parent = B["rest_q"], B["parent"]
    pose_arm = {}
    pbones = arm.pose.bones
    mp = B["mapping"]
    delta = {c: quat_to_blender(rot[c]) @ B["corr"][mp[c]] for c in mp if c in rot}
    for name in B["order"]:
        pb = pbones.get(name)
        if pb is None:
            continue
        canon = B["rev"].get(name)
        p = parent[name]
        if canon and canon in delta:
            A = Rw_inv @ delta[canon] @ Rw @ rest_q[name]
        elif name in B["blend"] and "Spine" in delta and "Spine1" in delta:
            Dm = delta["Spine"].slerp(delta["Spine1"], B["blend"][name])
            A = Rw_inv @ Dm @ Rw @ rest_q[name]
        elif p:
            A = pose_arm[p] @ rest_q[p].inverted() @ rest_q[name]
        else:
            A = rest_q[name]
        pose_arm[name] = A
        basis = (rest_q[name].inverted() @ rest_q[p] @ pose_arm[p].inverted() @ A) if p \
            else rest_q[name].inverted() @ A
        if pb.rotation_mode != "QUATERNION":
            pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = basis
        if keyframe is not None and (canon or p is None or name in B["blend"]):
            pb.keyframe_insert("rotation_quaternion", frame=keyframe, group=name)
    if "root" in msg:
        r = msg["root"]
        d_world = yup_to_blender((r[0] - REST["Hips"][0], r[1] - REST["Hips"][1], r[2] - REST["Hips"][2]))
        d_arm = B["Mw_inv3"] @ (d_world * B["scale"])
        pb = pbones.get(B["hips"])
        if pb:
            pb.location = rest_q[B["hips"]].inverted() @ d_arm
            if keyframe is not None:
                pb.keyframe_insert("location", frame=keyframe, group=pb.name)
    if msg.get("face") and B.get("shapes"):
        apply_face(B, msg["face"], keyframe)


def _timer():
    if S.sock is None:
        return None
    msg = None
    try:
        while True:
            data, _ = S.sock.recvfrom(65535)
            m = json.loads(data)
            if m.get("type") == "pose":
                msg = m
    except (BlockingIOError, socket.timeout, OSError):
        pass
    arm = bpy.data.objects.get(S.arm_name)
    if msg and arm and S.bind:
        props = bpy.context.scene.mocap_live
        key = None
        if props.recording:
            if S.rec_t0 is None:
                S.rec_t0 = msg["t"]
            sc = bpy.context.scene
            key = sc.frame_start + round((msg["t"] - S.rec_t0) * sc.render.fps / sc.render.fps_base)
            sc.frame_current = key
        else:
            S.rec_t0 = None
        try:
            apply_pose(arm, S.bind, msg, key)
            S.frames += 1
            S.status = f"Recibiendo · frame {S.frames} · calidad {msg.get('q', 0):.0f}%"
        except Exception as e:
            S.status = f"Error: {e}"
    return 1.0 / 120.0


def start_listener(arm, port=39540):
    stop_listener()
    S.bind = bind_armature(arm)
    S.arm_name = arm.name
    S.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    S.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    S.sock.bind(("127.0.0.1", port))
    S.sock.setblocking(False)
    S.frames = 0
    n_sh = len(S.bind["shapes"])
    S.status = f"Escuchando UDP {port}…" + (f" · {n_sh} expresiones" if n_sh else "")
    bpy.app.timers.register(_timer, first_interval=0.01)
    return S.bind


def stop_listener():
    if S.sock:
        S.sock.close()
    S.sock = None
    if bpy.app.timers.is_registered(_timer):
        bpy.app.timers.unregister(_timer)
    S.status = "Detenido"


def reset_pose(arm):
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion()
        pb.location = Vector()


def create_demo_character(context, name="MoCapDemo"):
    coll = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if coll.name not in context.scene.collection.children:
        context.scene.collection.children.link(coll)
    arm_data = bpy.data.armatures.new(name + "_Rig")
    arm = bpy.data.objects.new(name + "_Rig", arm_data)
    coll.objects.link(arm)
    view_layer = context.view_layer
    for o in context.selected_objects:
        o.select_set(False)
    arm.select_set(True)
    view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = {}
    for bname, parent, tail in BONES:
        b = arm_data.edit_bones.new(bname)
        b.head = yup_to_blender(REST[bname])
        b.tail = yup_to_blender(REST[tail])
        if parent:
            b.parent = eb[parent]
        eb[bname] = b
    for bname in eb:
        eb[bname].align_roll(Vector((0, -1, 0)) if "Foot" not in bname and "Toe" not in bname else Vector((0, 0, 1)))
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_data.display_type = "STICK"
    arm.show_in_front = True

    def mat(nm, col):
        m = bpy.data.materials.get(nm) or bpy.data.materials.new(nm)
        m.diffuse_color = col
        return m
    m_body, m_left = mat("MoCapBody", (0.85, 0.87, 0.9, 1)), mat("MoCapLeft", (0.95, 0.62, 0.28, 1))
    radius = {"Hips": .11, "Spine": .12, "Spine1": .14, "Neck": .05, "Arm": .055, "ForeArm": .045,
              "Hand": .04, "UpLeg": .075, "Leg": .06, "Foot": .045, "ToeBase": .035, "Shoulder": .05}
    for bname, _p, tail in BONES:
        h, t = yup_to_blender(REST[bname]), yup_to_blender(REST[tail])
        d = t - h
        bm = bmesh.new()
        if bname == "Head":
            bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=0.11)
            M = Matrix.Translation(h + d * 0.45)
        else:
            key = bname.replace("Left", "").replace("Right", "")
            r = radius.get(key, (0.011 if "Thumb" in key else 0.009) if key.startswith("Hand") else 0.05)
            bmesh.ops.create_cone(bm, cap_ends=True, segments=14, radius1=r, radius2=r * 0.85, depth=d.length)
            M = Matrix.Translation(h + d * 0.5) @ Vector((0, 0, 1)).rotation_difference(d.normalized()).to_matrix().to_4x4()
        bmesh.ops.transform(bm, matrix=M, verts=bm.verts)
        me = bpy.data.meshes.new(f"{name}_{bname}")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(m_left if bname.startswith("Left") else m_body)
        ob = bpy.data.objects.new(f"{name}_{bname}", me)
        coll.objects.link(ob)
        ob.parent = arm
        ob.parent_type = "BONE"
        ob.parent_bone = bname
        bone = arm_data.bones[bname]
        ob.matrix_parent_inverse = (arm.matrix_world @ bone.matrix_local
                                    @ Matrix.Translation((0, bone.length, 0))).inverted()
    for o in context.selected_objects:
        o.select_set(False)
    arm.select_set(True)
    view_layer.objects.active = arm
    return arm


class MocapProps(bpy.types.PropertyGroup):
    port: bpy.props.IntProperty(name="Puerto UDP", default=39540, min=1024, max=65535)
    recording: bpy.props.BoolProperty(name="Grabar keyframes", default=False)


class MOCAP_OT_start(bpy.types.Operator):
    bl_idname = "mocap.start"
    bl_label = "Conectar al armature activo"
    bl_description = "Enlaza el armature seleccionado (en pose de reposo) y empieza a recibir"

    def execute(self, context):
        arm = context.active_object
        if not arm or arm.type != "ARMATURE":
            self.report({"ERROR"}, "Selecciona un armature")
            return {"CANCELLED"}
        try:
            reset_pose(arm)
            context.view_layer.update()
            B = start_listener(arm, context.scene.mocap_live.port)
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        missing = [b for b, *_ in BONES if b not in B["mapping"]]
        self.report({"INFO"}, f"{len(B['mapping'])} huesos mapeados" + (f"; sin: {', '.join(missing)}" if missing else ""))
        return {"FINISHED"}


class MOCAP_OT_stop(bpy.types.Operator):
    bl_idname = "mocap.stop"
    bl_label = "Detener"

    def execute(self, context):
        stop_listener()
        context.scene.mocap_live.recording = False
        return {"FINISHED"}


class MOCAP_OT_reset(bpy.types.Operator):
    bl_idname = "mocap.reset_pose"
    bl_label = "Volver a reposo"

    def execute(self, context):
        arm = context.active_object
        if arm and arm.type == "ARMATURE":
            reset_pose(arm)
        return {"FINISHED"}


class MOCAP_OT_demo(bpy.types.Operator):
    bl_idname = "mocap.create_demo"
    bl_label = "Crear personaje demo"

    def execute(self, context):
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        create_demo_character(context)
        return {"FINISHED"}


class MOCAP_PT_panel(bpy.types.Panel):
    bl_label = "MoCap Live (ADB)"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MoCap"

    def draw(self, context):
        p = context.scene.mocap_live
        col = self.layout.column(align=True)
        col.operator("mocap.create_demo", icon="ARMATURE_DATA")
        col.separator()
        col.prop(p, "port")
        if S.sock is None:
            col.operator("mocap.start", icon="PLAY")
        else:
            col.operator("mocap.stop", icon="PAUSE")
            col.prop(p, "recording", toggle=True, icon="REC")
        col.operator("mocap.reset_pose", icon="ARMATURE_DATA")
        col.separator()
        col.label(text=S.status)
        if S.arm_name:
            col.label(text=f"Armature: {S.arm_name}")


CLASSES = (MocapProps, MOCAP_OT_start, MOCAP_OT_stop, MOCAP_OT_reset, MOCAP_OT_demo, MOCAP_PT_panel)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.mocap_live = bpy.props.PointerProperty(type=MocapProps)


def unregister():
    stop_listener()
    del bpy.types.Scene.mocap_live
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
