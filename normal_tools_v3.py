bl_info = {
    "name": "Normal Tools v3.0",
    "author": "Neo",
    "version": (3, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Normal Tools",
    "description": "法线工具集：智能压面、手动压面、解锁重置、硬边面选择、锁定法线、SG转法线",
    "category": "Mesh",
}

import bpy
import bmesh
from math import radians
from mathutils import Vector


# ------------------------------
# 通用工具
# ------------------------------

def _get_selected_mesh_objects(context):
    return [obj for obj in context.selected_objects if obj.type == "MESH"]


def _ensure_active_mesh(context):
    obj = context.active_object
    if not obj or obj.type != "MESH":
        return None
    return obj


def _read_loop_normals(mesh):
    """
    读取当前每个 loop 的法线（用于后续作为 custom split normals 写回）。
    """
    if hasattr(mesh, "calc_normals_split"):
        mesh.calc_normals_split()
    return [loop.normal.copy() for loop in mesh.loops]


def _write_loop_normals(mesh, loop_normals):
    """
    将 loop normals 写入自定义拆分法线层。
    """
    mesh.normals_split_custom_set([tuple(n) for n in loop_normals])
    mesh.update()


def _selected_components_from_bm(bm):
    """
    在编辑模式下，统一提取当前选中的点/线/面。
    """
    sel_verts = {v for v in bm.verts if v.select}
    sel_edges = {e for e in bm.edges if e.select}
    sel_faces = {f for f in bm.faces if f.select}

    # 允许用户只选点/面时，也能影响对应边
    for f in sel_faces:
        sel_edges.update(f.edges)
        sel_verts.update(f.verts)
    for e in list(sel_edges):
        sel_verts.update(e.verts)
    for v in list(sel_verts):
        sel_edges.update(v.link_edges)

    return sel_verts, sel_edges, sel_faces


def _target_verts_for_mode(obj, context):
    """
    按模式返回目标顶点：
    - OBJECT：全模型顶点
    - EDIT_MESH：仅当前选中的组件对应顶点
    """
    if context.mode == "OBJECT":
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        verts = list(bm.verts)
        return bm, verts

    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    sel_verts, _, _ = _selected_components_from_bm(bm)
    return bm, list(sel_verts)


def _cluster_faces_by_tolerance(faces, tolerance_rad, plane_eps):
    """
    按“法线夹角 + 共面距离”对面分组。
    分组策略：
    - 用每个 seed 面作为参考平面；
    - 满足角度与平面距离阈值的面归入同组；
    - 之后选择面积总和最大的组作为目标组。
    """
    remaining = set(faces)
    groups = []
    while remaining:
        seed = remaining.pop()
        # 退化面（零面积）可能导致法线长度为0，需跳过以避免 angle() 报错
        if seed.normal.length <= 1e-12:
            continue
        seed_n = seed.normal.normalized()
        seed_c = seed.calc_center_median()
        group = [seed]
        consumed = []
        for f in remaining:
            if f.normal.length <= 1e-12:
                continue
            ang = seed_n.angle(f.normal.normalized())
            if ang > tolerance_rad:
                continue
            dist = abs((f.calc_center_median() - seed_c).dot(seed_n))
            if dist <= plane_eps:
                group.append(f)
                consumed.append(f)
        for f in consumed:
            remaining.remove(f)
        groups.append(group)
    return groups


def _smart_flatten_on_object(obj, context, tolerance_deg):
    """
    智能法线压面：
    1) 获取目标顶点关联面；
    2) 依据容差角+共面距离分组；
    3) 选面积总和最大的面组；
    4) 计算面积加权平均法线；
    5) 写入对应 loop normal。
    """
    mesh = obj.data
    base_loop_normals = _read_loop_normals(mesh)

    bm, target_verts = _target_verts_for_mode(obj, context)
    if not target_verts:
        if context.mode == "OBJECT":
            bm.free()
        return 0

    tolerance_rad = radians(max(0.0, min(180.0, tolerance_deg)))
    changed_loops = 0

    # 使用模型包围盒尺度推导一个共面阈值，兼顾大小模型
    bbox = [Vector(v) for v in obj.bound_box] if obj.bound_box else []
    bbox_scale = (max((v.length for v in bbox), default=1.0))
    plane_eps = max(1e-5, bbox_scale * 1e-5)

    for v in target_verts:
        faces = [f for f in v.link_faces if f.is_valid]
        if not faces:
            continue

        groups = _cluster_faces_by_tolerance(faces, tolerance_rad, plane_eps)
        if not groups:
            continue

        # 选面积权重最大的面组
        best_group = max(groups, key=lambda g: sum(max(f.calc_area(), 1e-12) for f in g))

        # 面积加权平均法线
        weighted_n = Vector((0.0, 0.0, 0.0))
        total_area = 0.0
        for f in best_group:
            a = max(f.calc_area(), 1e-12)
            weighted_n += f.normal * a
            total_area += a
        if total_area <= 1e-12 or weighted_n.length <= 1e-12:
            continue
        weighted_n.normalize()

        # 仅修改该顶点在最佳分组面的 loop normal
        for f in best_group:
            for loop in f.loops:
                if loop.vert == v:
                    base_loop_normals[loop.index] = weighted_n.copy()
                    changed_loops += 1

    if context.mode == "OBJECT":
        bm.free()
    else:
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)

    _write_loop_normals(mesh, base_loop_normals)
    return changed_loops


def _set_edges_smooth(obj, context, smooth_value):
    mesh = obj.data
    if context.mode == "OBJECT":
        bm = bmesh.new()
        bm.from_mesh(mesh)
        for e in bm.edges:
            e.smooth = smooth_value
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        return

    bm = bmesh.from_edit_mesh(mesh)
    _, sel_edges, _ = _selected_components_from_bm(bm)
    target_edges = sel_edges if sel_edges else bm.edges
    for e in target_edges:
        e.smooth = smooth_value
    bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)


def _bake_current_normals_to_custom(obj):
    mesh = obj.data
    loop_normals = _read_loop_normals(mesh)
    _write_loop_normals(mesh, loop_normals)


def _clear_custom_normals_compat(obj, context):
    """
    兼容不同 Blender 版本的自定义法线清理方式：
    - 新旧 API 存在差异时，自动回退到原生 operator。
    """
    mesh = obj.data

    # 优先尝试 Mesh 直接 API（部分版本可用）
    if hasattr(mesh, "clear_custom_split_normals"):
        mesh.clear_custom_split_normals()
        mesh.update()
        return True

    # 回退：调用 Blender 原生清理操作符
    view_layer = context.view_layer
    prev_active = view_layer.objects.active
    prev_selected = list(context.selected_objects)
    prev_mode = context.mode

    try:
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        view_layer.objects.active = obj

        result = bpy.ops.mesh.customdata_custom_splitnormals_clear()
        mesh.update()
        return ('FINISHED' in result)
    except Exception:
        return False
    finally:
        # 恢复选择与活动对象
        bpy.ops.object.select_all(action="DESELECT")
        for o in prev_selected:
            if o and o.name in bpy.data.objects:
                o.select_set(True)
        if prev_active and prev_active.name in bpy.data.objects:
            view_layer.objects.active = prev_active

        # 恢复模式
        try:
            if prev_mode == "EDIT_MESH":
                bpy.ops.object.mode_set(mode="EDIT")
            elif prev_mode == "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass


# ------------------------------
# Operators
# ------------------------------

class NORMALTOOLS_OT_SmartFlatten(bpy.types.Operator):
    bl_idname = "normal_tools.smart_flatten"
    bl_label = "智能法线压面"
    bl_description = "基于容差角和共面检测，按面积权重计算法线并写入 Custom Split Normals"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = _ensure_active_mesh(context)
        return obj is not None and context.mode in {"OBJECT", "EDIT_MESH"}

    def execute(self, context):
        obj = context.active_object
        tol = context.scene.normal_tolerance
        changed = _smart_flatten_on_object(obj, context, tol)
        if context.mode == "EDIT_MESH" and changed == 0:
            self.report({"WARNING"}, "编辑模式下未检测到可处理的选中组件")
            return {"CANCELLED"}
        self.report({"INFO"}, f"智能压面完成，写入 {changed} 个 Loop 法线")
        return {"FINISHED"}


class NORMALTOOLS_OT_ManualFlatten(bpy.types.Operator):
    bl_idname = "normal_tools.manual_flatten"
    bl_label = "手动法线压面"
    bl_description = "将所选面的几何法线直接赋给顶点法线"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = _ensure_active_mesh(context)
        return obj is not None and context.mode == "EDIT_MESH"

    def execute(self, context):
        try:
            bpy.ops.mesh.set_normals_from_faces()
            self.report({"INFO"}, "手动法线压面完成")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, f"执行失败: {e}")
            return {"CANCELLED"}


class NORMALTOOLS_OT_UnlockReset(bpy.types.Operator):
    bl_idname = "normal_tools.unlock_reset"
    bl_label = "手动解锁法线/移除平滑组"
    bl_description = "清除硬边并移除 Custom Split Normals"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = _ensure_active_mesh(context)
        return obj is not None and context.mode in {"OBJECT", "EDIT_MESH"}

    def execute(self, context):
        obj = context.active_object
        _set_edges_smooth(obj, context, True)
        ok = _clear_custom_normals_compat(obj, context)
        if not ok:
            self.report({"ERROR"}, "清理自定义法线失败（版本接口差异）")
            return {"CANCELLED"}
        self.report({"INFO"}, "已清除硬边并重置法线")
        return {"FINISHED"}


class NORMALTOOLS_OT_SelectHardEdgeFaces(bpy.types.Operator):
    bl_idname = "normal_tools.select_hard_edge_faces"
    bl_label = "智能选择硬边面"
    bl_description = "选择所有边均为硬边的面"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = _ensure_active_mesh(context)
        return obj is not None and context.mode == "EDIT_MESH"

    def execute(self, context):
        obj = context.active_object
        bm = bmesh.from_edit_mesh(obj.data)
        count = 0
        for f in bm.faces:
            if f.edges and all((not e.smooth) for e in f.edges):
                if not f.select:
                    count += 1
                f.select = True
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        self.report({"INFO"}, f"已选择 {count} 个全硬边面")
        return {"FINISHED"}


class NORMALTOOLS_OT_LockPolyNormals(bpy.types.Operator):
    bl_idname = "normal_tools.lock_poly_normals"
    bl_label = "修复切线 / 锁定法线"
    bl_description = "硬边化并将当前显示法线固化到 Custom Split Normals"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = _ensure_active_mesh(context)
        return obj is not None and context.mode in {"OBJECT", "EDIT_MESH"}

    def execute(self, context):
        obj = context.active_object
        # 先读取当前法线结果，再硬边化并写入 custom normals
        current_normals = _read_loop_normals(obj.data)
        _set_edges_smooth(obj, context, False)
        _write_loop_normals(obj.data, current_normals)
        self.report({"INFO"}, "锁定法线完成")
        return {"FINISHED"}


class NORMALTOOLS_OT_SGToNormals(bpy.types.Operator):
    bl_idname = "normal_tools.sg_to_normals"
    bl_label = "光滑组转法线"
    bl_description = "将当前软硬边视觉结果烘焙为 Custom Split Normals（破坏性）"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = _ensure_active_mesh(context)
        return obj is not None and context.mode in {"OBJECT", "EDIT_MESH"}

    def execute(self, context):
        obj = context.active_object
        _bake_current_normals_to_custom(obj)
        self.report({"INFO"}, "已将光滑组结果写入自定义法线")
        return {"FINISHED"}


# ------------------------------
# Panel
# ------------------------------

class NORMALTOOLS_PT_MainPanel(bpy.types.Panel):
    bl_label = "法线工具 v3.0"
    bl_idname = "NORMALTOOLS_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Normal Tools"

    def draw(self, context):
        layout = self.layout
        scene = context.scene

        col = layout.column(align=True)
        col.prop(scene, "normal_tolerance", text="智能压面容差")
        col.operator("normal_tools.smart_flatten", icon="MOD_SMOOTH")

        layout.separator()
        col = layout.column(align=True)
        col.operator("normal_tools.manual_flatten", icon="NORMALS_FACE")
        col.operator("normal_tools.unlock_reset", icon="LOOP_BACK")
        col.operator("normal_tools.select_hard_edge_faces", icon="FACESEL")
        col.operator("normal_tools.lock_poly_normals", icon="LOCKED")
        col.operator("normal_tools.sg_to_normals", icon="SNAP_NORMAL")


classes = (
    NORMALTOOLS_OT_SmartFlatten,
    NORMALTOOLS_OT_ManualFlatten,
    NORMALTOOLS_OT_UnlockReset,
    NORMALTOOLS_OT_SelectHardEdgeFaces,
    NORMALTOOLS_OT_LockPolyNormals,
    NORMALTOOLS_OT_SGToNormals,
    NORMALTOOLS_PT_MainPanel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.Scene.normal_tolerance = bpy.props.FloatProperty(
        name="法线容差",
        description="智能法线压面的角度容差（度）",
        default=80.0,
        min=0.0,
        max=180.0,
        subtype="ANGLE",
        unit="ROTATION",
    )


def unregister():
    if hasattr(bpy.types.Scene, "normal_tolerance"):
        del bpy.types.Scene.normal_tolerance

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()

