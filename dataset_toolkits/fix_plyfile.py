import bpy
import sys

# -----------------------------
# Parse args
# -----------------------------
argv = sys.argv
argv = argv[argv.index("--") + 1:]
if len(argv) != 2:
    raise RuntimeError("Usage: blender -b -P sanitize_ply.py -- in.ply out.ply")

in_ply, out_ply = argv

# -----------------------------
# Reset scene (important!)
# -----------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)

# -----------------------------
# Import PLY
# -----------------------------
bpy.ops.import_mesh.ply(filepath=in_ply)

if not bpy.context.selected_objects:
    raise RuntimeError("No mesh imported")

obj = bpy.context.selected_objects[0]
bpy.context.view_layer.objects.active = obj

mesh = obj.data

# -----------------------------
# Remove dangerous data
# -----------------------------

# 1. Remove shape keys
# if mesh.shape_keys:
#     bpy.ops.object.shape_key_remove(all=True)

# 2. Remove vertex groups
# obj.vertex_groups.clear()

# 3. Remove UVs (optional but recommended)
# mesh.uv_layers.clear()
# for uv in list(mesh.uv_layers):
#     mesh.uv_layers.remove(uv)

# -----------------------------
# Apply transforms
# -----------------------------
bpy.ops.object.transform_apply(
    location=True,
    rotation=True,
    scale=True
)


# -----------------------------
# Export clean PLY
# -----------------------------
bpy.ops.export_mesh.ply(
    filepath=out_ply,
    use_ascii=False,
    use_normals=True,
    use_uv_coords=False,
    use_colors=True
)

print(f"[OK] Clean PLY written to: {out_ply}")