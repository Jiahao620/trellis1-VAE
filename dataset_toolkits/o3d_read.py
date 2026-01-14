import open3d as o3d
mesh = o3d.io.read_triangle_mesh("output.ply")
print(mesh)