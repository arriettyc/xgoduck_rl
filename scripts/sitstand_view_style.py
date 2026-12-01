"""Display-only cream/lemon palette for the combined XgoDuck CAD meshes."""

import mujoco
from mjviser.conversions import get_body_name, merge_geoms
import numpy as np


CREAM = (235, 228, 210, 255)
LEMON = (244, 239, 50, 255)
CHARCOAL = (40, 44, 47, 255)
METAL = (145, 151, 154, 255)


def style_environment(server, scene, model):
    server.gui.configure_theme(dark_mode=True)
    server.scene.set_background_image(
        np.full((2, 2, 3), (15, 20, 30), dtype=np.uint8), format="png")
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        body = get_body_name(model, int(model.geom_bodyid[g]))
        grid = server.scene.get_handle_by_name(f"/fixed_bodies/{body}/{model.geom(g).name}")
        if grid is not None:
            grid.plane_color = (35, 70, 110)
            grid.plane_opacity = 1.
            grid.cell_color = (65, 105, 145)
            grid.section_color = (100, 145, 185)
            grid.cell_size = .05
            grid.section_size = .25


def style_duck(server, model, data, num_envs=1):
    """Create colored render meshes without changing the MuJoCo model.

    STL assets combine covers and mechanisms. Surface masks approximate the
    beak and foot accents; they are not separate mechanical parts or textures.
    """
    torso = model.body("robot/trunk_base").id
    torso_rotation = data.xmat[torso].reshape(3, 3)
    handles = []
    for body_id in range(model.nbody):
        geoms = [g for g in range(model.ngeom)
                 if model.geom_bodyid[g] == body_id and model.geom_group[g] == 2
                 and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        if not geoms:
            continue
        body_name = get_body_name(model, body_id)
        name = body_name.split("/")[-1]
        mesh = merge_geoms(model, geoms)
        centres_world = (mesh.triangles_center @ data.xmat[body_id].reshape(3, 3).T
                         + data.xpos[body_id])
        centres = (centres_world-data.xpos[torso]) @ torso_rotation
        span = np.maximum(np.ptp(centres, axis=0), 1e-9)
        relative = (centres-centres.min(axis=0))/span
        colors = np.tile(CHARCOAL, (len(mesh.faces), 1)).astype(np.uint8)
        if name in ("trunk_base", "upper_leg_left", "upper_leg_right"):
            colors[:] = CREAM
        elif name == "jaw_soft":
            colors[:] = CREAM
            colors[relative[:, 2] < .32] = LEMON
        elif name in ("ankle_left", "ankle_right"):
            colors[relative[:, 2] < .48] = LEMON
        elif name in ("hip_l", "hip_l_2", "yaw_roll_motion"):
            colors[:] = METAL
        mesh.visual.face_colors = colors
        # The stock meshes remain owned/updated by mjviser but are hidden.
        original = server.scene.get_handle_by_name(f"/bodies/{body_name}/group2")
        if original is not None:
            original.visible = False
        if num_envs == 1:
            handle = server.scene.add_mesh_trimesh(
                f"/duck_style/{body_name}", mesh,
                position=data.xpos[body_id], wxyz=data.xquat[body_id])
        else:
            handle = server.scene.add_batched_meshes_trimesh(
                f"/duck_style/{body_name}", mesh,
                batched_positions=np.repeat(data.xpos[body_id][None], num_envs, axis=0),
                batched_wxyzs=np.repeat(data.xquat[body_id][None], num_envs, axis=0))
        handles.append((body_id, handle))
    return handles
