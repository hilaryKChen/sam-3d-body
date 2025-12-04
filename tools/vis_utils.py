# Copyright (c) Meta Platforms, Inc. and affiliates.
import numpy as np
import cv2
from sam_3d_body.visualization.renderer import Renderer
from sam_3d_body.visualization.skeleton_visualizer import SkeletonVisualizer
from sam_3d_body.metadata.mhr70 import pose_info as mhr70_pose_info

LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)

# Per-person mesh colors for multi-person visualization
MESH_COLORS = [
    (0.65098039, 0.74117647, 0.85882353),  # Light blue
    (0.85882353, 0.65098039, 0.74117647),  # Light pink
    (0.74117647, 0.85882353, 0.65098039),  # Light green
    (0.85882353, 0.80000000, 0.65098039),  # Light orange
    (0.74117647, 0.65098039, 0.85882353),  # Light purple
    (0.65098039, 0.85882353, 0.85882353),  # Light cyan
]

visualizer = SkeletonVisualizer(line_width=2, radius=5)
visualizer.set_pose_meta(mhr70_pose_info)


def visualize_sample(img_cv2, outputs, faces):
    img_keypoints = img_cv2.copy()
    img_mesh = img_cv2.copy()

    rend_img = []
    for pid, person_output in enumerate(outputs):
        keypoints_2d = person_output["pred_keypoints_2d"]
        keypoints_2d = np.concatenate(
            [keypoints_2d, np.ones((keypoints_2d.shape[0], 1))], axis=-1
        )
        img1 = visualizer.draw_skeleton(img_keypoints.copy(), keypoints_2d)

        img1 = cv2.rectangle(
            img1,
            (int(person_output["bbox"][0]), int(person_output["bbox"][1])),
            (int(person_output["bbox"][2]), int(person_output["bbox"][3])),
            (0, 255, 0),
            2,
        )

        if "lhand_bbox" in person_output:
            img1 = cv2.rectangle(
                img1,
                (
                    int(person_output["lhand_bbox"][0]),
                    int(person_output["lhand_bbox"][1]),
                ),
                (
                    int(person_output["lhand_bbox"][2]),
                    int(person_output["lhand_bbox"][3]),
                ),
                (255, 0, 0),
                2,
            )

        if "rhand_bbox" in person_output:
            img1 = cv2.rectangle(
                img1,
                (
                    int(person_output["rhand_bbox"][0]),
                    int(person_output["rhand_bbox"][1]),
                ),
                (
                    int(person_output["rhand_bbox"][2]),
                    int(person_output["rhand_bbox"][3]),
                ),
                (0, 0, 255),
                2,
            )

        renderer = Renderer(focal_length=person_output["focal_length"], faces=faces)
        img2 = (
            renderer(
                person_output["pred_vertices"],
                person_output["pred_cam_t"],
                img_mesh.copy(),
                mesh_base_color=LIGHT_BLUE,
                scene_bg_color=(1, 1, 1),
            )
            * 255
        )

        white_img = np.ones_like(img_cv2) * 255
        img3 = (
            renderer(
                person_output["pred_vertices"],
                person_output["pred_cam_t"],
                white_img,
                mesh_base_color=LIGHT_BLUE,
                scene_bg_color=(1, 1, 1),
                side_view=True,
            )
            * 255
        )

        cur_img = np.concatenate([img_cv2, img1, img2, img3], axis=1)
        rend_img.append(cur_img)

    return rend_img

def visualize_sample_together(img_cv2, outputs, faces):
    # Render everything together
    img_keypoints = img_cv2.copy()
    img_mesh = img_cv2.copy()

    # First, sort by depth, furthest to closest
    all_depths = np.stack([tmp['pred_cam_t'] for tmp in outputs], axis=0)[:, 2]
    outputs_sorted = [outputs[idx] for idx in np.argsort(-all_depths)]

    # Then, draw all keypoints.
    for pid, person_output in enumerate(outputs_sorted):
        keypoints_2d = person_output["pred_keypoints_2d"]
        keypoints_2d = np.concatenate(
            [keypoints_2d, np.ones((keypoints_2d.shape[0], 1))], axis=-1
        )
        img_keypoints = visualizer.draw_skeleton(img_keypoints, keypoints_2d)

    # Then, put all meshes together as one super mesh
    all_pred_vertices = []
    all_faces = []
    for pid, person_output in enumerate(outputs_sorted):
        all_pred_vertices.append(person_output["pred_vertices"] + person_output["pred_cam_t"])
        all_faces.append(faces + len(person_output["pred_vertices"]) * pid)
    all_pred_vertices = np.concatenate(all_pred_vertices, axis=0)
    all_faces = np.concatenate(all_faces, axis=0)

    # Pull out a fake translation; take the closest two
    fake_pred_cam_t = (np.max(all_pred_vertices[-2*18439:], axis=0) + np.min(all_pred_vertices[-2*18439:], axis=0)) / 2
    all_pred_vertices = all_pred_vertices - fake_pred_cam_t
    
    # Render front view
    renderer = Renderer(focal_length=person_output["focal_length"], faces=all_faces)
    img_mesh = (
        renderer(
            all_pred_vertices,
            fake_pred_cam_t,
            img_mesh,
            mesh_base_color=LIGHT_BLUE,
            scene_bg_color=(1, 1, 1),
        )
        * 255
    )

    # Render side view
    white_img = np.ones_like(img_cv2) * 255
    img_mesh_side = (
        renderer(
            all_pred_vertices,
            fake_pred_cam_t,
            white_img,
            mesh_base_color=LIGHT_BLUE,
            scene_bg_color=(1, 1, 1),
            side_view=True,
        )
        * 255
    )

    cur_img = np.concatenate([img_cv2, img_keypoints, img_mesh, img_mesh_side], axis=1)

    return cur_img


def visualize_sample_layered(img_cv2, outputs, faces, mesh_opacity=0.7):
    """
    Visualize with skeleton and mesh layered together on the same image.
    
    Args:
        img_cv2: Input image (BGR format)
        outputs: List of person outputs from SAM 3D Body
        faces: Mesh faces array
        mesh_opacity: Opacity of the mesh overlay (0.0-1.0)
    
    Returns:
        List of images, one per person, with [Original | Skeleton+Mesh | Side View]
    """
    rend_img = []
    
    for pid, person_output in enumerate(outputs):
        # Get 2D keypoints
        keypoints_2d = person_output["pred_keypoints_2d"]
        keypoints_2d = np.concatenate(
            [keypoints_2d, np.ones((keypoints_2d.shape[0], 1))], axis=-1
        )
        
        # Render mesh first (get RGBA)
        renderer = Renderer(focal_length=person_output["focal_length"], faces=faces)
        mesh_color = MESH_COLORS[pid % len(MESH_COLORS)]
        
        # Render mesh with alpha
        mesh_rgba = renderer(
            person_output["pred_vertices"],
            person_output["pred_cam_t"],
            img_cv2.copy(),
            mesh_base_color=mesh_color,
            scene_bg_color=(1, 1, 1),
            return_rgba=True,
        )
        
        # Blend mesh onto image with specified opacity
        mesh_alpha = mesh_rgba[:, :, 3:4] * mesh_opacity
        img_with_mesh = (
            mesh_rgba[:, :, :3] * mesh_alpha + 
            (img_cv2.astype(np.float32) / 255.0) * (1 - mesh_alpha)
        )
        img_with_mesh = (img_with_mesh * 255).astype(np.uint8)
        
        # Draw skeleton on top of mesh
        img_layered = visualizer.draw_skeleton(img_with_mesh, keypoints_2d)
        
        # Draw bounding boxes
        img_layered = cv2.rectangle(
            img_layered,
            (int(person_output["bbox"][0]), int(person_output["bbox"][1])),
            (int(person_output["bbox"][2]), int(person_output["bbox"][3])),
            (0, 255, 0),
            2,
        )
        
        # Side view (mesh only on white background)
        white_img = np.ones_like(img_cv2) * 255
        img_side = (
            renderer(
                person_output["pred_vertices"],
                person_output["pred_cam_t"],
                white_img,
                mesh_base_color=mesh_color,
                scene_bg_color=(1, 1, 1),
                side_view=True,
            )
            * 255
        )
        
        cur_img = np.concatenate([img_cv2, img_layered, img_side.astype(np.uint8)], axis=1)
        rend_img.append(cur_img)
    
    return rend_img


def visualize_sample_together_layered(img_cv2, outputs, faces, mesh_opacity=0.7):
    """
    Visualize all persons together with skeleton and mesh layered on the same image.
    
    Args:
        img_cv2: Input image (BGR format)
        outputs: List of person outputs from SAM 3D Body
        faces: Mesh faces array
        mesh_opacity: Opacity of the mesh overlay (0.0-1.0)
    
    Returns:
        Single image with [Original | Skeleton+Mesh Combined | Side View]
    """
    if len(outputs) == 0:
        return img_cv2
    
    # Sort by depth, furthest to closest
    all_depths = np.stack([tmp['pred_cam_t'] for tmp in outputs], axis=0)[:, 2]
    depth_order = np.argsort(-all_depths)  # Furthest first
    outputs_sorted = [outputs[idx] for idx in depth_order]
    
    # Start with original image
    img_layered = img_cv2.astype(np.float32) / 255.0
    
    # Render each person's mesh (furthest to closest for proper occlusion)
    for pid, person_output in enumerate(outputs_sorted):
        renderer = Renderer(focal_length=person_output["focal_length"], faces=faces)
        mesh_color = MESH_COLORS[depth_order[pid] % len(MESH_COLORS)]
        
        # Render mesh with alpha
        mesh_rgba = renderer(
            person_output["pred_vertices"],
            person_output["pred_cam_t"],
            (img_layered * 255).astype(np.uint8),
            mesh_base_color=mesh_color,
            scene_bg_color=(1, 1, 1),
            return_rgba=True,
        )
        
        # Blend mesh onto current image
        mesh_alpha = mesh_rgba[:, :, 3:4] * mesh_opacity
        img_layered = mesh_rgba[:, :, :3] * mesh_alpha + img_layered * (1 - mesh_alpha)
    
    # Convert back to uint8
    img_layered = (img_layered * 255).astype(np.uint8)
    
    # Draw all skeletons on top (closest first for visibility)
    for pid, person_output in enumerate(reversed(outputs_sorted)):
        keypoints_2d = person_output["pred_keypoints_2d"]
        keypoints_2d = np.concatenate(
            [keypoints_2d, np.ones((keypoints_2d.shape[0], 1))], axis=-1
        )
        img_layered = visualizer.draw_skeleton(img_layered, keypoints_2d)
    
    # Create combined mesh for side view
    all_pred_vertices = []
    all_faces = []
    for pid, person_output in enumerate(outputs_sorted):
        all_pred_vertices.append(person_output["pred_vertices"] + person_output["pred_cam_t"])
        all_faces.append(faces + len(person_output["pred_vertices"]) * pid)
    all_pred_vertices = np.concatenate(all_pred_vertices, axis=0)
    all_faces = np.concatenate(all_faces, axis=0)
    
    # Compute fake translation for centered side view
    fake_pred_cam_t = (np.max(all_pred_vertices[-2*18439:], axis=0) + 
                       np.min(all_pred_vertices[-2*18439:], axis=0)) / 2
    all_pred_vertices = all_pred_vertices - fake_pred_cam_t
    
    # Render side view
    renderer = Renderer(focal_length=outputs_sorted[-1]["focal_length"], faces=all_faces)
    white_img = np.ones_like(img_cv2) * 255
    img_side = (
        renderer(
            all_pred_vertices,
            fake_pred_cam_t,
            white_img,
            mesh_base_color=LIGHT_BLUE,
            scene_bg_color=(1, 1, 1),
            side_view=True,
        )
        * 255
    )
    
    cur_img = np.concatenate([img_cv2, img_layered, img_side.astype(np.uint8)], axis=1)
    return cur_img
