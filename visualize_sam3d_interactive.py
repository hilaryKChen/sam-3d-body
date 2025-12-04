#!/usr/bin/env python3
"""
Interactive 3D Visualization for SAM 3D Body using ScenePic

This script creates rich interactive HTML visualizations similar to the MHR visualization notebook,
showing:
- Human body mesh with adjustable opacity
- 70 keypoints (MHR70 format) as labeled spheres
- Complete skeleton structure with 65 bone connections
- Optional coordinate frames for joint orientations

Usage:
    python visualize_sam3d_interactive.py --image_folder ./images --checkpoint_path ./checkpoints/model.ckpt
"""

import argparse
import os
import sys
from glob import glob
from typing import List, Dict, Optional

import pyrootutils
root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml", ".sl"],
    pythonpath=True,
    dotenv=True,
)

import cv2
import numpy as np
import torch
import trimesh
from tqdm import tqdm

try:
    import scenepic as sp
    from sam_3d_body.visualization.scenepic_visualizer import ScenepicVisualization
    SCENEPIC_AVAILABLE = True
except ImportError:
    SCENEPIC_AVAILABLE = False
    print("ERROR: scenepic not available. Install with: pip install scenepic")
    sys.exit(1)

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from sam_3d_body.metadata.mhr70 import pose_info as mhr70_pose_info, mhr_names


# Complete MHR70 skeleton connections (65 connections)
MHR70_SKELETON_CONNECTIONS = [
    # Main body - Legs (4 connections)
    (13, 11), (11, 9),   # Left leg: ankle->knee->hip
    (14, 12), (12, 10),  # Right leg: ankle->knee->hip
    
    # Main body - Torso/Core (5 connections)
    (9, 10),             # Hips connection
    (5, 9), (6, 10),     # Shoulders to hips
    (5, 6),              # Shoulders connection
    
    # Main body - Arms (4 connections)
    (5, 7), (7, 62),     # Left arm: shoulder->elbow->wrist
    (6, 8), (8, 41),     # Right arm: shoulder->elbow->wrist
    
    # Face (8 connections)
    (0, 1), (0, 2),      # Nose to eyes
    (1, 2),              # Eye to eye
    (1, 3), (2, 4),      # Eyes to ears
    (3, 5), (4, 6),      # Ears to shoulders
    
    # Feet (6 connections)
    (13, 15), (13, 16), (13, 17),  # Left ankle to toes/heel
    (14, 18), (14, 19), (14, 20),  # Right ankle to toes/heel
    
    # Right Hand - Thumb (4 connections)
    (41, 24), (24, 23), (23, 22), (22, 21),
    
    # Right Hand - Index (4 connections)
    (41, 28), (28, 27), (27, 26), (26, 25),
    
    # Right Hand - Middle (4 connections)
    (41, 32), (32, 31), (31, 30), (30, 29),
    
    # Right Hand - Ring (4 connections)
    (41, 36), (36, 35), (35, 34), (34, 33),
    
    # Right Hand - Pinky (4 connections)
    (41, 40), (40, 39), (39, 38), (38, 37),
    
    # Left Hand - Thumb (4 connections)
    (62, 45), (45, 44), (44, 43), (43, 42),
    
    # Left Hand - Index (4 connections)
    (62, 49), (49, 48), (48, 47), (47, 46),
    
    # Left Hand - Middle (4 connections)
    (62, 53), (53, 52), (52, 51), (51, 50),
    
    # Left Hand - Ring (4 connections)
    (62, 57), (57, 56), (56, 55), (55, 54),
    
    # Left Hand - Pinky (4 connections)
    (62, 61), (61, 60), (60, 59), (59, 58),
]


def create_skeleton_line_sets(keypoints_3d: np.ndarray) -> tuple:
    """
    Create line sets for skeleton visualization from keypoints.
    
    Args:
        keypoints_3d: Array of shape (N, 3) containing 3D keypoint positions
        
    Returns:
        Tuple of (start_points, end_points) for line rendering
    """
    start_points = []
    end_points = []
    
    for i, j in MHR70_SKELETON_CONNECTIONS:
        if i < len(keypoints_3d) and j < len(keypoints_3d):
            start_points.append(keypoints_3d[i])
            end_points.append(keypoints_3d[j])
    
    return np.array(start_points), np.array(end_points)


def visualize_sam3d_output(
    person_output: Dict,
    faces: np.ndarray,
    person_id: int = 0,
    mesh_opacity: float = 0.7,
    show_joints: bool = True,
    show_skeleton: bool = True,
    show_joint_labels: bool = True,
    show_coordinate_frames: bool = False,
    output_path: str = "sam3d_interactive.html",
    view_height: int = 800,
    view_width: int = 1200,
) -> str:
    """
    Create interactive 3D visualization for a single person output.
    
    Args:
        person_output: Dictionary containing SAM 3D Body output for one person
        faces: Mesh faces array
        person_id: Person identifier for naming
        mesh_opacity: Mesh transparency (0.0-1.0)
        show_joints: Whether to show joint spheres
        show_skeleton: Whether to show skeleton lines
        show_joint_labels: Whether to show joint name labels
        show_coordinate_frames: Whether to show joint orientation frames
        output_path: Path to save the HTML file
        view_height: Viewport height in pixels
        view_width: Viewport width in pixels
        
    Returns:
        Path to the saved HTML file
    """
    # Create visualizer
    viz = ScenepicVisualization()
    
    # Extract data
    vertices = person_output["pred_vertices"]
    cam_t = person_output["pred_cam_t"]
    
    # Transform to world coordinates
    vertices_world = vertices + cam_t
    
    # Create mesh
    mesh = trimesh.Trimesh(vertices_world, faces, process=False)
    
    # Add mesh with semi-transparency
    viz.add_meshes(
        meshes=[[mesh]],
        mesh_names=[f"Person {person_id} Body"],
        mesh_opacity=[mesh_opacity],
        mesh_colors=[sp.Colors.Blue],
    )
    
    # Get 2D keypoints and project to 3D if available
    keypoints_2d = person_output.get("pred_keypoints_2d", None)
    
    # For SAM 3D Body, we need to extract 3D keypoints from the mesh
    # The MHR model has specific vertices that correspond to keypoints
    # We'll use a simplified approach: project 2D keypoints to 3D using depth
    
    if keypoints_2d is not None and len(keypoints_2d) >= 70:
        # Get the first 70 keypoints (MHR70 format)
        keypoints_2d_mhr70 = keypoints_2d[:70]
        
        # Estimate 3D positions (simplified - in real scenario, use proper projection)
        # For now, we'll place them at a fixed depth relative to camera
        focal_length = person_output.get("focal_length", 5000.0)
        
        # Create approximate 3D positions
        # This is a simplified projection - ideally should use proper depth estimation
        keypoints_3d = np.zeros((70, 3))
        for i in range(70):
            # Simple planar projection
            keypoints_3d[i, 0] = (keypoints_2d_mhr70[i, 0] - 256) / focal_length * 2.0
            keypoints_3d[i, 1] = (keypoints_2d_mhr70[i, 1] - 256) / focal_length * 2.0
            keypoints_3d[i, 2] = 0.0
        
        # Transform to world coordinates
        keypoints_3d += cam_t
        
        if show_joints:
            # Add keypoints as point cloud
            viz.add_point_clouds(
                point_clouds=[[keypoints_3d]],
                point_cloud_names=[f"Person {person_id} Joints"],
                point_cloud_colors=[sp.Colors.Red],
                point_cloud_opacity=[1.0],
                point_size=0.015,
                point_labels=[[name for name in mhr_names]] if show_joint_labels else None,
                label_size_in_pixel=20,
                label_offset=0.015,
                label_color=np.array([0, 0, 0]),
            )
        
        if show_skeleton:
            # Create skeleton line sets
            start_points, end_points = create_skeleton_line_sets(keypoints_3d)
            
            viz.add_line_sets(
                start_points=[[start_points]],
                end_points=[[end_points]],
                line_set_names=[f"Person {person_id} Skeleton"],
                line_set_colors=[sp.Colors.Green],
                line_set_opacity=[1.0],
                line_type="thickline",
                line_start_thickness=0.008,
            )
        
        if show_coordinate_frames:
            # Add coordinate frames at joint locations (identity orientation for now)
            orientations = np.tile(np.eye(3), (70, 1, 1))
            
            viz.add_coordinate_frames(
                coordinate_frame_origins=[[keypoints_3d]],
                coordinate_frame_orientations=[[orientations]],
                coordinate_frame_names=[f"Person {person_id} Joint Frames"],
                coordinate_frame_opacity=[0.8],
                frame_size=0.03,
            )
    
    # Set shading
    viz.set_shading(
        background_color=np.array([1.0, 1.0, 1.0]),
        ambient_light_color=np.array([0.6, 0.6, 0.6]),
        directional_light_color=np.array([0.4, 0.4, 0.4]),
    )
    
    # Save to HTML
    viz.save_to_html(output_path, view_height=view_height, view_width=view_width)
    
    return output_path


def visualize_multiple_people(
    outputs: List[Dict],
    faces: np.ndarray,
    mesh_opacity: float = 0.7,
    show_joints: bool = True,
    show_skeleton: bool = True,
    show_joint_labels: bool = False,  # Disabled by default for multi-person
    output_path: str = "sam3d_interactive_multi.html",
    view_height: int = 800,
    view_width: int = 1200,
) -> str:
    """
    Create interactive 3D visualization for multiple people.
    
    Args:
        outputs: List of person outputs from SAM 3D Body
        faces: Mesh faces array
        mesh_opacity: Mesh transparency (0.0-1.0)
        show_joints: Whether to show joint spheres
        show_skeleton: Whether to show skeleton lines
        show_joint_labels: Whether to show joint name labels
        output_path: Path to save the HTML file
        view_height: Viewport height in pixels
        view_width: Viewport width in pixels
        
    Returns:
        Path to the saved HTML file
    """
    viz = ScenepicVisualization()
    
    # Color palette for different people
    mesh_colors = [
        sp.Colors.Blue,
        sp.Colors.Red,
        sp.Colors.Green,
        sp.Colors.Orange,
        sp.Colors.Purple,
        sp.Colors.Cyan,
    ]
    
    joint_colors = [
        np.array([1.0, 0.3, 0.3]),  # Red
        np.array([0.3, 1.0, 0.3]),  # Green
        np.array([0.3, 0.3, 1.0]),  # Blue
        np.array([1.0, 0.7, 0.3]),  # Orange
        np.array([0.7, 0.3, 1.0]),  # Purple
        np.array([0.3, 1.0, 1.0]),  # Cyan
    ]
    
    skeleton_colors = [
        np.array([0.2, 0.8, 0.2]),  # Green
        np.array([0.8, 0.2, 0.2]),  # Red
        np.array([0.2, 0.2, 0.8]),  # Blue
        np.array([0.8, 0.5, 0.2]),  # Orange
        np.array([0.5, 0.2, 0.8]),  # Purple
        np.array([0.2, 0.8, 0.8]),  # Cyan
    ]
    
    all_meshes = []
    all_mesh_names = []
    all_mesh_colors = []
    all_mesh_opacities = []
    
    all_joints = []
    all_joint_names = []
    all_joint_colors = []
    all_joint_labels = []
    
    all_skeleton_starts = []
    all_skeleton_ends = []
    all_skeleton_names = []
    all_skeleton_colors = []
    
    for pid, person_output in enumerate(outputs):
        # Get mesh data
        vertices = person_output["pred_vertices"]
        cam_t = person_output["pred_cam_t"]
        vertices_world = vertices + cam_t
        
        mesh = trimesh.Trimesh(vertices_world, faces, process=False)
        all_meshes.append(mesh)
        all_mesh_names.append(f"Person {pid}")
        all_mesh_colors.append(mesh_colors[pid % len(mesh_colors)])
        all_mesh_opacities.append(mesh_opacity)
        
        # Get keypoints
        keypoints_2d = person_output.get("pred_keypoints_2d", None)
        
        if keypoints_2d is not None and len(keypoints_2d) >= 70:
            keypoints_2d_mhr70 = keypoints_2d[:70]
            focal_length = person_output.get("focal_length", 5000.0)
            
            # Create approximate 3D positions
            keypoints_3d = np.zeros((70, 3))
            for i in range(70):
                keypoints_3d[i, 0] = (keypoints_2d_mhr70[i, 0] - 256) / focal_length * 2.0
                keypoints_3d[i, 1] = (keypoints_2d_mhr70[i, 1] - 256) / focal_length * 2.0
                keypoints_3d[i, 2] = 0.0
            
            keypoints_3d += cam_t
            
            if show_joints:
                all_joints.append(keypoints_3d)
                all_joint_names.append(f"Person {pid} Joints")
                all_joint_colors.append(joint_colors[pid % len(joint_colors)])
                if show_joint_labels:
                    all_joint_labels.append([f"P{pid}_{name}" for name in mhr_names])
            
            if show_skeleton:
                start_points, end_points = create_skeleton_line_sets(keypoints_3d)
                all_skeleton_starts.append(start_points)
                all_skeleton_ends.append(end_points)
                all_skeleton_names.append(f"Person {pid} Skeleton")
                all_skeleton_colors.append(skeleton_colors[pid % len(skeleton_colors)])
    
    # Add all meshes
    viz.add_meshes(
        meshes=[all_meshes],
        mesh_names=all_mesh_names,
        mesh_colors=all_mesh_colors,
        mesh_opacity=all_mesh_opacities,
    )
    
    # Add all joints
    if show_joints and all_joints:
        viz.add_point_clouds(
            point_clouds=[all_joints],
            point_cloud_names=all_joint_names,
            point_cloud_colors=all_joint_colors,
            point_cloud_opacity=[1.0] * len(all_joints),
            point_size=0.015,
            point_labels=[all_joint_labels] if show_joint_labels and all_joint_labels else None,
            label_size_in_pixel=18,
            label_offset=0.015,
        )
    
    # Add all skeletons
    if show_skeleton and all_skeleton_starts:
        viz.add_line_sets(
            start_points=[all_skeleton_starts],
            end_points=[all_skeleton_ends],
            line_set_names=all_skeleton_names,
            line_set_colors=all_skeleton_colors,
            line_set_opacity=[1.0] * len(all_skeleton_starts),
            line_type="thickline",
            line_start_thickness=0.008,
        )
    
    # Set shading
    viz.set_shading(
        background_color=np.array([1.0, 1.0, 1.0]),
        ambient_light_color=np.array([0.6, 0.6, 0.6]),
        directional_light_color=np.array([0.4, 0.4, 0.4]),
    )
    
    # Save to HTML
    viz.save_to_html(output_path, view_height=view_height, view_width=view_width)
    
    return output_path


def main(args):
    if not SCENEPIC_AVAILABLE:
        print("ERROR: scenepic is required. Install with: pip install scenepic")
        return
    
    # Setup output folder
    if args.output_folder == "":
        output_folder = os.path.join("./output_interactive", os.path.basename(args.image_folder))
    else:
        output_folder = args.output_folder
    
    os.makedirs(output_folder, exist_ok=True)
    
    # Use command-line args or environment variables
    mhr_path = args.mhr_path or os.environ.get("SAM3D_MHR_PATH", "")
    detector_path = args.detector_path or os.environ.get("SAM3D_DETECTOR_PATH", "")
    segmentor_path = args.segmentor_path or os.environ.get("SAM3D_SEGMENTOR_PATH", "")
    fov_path = args.fov_path or os.environ.get("SAM3D_FOV_PATH", "")
    
    # Initialize model
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Loading SAM 3D Body model on {device}...")
    
    model, model_cfg = load_sam_3d_body(
        args.checkpoint_path, device=device, mhr_path=mhr_path
    )
    
    # Initialize optional modules
    human_detector, human_segmentor, fov_estimator = None, None, None
    if args.detector_name:
        from tools.build_detector import HumanDetector
        human_detector = HumanDetector(
            name=args.detector_name, device=device, path=detector_path
        )
    
    if len(segmentor_path):
        from tools.build_sam import HumanSegmentor
        human_segmentor = HumanSegmentor(
            name=args.segmentor_name, device=device, path=segmentor_path
        )
    
    if args.fov_name and args.fov_name.lower() not in ("none", ""):
        from tools.build_fov_estimator import FOVEstimator
        fov_estimator = FOVEstimator(name=args.fov_name, device=device, path=fov_path)
    
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=human_detector,
        human_segmentor=human_segmentor,
        fov_estimator=fov_estimator,
    )
    
    # Find images
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.gif", "*.bmp", "*.tiff", "*.webp"]
    images_list = sorted([
        image for ext in image_extensions
        for image in glob(os.path.join(args.image_folder, ext))
    ])
    
    print(f"Found {len(images_list)} images to process")
    
    # Process each image
    for image_path in tqdm(images_list, desc="Processing images"):
        outputs = estimator.process_one_image(
            image_path,
            bbox_thr=args.bbox_thresh,
            use_mask=args.use_mask,
        )
        
        if len(outputs) == 0:
            print(f"No people detected in {os.path.basename(image_path)}")
            continue
        
        image_name = os.path.basename(image_path)[:-4]
        
        # Create visualization
        if len(outputs) == 1:
            # Single person - detailed visualization
            output_html = os.path.join(output_folder, f"{image_name}_interactive.html")
            visualize_sam3d_output(
                person_output=outputs[0],
                faces=estimator.faces,
                person_id=0,
                mesh_opacity=args.mesh_opacity,
                show_joints=args.show_joints,
                show_skeleton=args.show_skeleton,
                show_joint_labels=args.show_labels,
                show_coordinate_frames=args.show_frames,
                output_path=output_html,
                view_height=args.view_height,
                view_width=args.view_width,
            )
            print(f"Saved interactive visualization: {output_html}")
        else:
            # Multiple people
            output_html = os.path.join(output_folder, f"{image_name}_interactive_multi.html")
            visualize_multiple_people(
                outputs=outputs,
                faces=estimator.faces,
                mesh_opacity=args.mesh_opacity,
                show_joints=args.show_joints,
                show_skeleton=args.show_skeleton,
                show_joint_labels=False,  # Too cluttered for multi-person
                output_path=output_html,
                view_height=args.view_height,
                view_width=args.view_width,
            )
            print(f"Saved multi-person interactive visualization: {output_html}")
    
    print(f"\nAll visualizations saved to: {output_folder}")
    print("\nHow to use the visualization:")
    print("    • Open the HTML file in a web browser (Chrome, Firefox, Safari, Edge)")
    print("    • Drag the mouse to rotate the 3D view")
    print("    • Scroll to zoom in/out")
    print("    • Hold Shift and drag to pan")
    print("    • Use the layer panel (top-right) to toggle visibility and adjust opacity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SAM 3D Body Interactive Visualization - Create rich 3D HTML visualizations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage
    python visualize_sam3d_interactive.py --image_folder ./images --checkpoint_path ./checkpoints/model.ckpt
    
    # With all features enabled
    python visualize_sam3d_interactive.py --image_folder ./images --checkpoint_path ./checkpoints/model.ckpt --show-labels --show-frames
    
    # Custom mesh opacity
    python visualize_sam3d_interactive.py --image_folder ./images --checkpoint_path ./checkpoints/model.ckpt --mesh-opacity 0.5
    
Environment Variables:
    SAM3D_MHR_PATH: Path to MHR asset
    SAM3D_DETECTOR_PATH: Path to human detection model
    SAM3D_SEGMENTOR_PATH: Path to segmentation model
    SAM3D_FOV_PATH: Path to FOV estimation model
        """,
    )
    
    # Required arguments
    parser.add_argument(
        "--image_folder",
        required=True,
        type=str,
        help="Path to folder containing input images",
    )
    parser.add_argument(
        "--checkpoint_path",
        required=True,
        type=str,
        help="Path to SAM 3D Body model checkpoint",
    )
    
    # Output options
    parser.add_argument(
        "--output_folder",
        default="",
        type=str,
        help="Path to output folder (default: ./output_interactive/<image_folder_name>)",
    )
    
    # Model paths
    parser.add_argument(
        "--detector_name",
        default="vitdet",
        type=str,
        help="Human detection model (default: vitdet)",
    )
    parser.add_argument(
        "--segmentor_name",
        default="sam2",
        type=str,
        help="Human segmentation model (default: sam2)",
    )
    parser.add_argument(
        "--fov_name",
        default="moge2",
        type=str,
        help="FOV estimation model (default: moge2)",
    )
    parser.add_argument("--detector_path", default="", type=str)
    parser.add_argument("--segmentor_path", default="", type=str)
    parser.add_argument("--fov_path", default="", type=str)
    parser.add_argument("--mhr_path", default="", type=str)
    
    # Processing options
    parser.add_argument(
        "--bbox_thresh",
        default=0.8,
        type=float,
        help="Bounding box detection threshold (default: 0.8)",
    )
    parser.add_argument(
        "--use_mask",
        action="store_true",
        default=False,
        help="Use mask-conditioned prediction",
    )
    
    # Visualization options
    parser.add_argument(
        "--mesh-opacity",
        default=0.7,
        type=float,
        help="Mesh transparency (0.0=transparent, 1.0=opaque, default: 0.7)",
    )
    parser.add_argument(
        "--show-joints",
        action="store_true",
        default=True,
        help="Show joint keypoints (default: True)",
    )
    parser.add_argument(
        "--no-joints",
        dest="show_joints",
        action="store_false",
        help="Hide joint keypoints",
    )
    parser.add_argument(
        "--show-skeleton",
        action="store_true",
        default=True,
        help="Show skeleton connections (default: True)",
    )
    parser.add_argument(
        "--no-skeleton",
        dest="show_skeleton",
        action="store_false",
        help="Hide skeleton connections",
    )
    parser.add_argument(
        "--show-labels",
        action="store_true",
        default=False,
        help="Show joint name labels (default: False)",
    )
    parser.add_argument(
        "--show-frames",
        action="store_true",
        default=False,
        help="Show coordinate frames at joints (default: False)",
    )
    
    # View options
    parser.add_argument(
        "--view-height",
        default=800,
        type=int,
        help="Viewport height in pixels (default: 800)",
    )
    parser.add_argument(
        "--view-width",
        default=1200,
        type=int,
        help="Viewport width in pixels (default: 1200)",
    )
    
    args = parser.parse_args()
    main(args)

