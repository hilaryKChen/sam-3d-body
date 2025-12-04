#!/usr/bin/env python3
"""
MHR-style Visualization for SAM 3D Body
Follows the exact MHR notebook convention for proper visualization.

This script visualizes:
- Body mesh surface
- All joints (127 joints from MHR rig)
- Kinematic joints (parent joints only)
- Full skeleton hierarchy
- Joint local coordinate frames (optional)

Usage:
    python visualize_mhr_like.py --image ./images/test_2.png --checkpoint ./checkpoints/sam-3d-body-dinov3/model.ckpt
"""

import argparse
import os
import sys
from pathlib import Path

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)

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

try:
    import scenepic as sp
except ImportError:
    print("ERROR: scenepic not installed. Run: pip install scenepic")
    sys.exit(1)

from sam_3d_body import load_sam_3d_body
from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator
from sam_3d_body.visualization.scenepic_visualizer import ScenepicVisualization


def get_mhr_skeleton_data(model):
    """
    Extract skeleton structure from MHR model, following MHR notebook convention.
    
    Returns:
        joint_parents: Array of parent indices for each joint
        joint_names: List of joint names
        faces: Mesh face indices
    """
    mhr_model = model.head_pose.mhr
    
    # Get joint parents (exactly as in MHR notebook)
    joint_parents = mhr_model.character_torch.skeleton.joint_parents
    if isinstance(joint_parents, torch.Tensor):
        joint_parents = joint_parents.cpu().numpy()
    else:
        joint_parents = np.array(joint_parents)
    # Clip so root points to itself (exactly as MHR notebook)
    joint_parents = np.clip(joint_parents, 0, np.inf).astype(np.int32)
    
    # Get joint names
    joint_names = mhr_model.get_joint_names()
    
    # Get mesh faces
    faces = mhr_model.character_torch.mesh.faces.cpu().numpy()
    
    return joint_parents, joint_names, faces


def run_mhr_inference(model, image_path, estimator):
    """
    Run SAM 3D Body inference and extract MHR-format data.
    
    SAM 3D Body outputs are already in meters (divided by 100 internally).
    The Y,Z coordinates are flipped for camera view in SAM 3D Body.
    We use the data as-is since ScenepicVisualization handles camera positioning.
    """
    # Run inference
    img_cv2 = cv2.imread(str(image_path))
    outputs = estimator.process_one_image(img_cv2)
    
    if not outputs:
        return None
    
    # Process each person's output
    person_results = []
    for person_output in outputs:
        # Use joint coordinates directly - already in meters from SAM 3D Body
        # The coordinate system is: X right, Y down, Z forward (camera convention)
        joint_coords = person_output["pred_joint_coords"].copy()
        
        # Use vertices directly
        vertices = person_output["pred_vertices"].copy()
        
        # Get joint rotations (3x3 matrices)
        joint_rotations = person_output["pred_global_rots"].copy()
        
        person_results.append({
            "joint_locations": joint_coords,  # 127 x 3, in meters
            "joint_rotations": joint_rotations,  # 127 x 3 x 3
            "vertices": vertices,  # V x 3, in meters
        })
    
    return person_results


def create_mhr_visualization(
    person_results,
    joint_parents,
    joint_names,
    faces,
    output_path,
    show_mesh=True,
    mesh_opacity=0.9,
    show_all_joints=True,
    show_coordinate_frames=False,
):
    """
    Create visualization following MHR notebook convention exactly.
    """
    visualizer = ScenepicVisualization()
    
    # Colors for multiple people
    person_colors = [
        sp.Colors.Blue, sp.Colors.Red, sp.Colors.Green,
        sp.Colors.Yellow, sp.Colors.Cyan, sp.Colors.Magenta
    ]
    
    for pid, person_data in enumerate(person_results):
        joint_locations = person_data["joint_locations"]
        joint_rotations = person_data["joint_rotations"]
        vertices = person_data["vertices"]
        
        # Get parent joint locations (for skeleton lines)
        parent_joint_locations = joint_locations[joint_parents]
        
        # Get kinematic joints (joints that are parents of other joints)
        kinematic_indices = np.unique(joint_parents)
        kinematic_joints = joint_locations[kinematic_indices]
        kinematic_joints_names = [joint_names[i] for i in kinematic_indices]
        kinematic_joint_rotations = joint_rotations[kinematic_indices]
        
        suffix = f" (Person {pid})" if len(person_results) > 1 else ""
        mesh_color = person_colors[pid % len(person_colors)]
        
        # 1. Visualize body mesh
        if show_mesh:
            mesh = trimesh.Trimesh(vertices, faces, process=False)
            visualizer.add_meshes(
                meshes=[[mesh]],
                mesh_names=[f"Body surface{suffix}"],
                mesh_opacity=[mesh_opacity],
                mesh_colors=[mesh_color],
            )
        
        # 2. Visualize joints (following MHR notebook exactly)
        if show_all_joints:
            # Show all joints (red) and kinematic joints (blue)
            visualizer.add_point_clouds(
                point_clouds=[[joint_locations, kinematic_joints]],
                point_cloud_names=[f"All Joints ({len(joint_names)}){suffix}", f"Kinematic Joints ({len(kinematic_indices)}){suffix}"],
                point_cloud_opacity=[0.0, 1.0],  # All joints hidden by default, kinematic visible
                point_size=0.02,
                point_labels=[joint_names, kinematic_joints_names],
                point_label_opacity=[0.0, 0.0],  # Labels hidden by default
                label_size_in_pixel=30,
                label_offset=0.01,
                point_cloud_colors=[sp.Colors.Red, sp.Colors.Blue],
            )
        else:
            # Show only kinematic joints
            visualizer.add_point_clouds(
                point_clouds=[[kinematic_joints]],
                point_cloud_names=[f"Kinematic Joints{suffix}"],
                point_cloud_opacity=[1.0],
                point_size=0.02,
                point_labels=[kinematic_joints_names],
                label_size_in_pixel=30,
                label_offset=0.01,
                point_cloud_colors=[sp.Colors.Blue],
            )
        
        # 3. Visualize skeleton (lines from parent to child)
        visualizer.add_line_sets(
            start_points=[[parent_joint_locations]],
            end_points=[[joint_locations]],
            line_set_colors=[sp.Colors.Green],
            line_set_names=[f"Skeleton{suffix}"],
            line_start_thickness=0.015,
        )
        
        # 4. Visualize joint orientations (optional, following MHR notebook)
        if show_coordinate_frames:
            visualizer.add_coordinate_frames(
                coordinate_frame_origins=[[joint_locations, kinematic_joints]],
                coordinate_frame_orientations=[[joint_rotations, kinematic_joint_rotations]],
                coordinate_frame_names=[f"Joint frames{suffix}", f"Kinematic joint frames{suffix}"],
                coordinate_frame_opacity=[0.0, 0.0],  # Hidden by default
                frame_size=0.04,
            )
    
    # Set white background (as in MHR notebook visualization)
    visualizer.set_shading(
        background_color=np.array([1.0, 1.0, 1.0]),
        ambient_light_color=np.array([0.7, 0.7, 0.7]),
        directional_light_color=np.array([0.3, 0.3, 0.3]),
    )
    
    # Save with square viewport to maintain proper proportions
    visualizer.save_to_html(output_path, view_height=800, view_width=800)
    return output_path


def main():
    print("=" * 60)
    print("MHR-style Visualization for SAM 3D Body")
    print("=" * 60)
    
    parser = argparse.ArgumentParser(
        description="MHR-style Visualization for SAM 3D Body",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python visualize_mhr_like.py --image ./images/test_2.png --checkpoint ./checkpoints/sam-3d-body-dinov3/model.ckpt

  # Show coordinate frames
  python visualize_mhr_like.py --image ./images/test_2.png --checkpoint ./checkpoints/sam-3d-body-dinov3/model.ckpt --show-frames

  # Skeleton only (no mesh)
  python visualize_mhr_like.py --image ./images/test_2.png --checkpoint ./checkpoints/sam-3d-body-dinov3/model.ckpt --no-mesh

How to use the visualization:
  * Toggle layers from the top-right drop-down button
  * Change opacity using the sliders in the drop-down
  * Drag mouse to rotate view
  * Scroll to zoom in/out
  * Hold Shift + drag to pan
        """,
    )
    
    parser.add_argument(
        "--image",
        required=True,
        type=str,
        help="Path to input image",
    )
    
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=str,
        help="Path to SAM 3D Body checkpoint",
    )
    
    parser.add_argument(
        "--mhr_path",
        type=str,
        default="",
        help="Path to MHR model (default: auto-detect from checkpoint)",
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Output HTML path (default: auto-generate)",
    )
    
    parser.add_argument(
        "--no-mesh",
        action="store_true",
        help="Don't show mesh (skeleton only)",
    )
    
    parser.add_argument(
        "--mesh-opacity",
        type=float,
        default=0.9,
        help="Mesh opacity 0-1 (default: 0.9, same as MHR notebook)",
    )
    
    parser.add_argument(
        "--kinematic-only",
        action="store_true",
        help="Show only kinematic joints (default: show all + kinematic)",
    )
    
    parser.add_argument(
        "--show-frames",
        action="store_true",
        help="Show joint coordinate frames (default: hidden)",
    )
    
    args = parser.parse_args()
    
    # Setup paths
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"ERROR: Image not found: {image_path}")
        sys.exit(1)
    
    checkpoint_path = args.checkpoint
    if not args.mhr_path:
        mhr_path = os.path.join(os.path.dirname(checkpoint_path), "assets", "mhr_model.pt")
    else:
        mhr_path = args.mhr_path
    
    if not args.output:
        output_dir = "output_mhr_viz"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{image_path.stem}_mhr_style.html")
    else:
        output_path = args.output
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    
    # Load model
    print("\n[1/4] Loading SAM 3D Body model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    model, model_cfg = load_sam_3d_body(checkpoint_path, device=device, mhr_path=mhr_path)
    
    # Get skeleton structure from MHR model
    print("\n[2/4] Extracting MHR skeleton structure...")
    joint_parents, joint_names, faces = get_mhr_skeleton_data(model)
    print(f"  Total joints: {len(joint_names)}")
    print(f"  Kinematic joints: {len(np.unique(joint_parents))}")
    print(f"  Mesh faces: {len(faces)}")
    
    # Create estimator
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
    )
    
    # Run inference
    print(f"\n[3/4] Processing image: {image_path}")
    person_results = run_mhr_inference(model, image_path, estimator)
    
    if person_results is None:
        print("ERROR: No people detected in image")
        sys.exit(1)
    
    print(f"  Detected {len(person_results)} person(s)")
    
    # Create visualization
    print("\n[4/4] Creating MHR-style visualization...")
    print(f"  Mesh: {'Yes' if not args.no_mesh else 'No'}")
    print(f"  Mesh opacity: {args.mesh_opacity}")
    print(f"  Joints: {'Kinematic only' if args.kinematic_only else 'All + Kinematic'}")
    print(f"  Coordinate frames: {'Yes' if args.show_frames else 'No'}")
    
    result_path = create_mhr_visualization(
        person_results=person_results,
        joint_parents=joint_parents,
        joint_names=joint_names,
        faces=faces,
        output_path=output_path,
        show_mesh=not args.no_mesh,
        mesh_opacity=args.mesh_opacity,
        show_all_joints=not args.kinematic_only,
        show_coordinate_frames=args.show_frames,
    )
    
    print("\n" + "=" * 60)
    print(f"SUCCESS! Saved: {result_path}")
    print("=" * 60)
    print("\nVisualization info:")
    print(f"  {len(joint_names)} joints per person")
    print(f"  {len(np.unique(joint_parents))} kinematic joints")
    print(f"  {len(joint_names)} skeleton bones")
    print("\nHow to use:")
    print("  Open HTML in browser")
    print("  Toggle layers from top-right drop-down")
    print("  Drag to rotate, scroll to zoom, shift+drag to pan")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

