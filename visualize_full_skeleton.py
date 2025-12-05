#!/usr/bin/env python3
"""
Complete Full Skeleton Visualization for SAM 3D Body
Follows MHR notebook convention: uses ALL skeleton joints (~127) with parent-child relationships.

Usage:
    python visualize_full_skeleton.py --image ./images/test_2.png --checkpoint ./checkpoints/sam-3d-body-dinov3/model.ckpt
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh

try:
    import scenepic as sp
except ImportError:
    print("ERROR: scenepic not installed. Run: pip install scenepic")
    exit(1)

import pyrootutils
root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml", ".sl"],
    pythonpath=True,
    dotenv=True,
)

from sam_3d_body import load_sam_3d_body
from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator
from sam_3d_body.visualization.scenepic_visualizer import ScenepicVisualization


def get_skeleton_structure(model):
    """Extract skeleton structure from MHR model."""
    mhr_model = model.head_pose.mhr
    
    # Get joint parents
    joint_parents = mhr_model.character_torch.skeleton.joint_parents
    if isinstance(joint_parents, torch.Tensor):
        joint_parents = joint_parents.cpu().numpy()
    else:
        joint_parents = np.array(joint_parents)
    joint_parents = np.clip(joint_parents, 0, np.inf).astype(np.int32)
    
    # Get joint names
    joint_names = mhr_model.get_joint_names()
    
    return joint_parents, joint_names


def visualize_full_skeleton(
    person_outputs,
    joint_parents,
    joint_names,
    faces,
    output_path="output_full_skeleton.html",
    show_mesh=True,
    mesh_opacity=0.5,
    show_all_joints=False,
):
    """
    Create interactive 3D visualization with full skeleton.
    
    Args:
        person_outputs: List of person outputs from SAM 3D Body
        joint_parents: Parent index for each joint
        joint_names: Name of each joint
        faces: Mesh face indices
        output_path: Output HTML path
        show_mesh: Whether to show mesh
        mesh_opacity: Mesh transparency
        show_all_joints: Show all joints or only kinematic joints
    """
    viz = ScenepicVisualization()
    
    for pid, person_output in enumerate(person_outputs):
        # Get full joint coordinates (127 joints) - already numpy array
        joint_coords = person_output["pred_joint_coords"]
        
        # Scale from cm to meters
        joint_locations = joint_coords / 100.0
        parent_joint_locations = joint_locations[joint_parents]
        
        # Get kinematic joints (joints that are parents)
        kinematic_indices = np.unique(joint_parents)
        kinematic_joints = joint_locations[kinematic_indices]
        kinematic_names = [joint_names[i] for i in kinematic_indices]
        
        # Add mesh if requested
        if show_mesh:
            vertices = person_output["pred_vertices"] / 100.0  # Already numpy
            mesh = trimesh.Trimesh(vertices, faces, process=False)
            
            mesh_color = [
                sp.Colors.Blue, sp.Colors.Red, sp.Colors.Green,
                sp.Colors.Yellow, sp.Colors.Cyan, sp.Colors.Magenta
            ][pid % 6]
            
            viz.add_meshes(
                meshes=[[mesh]],
                mesh_names=[f"Person {pid} Body"],
                mesh_colors=[mesh_color],
                mesh_opacity=[mesh_opacity],
            )
        
        # Add skeleton (all bones from joint to parent)
        viz.add_line_sets(
            start_points=[[parent_joint_locations]],
            end_points=[[joint_locations]],
            line_set_colors=[sp.Colors.Green],
            line_set_names=[f"Person {pid} Skeleton"],
            line_start_thickness=0.015,
        )
        
        # Add joints
        if show_all_joints:
            # Show all joints + kinematic joints
            viz.add_point_clouds(
                point_clouds=[[joint_locations, kinematic_joints]],
                point_cloud_names=[f"Person {pid} All Joints", f"Person {pid} Kinematic Joints"],
                point_cloud_opacity=[0.0, 1.0],  # All hidden, kinematic visible
                point_size=0.02,
                point_labels=[[name for name in joint_names], kinematic_names],
                point_label_opacity=[0.0, 0.0],  # Labels hidden by default
                label_size_in_pixel=20,
                label_offset=0.02,
                point_cloud_colors=[sp.Colors.Red, sp.Colors.Blue],
            )
        else:
            # Show only kinematic joints
            viz.add_point_clouds(
                point_clouds=[[kinematic_joints]],
                point_cloud_names=[f"Person {pid} Kinematic Joints"],
                point_cloud_opacity=[1.0],
                point_size=0.02,
                point_labels=[kinematic_names],
                label_size_in_pixel=20,
                label_offset=0.02,
                point_cloud_colors=[sp.Colors.Blue],
            )
    
    # Set shading
    viz.set_shading(
        background_color=np.array([1.0, 1.0, 1.0]),
        ambient_light_color=np.array([0.7, 0.7, 0.7]),
        directional_light_color=np.array([0.3, 0.3, 0.3]),
    )
    
    # Save
    viz.save_to_html(output_path, view_height=800, view_width=1200)
    
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Full Skeleton Visualization for SAM 3D Body",
        formatter_class=argparse.RawDescriptionHelpFormatter,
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
        default=0.5,
        help="Mesh opacity 0-1 (default: 0.5)",
    )
    
    parser.add_argument(
        "--show-all-joints",
        action="store_true",
        help="Show all joints (default: only kinematic joints)",
    )
    
    args = parser.parse_args()
    
    # Setup paths
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"ERROR: Image not found: {image_path}")
        return
    
    checkpoint_path = args.checkpoint
    if not args.mhr_path:
        # Auto-detect MHR path
        mhr_path = os.path.join(os.path.dirname(checkpoint_path), "assets", "mhr_model.pt")
    else:
        mhr_path = args.mhr_path
    
    if not args.output:
        output_path = f"output_full_skeleton/{image_path.stem}_full_skeleton.html"
    else:
        output_path = args.output
    
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    
    # Load model
    print("Loading SAM 3D Body model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_cfg = load_sam_3d_body(checkpoint_path, device=device, mhr_path=mhr_path)
    
    # Get skeleton structure
    print("Extracting skeleton structure...")
    joint_parents, joint_names = get_skeleton_structure(model)
    print(f"  → Skeleton has {len(joint_names)} joints")
    print(f"  → Kinematic joints: {len(np.unique(joint_parents))}")
    
    # Create estimator
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
    )
    
    # Run inference
    print(f"\nProcessing image: {image_path}")
    img_cv2 = cv2.imread(str(image_path))
    
    outputs = estimator.process_one_image(img_cv2)
    
    if not outputs:
        print("ERROR: No people detected in image")
        return
    
    print(f"  → Detected {len(outputs)} person(s)")
    
    # Get faces (used for mesh visualization)
    faces = estimator.faces
    
    # Create visualization
    print("\nCreating interactive visualization...")
    print(f"  → Mesh: {'Yes' if not args.no_mesh else 'No'}")
    print(f"  → Mesh opacity: {args.mesh_opacity}")
    print(f"  → Joints: {'All + Kinematic' if args.show_all_joints else 'Kinematic only'}")
    
    result_path = visualize_full_skeleton(
        person_outputs=outputs,
        joint_parents=joint_parents,
        joint_names=joint_names,
        faces=faces,
        output_path=output_path,
        show_mesh=not args.no_mesh,
        mesh_opacity=args.mesh_opacity,
        show_all_joints=args.show_all_joints,
    )
    
    print(f"\n✓ SUCCESS! Saved: {result_path}")
    print("\nHow to use:")
    print("  • Open HTML in browser")
    print("  • Drag to rotate, scroll to zoom, shift+drag to pan")
    print("  • Use layer panel on right to toggle visibility")
    print("  • Click joint labels to show/hide names")
    print(f"\nVisualization contains:")
    print(f"  • {len(joint_names)} joints per person")
    print(f"  • {len(joint_names)} bone connections (joint→parent)")
    print(f"  • Full anatomical skeleton hierarchy")


if __name__ == "__main__":
    main()

