#!/usr/bin/env python
"""
Visualize the 127 skeleton joints from exported JSON data
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch

# Load joint names from MHR model
def get_joint_names():
    """Load the 127 joint names from the MHR model"""
    try:
        mhr_model_path = 'checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt'
        mhr_model = torch.jit.load(mhr_model_path, map_location='cpu')
        joint_names = mhr_model.get_joint_names()
        return joint_names
    except Exception as e:
        print(f"Warning: Could not load joint names from model: {e}")
        print("Using generic joint indices instead.")
        return [f"joint_{i}" for i in range(127)]


def load_coordinates(json_path):
    """Load coordinates from JSON file"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def visualize_joints_3d(joint_coords, joint_names, person_id=0, image_name=""):
    """
    Visualize 127 joints in 3D space
    
    Args:
        joint_coords: numpy array of shape (127, 3)
        joint_names: list of 127 joint names
        person_id: person identifier
        image_name: name of the source image
    """
    fig = plt.figure(figsize=(15, 12))
    
    # Create 3D scatter plot
    ax = fig.add_subplot(111, projection='3d')
    
    # Extract coordinates
    x = joint_coords[:, 0]
    y = joint_coords[:, 1]
    z = joint_coords[:, 2]
    
    # Color code different body parts
    colors = []
    for name in joint_names:
        if 'hand' in name.lower() or 'thumb' in name.lower() or 'index' in name.lower() or \
           'middle' in name.lower() or 'ring' in name.lower() or 'pinky' in name.lower():
            colors.append('red')  # Hands in red
        elif 'foot' in name.lower() or 'toe' in name.lower() or 'ankle' in name.lower():
            colors.append('green')  # Feet in green
        elif 'spine' in name.lower() or 'chest' in name.lower() or 'pelvis' in name.lower():
            colors.append('blue')  # Spine/torso in blue
        elif 'head' in name.lower() or 'neck' in name.lower() or 'face' in name.lower():
            colors.append('purple')  # Head/neck in purple
        else:
            colors.append('orange')  # Other joints in orange
    
    # Scatter plot
    scatter = ax.scatter(x, y, z, c=colors, s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
    
    # Add labels for important joints (subset to avoid clutter)
    important_keywords = ['wrist', 'elbow', 'shoulder', 'hip', 'knee', 'ankle', 'neck', 'head', 'spine', 'pelvis']
    for i, name in enumerate(joint_names):
        if any(keyword in name.lower() for keyword in important_keywords):
            ax.text(x[i], y[i], z[i], f' {i}', fontsize=6, alpha=0.7)
    
    # Set labels and title
    ax.set_xlabel('X (meters)', fontsize=10)
    ax.set_ylabel('Y (meters)', fontsize=10)
    ax.set_zlabel('Z (meters)', fontsize=10)
    ax.set_title(f'127 Skeleton Joints - {image_name} (Person {person_id})', fontsize=14, fontweight='bold')
    
    # Create custom legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Hands'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=10, label='Feet'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10, label='Spine/Torso'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='purple', markersize=10, label='Head/Neck'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='orange', markersize=10, label='Other'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    # Set equal aspect ratio
    max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0
    mid_x = (x.max()+x.min()) * 0.5
    mid_y = (y.max()+y.min()) * 0.5
    mid_z = (z.max()+z.min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def visualize_joints_multi_view(joint_coords, joint_names, person_id=0, image_name=""):
    """
    Visualize 127 joints from multiple viewpoints
    
    Args:
        joint_coords: numpy array of shape (127, 3)
        joint_names: list of 127 joint names
        person_id: person identifier
        image_name: name of the source image
    """
    fig = plt.figure(figsize=(18, 6))
    
    # Extract coordinates
    x = joint_coords[:, 0]
    y = joint_coords[:, 1]
    z = joint_coords[:, 2]
    
    # Color code
    colors = []
    for name in joint_names:
        if 'hand' in name.lower() or 'thumb' in name.lower() or 'index' in name.lower() or \
           'middle' in name.lower() or 'ring' in name.lower() or 'pinky' in name.lower():
            colors.append('red')
        elif 'foot' in name.lower() or 'toe' in name.lower() or 'ankle' in name.lower():
            colors.append('green')
        elif 'spine' in name.lower() or 'chest' in name.lower() or 'pelvis' in name.lower():
            colors.append('blue')
        elif 'head' in name.lower() or 'neck' in name.lower() or 'face' in name.lower():
            colors.append('purple')
        else:
            colors.append('orange')
    
    # View 1: Front view (X-Z plane, looking at Y)
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.scatter(x, y, z, c=colors, s=30, alpha=0.7)
    ax1.view_init(elev=0, azim=0)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title('Front View')
    ax1.grid(True, alpha=0.3)
    
    # View 2: Side view (Y-Z plane, looking at X)
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.scatter(x, y, z, c=colors, s=30, alpha=0.7)
    ax2.view_init(elev=0, azim=90)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.set_title('Side View')
    ax2.grid(True, alpha=0.3)
    
    # View 3: Top view (X-Y plane, looking down at Z)
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.scatter(x, y, z, c=colors, s=30, alpha=0.7)
    ax3.view_init(elev=90, azim=0)
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    ax3.set_title('Top View')
    ax3.grid(True, alpha=0.3)
    
    fig.suptitle(f'127 Skeleton Joints - Multiple Views - {image_name} (Person {person_id})', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def print_joint_statistics(joint_coords, joint_names):
    """Print statistics about the joints"""
    print("\n" + "="*70)
    print("JOINT STATISTICS")
    print("="*70)
    print(f"Total number of joints: {len(joint_coords)}")
    print(f"\nCoordinate ranges:")
    print(f"  X: [{joint_coords[:, 0].min():.4f}, {joint_coords[:, 0].max():.4f}] meters")
    print(f"  Y: [{joint_coords[:, 1].min():.4f}, {joint_coords[:, 1].max():.4f}] meters")
    print(f"  Z: [{joint_coords[:, 2].min():.4f}, {joint_coords[:, 2].max():.4f}] meters")
    
    # Count joint types
    hand_joints = sum(1 for name in joint_names if 'hand' in name.lower() or 
                      'thumb' in name.lower() or 'index' in name.lower() or 
                      'middle' in name.lower() or 'ring' in name.lower() or 
                      'pinky' in name.lower())
    foot_joints = sum(1 for name in joint_names if 'foot' in name.lower() or 
                      'toe' in name.lower() or 'ankle' in name.lower())
    spine_joints = sum(1 for name in joint_names if 'spine' in name.lower() or 
                       'chest' in name.lower() or 'pelvis' in name.lower())
    
    print(f"\nJoint distribution:")
    print(f"  Hand joints: {hand_joints}")
    print(f"  Foot joints: {foot_joints}")
    print(f"  Spine/Torso joints: {spine_joints}")
    print(f"  Other joints: {len(joint_coords) - hand_joints - foot_joints - spine_joints}")


def main():
    """Main visualization function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize 127 skeleton joints from JSON')
    parser.add_argument(
        '--json_path',
        default='output_coordinates/images/all_coordinates.json',
        help='Path to the coordinates JSON file'
    )
    parser.add_argument(
        '--output_dir',
        default='output_coordinates/images',
        help='Directory to save visualization images'
    )
    parser.add_argument(
        '--image_idx',
        type=int,
        default=0,
        help='Index of image to visualize (default: 0)'
    )
    parser.add_argument(
        '--person_idx',
        type=int,
        default=0,
        help='Index of person to visualize (default: 0)'
    )
    parser.add_argument(
        '--show',
        action='store_true',
        help='Show interactive plots (default: save to file)'
    )
    
    args = parser.parse_args()
    
    # Load joint names
    print("Loading joint names from MHR model...")
    joint_names = get_joint_names()
    print(f"Loaded {len(joint_names)} joint names")
    
    # Load coordinate data
    print(f"\nLoading coordinates from {args.json_path}...")
    data = load_coordinates(args.json_path)
    
    total_images = data['total_images']
    print(f"Total images in file: {total_images}")
    
    if args.image_idx >= total_images:
        print(f"Error: image_idx {args.image_idx} is out of range (0-{total_images-1})")
        return
    
    # Get specific image data
    image_data = data['results'][args.image_idx]
    image_name = image_data['image_name']
    num_persons = image_data['num_persons']
    
    print(f"\nProcessing image: {image_name}")
    print(f"Number of persons detected: {num_persons}")
    
    if args.person_idx >= num_persons:
        print(f"Error: person_idx {args.person_idx} is out of range (0-{num_persons-1})")
        return
    
    # Get person data
    person_data = image_data['persons'][args.person_idx]
    joint_coords = np.array(person_data['joint_coordinates'])
    
    print(f"\nVisualizing person {args.person_idx}...")
    print(f"Joint coordinates shape: {joint_coords.shape}")
    
    # Print statistics
    print_joint_statistics(joint_coords, joint_names)
    
    # Create visualizations
    print("\nGenerating visualizations...")
    
    # 3D visualization
    fig1 = visualize_joints_3d(joint_coords, joint_names, args.person_idx, image_name)
    output_path1 = f"{args.output_dir}/joints_3d_{image_name.split('.')[0]}_person{args.person_idx}.png"
    fig1.savefig(output_path1, dpi=150, bbox_inches='tight')
    print(f"Saved 3D visualization to: {output_path1}")
    
    # Multi-view visualization
    fig2 = visualize_joints_multi_view(joint_coords, joint_names, args.person_idx, image_name)
    output_path2 = f"{args.output_dir}/joints_multiview_{image_name.split('.')[0]}_person{args.person_idx}.png"
    fig2.savefig(output_path2, dpi=150, bbox_inches='tight')
    print(f"Saved multi-view visualization to: {output_path2}")
    
    # Print some example joint coordinates
    print("\n" + "="*70)
    print("SAMPLE JOINT COORDINATES (First 10 joints)")
    print("="*70)
    for i in range(min(10, len(joint_names))):
        print(f"{i:3d}. {joint_names[i]:30s}: [{joint_coords[i, 0]:7.4f}, {joint_coords[i, 1]:7.4f}, {joint_coords[i, 2]:7.4f}]")
    
    if args.show:
        print("\nDisplaying interactive plots...")
        plt.show()
    
    print("\n✓ Visualization complete!")


if __name__ == "__main__":
    main()

