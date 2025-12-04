#!/usr/bin/env python
"""
Simple visualization of 127 skeleton joints from exported JSON data
(No dependencies on MHR model loading)
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def load_coordinates(json_path):
    """Load coordinates from JSON file"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def visualize_joints_interactive(joint_coords, image_name="", person_id=0):
    """
    Create an interactive 3D visualization of 127 joints
    """
    fig = plt.figure(figsize=(16, 12))
    
    # Main 3D plot
    ax = fig.add_subplot(221, projection='3d')
    
    x = joint_coords[:, 0]
    y = joint_coords[:, 1]
    z = joint_coords[:, 2]
    
    # Create color gradient based on joint index
    colors = plt.cm.rainbow(np.linspace(0, 1, len(joint_coords)))
    
    scatter = ax.scatter(x, y, z, c=colors, s=50, alpha=0.8, edgecolors='black', linewidth=0.5)
    
    # Add joint indices as text for every 10th joint
    for i in range(0, len(joint_coords), 10):
        ax.text(x[i], y[i], z[i], f'{i}', fontsize=8, alpha=0.7)
    
    ax.set_xlabel('X (meters)', fontsize=10)
    ax.set_ylabel('Y (meters)', fontsize=10)
    ax.set_zlabel('Z (meters)', fontsize=10)
    ax.set_title(f'127 Skeleton Joints - 3D View', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Front view (looking at Y axis)
    ax2 = fig.add_subplot(222, projection='3d')
    ax2.scatter(x, y, z, c=colors, s=30, alpha=0.8)
    ax2.view_init(elev=0, azim=0)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.set_title('Front View')
    ax2.grid(True, alpha=0.3)
    
    # Side view (looking at X axis)
    ax3 = fig.add_subplot(223, projection='3d')
    ax3.scatter(x, y, z, c=colors, s=30, alpha=0.8)
    ax3.view_init(elev=0, azim=90)
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    ax3.set_title('Side View')
    ax3.grid(True, alpha=0.3)
    
    # Top view (looking down at Z axis)
    ax4 = fig.add_subplot(224, projection='3d')
    ax4.scatter(x, y, z, c=colors, s=30, alpha=0.8)
    ax4.view_init(elev=90, azim=0)
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y')
    ax4.set_zlabel('Z')
    ax4.set_title('Top View')
    ax4.grid(True, alpha=0.3)
    
    fig.suptitle(f'127 Skeleton Joints Visualization - {image_name} (Person {person_id})', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

# Quick run
if __name__ == "__main__":
    json_path = 'output_coordinates/images/all_coordinates.json'
    
    print("Loading coordinate data...")
    data = load_coordinates(json_path)
    
    # Get first image, first person
    image_data = data['results'][0]
    person_data = image_data['persons'][0]
    joint_coords = np.array(person_data['joint_coordinates'])
    
    print(f"Image: {image_data['image_name']}")
    print(f"Joint coordinates shape: {joint_coords.shape}")
    print(f"Number of joints: {len(joint_coords)}")
    
    # Print statistics
    print(f"\nCoordinate ranges:")
    print(f"  X: [{joint_coords[:, 0].min():.4f}, {joint_coords[:, 0].max():.4f}] meters")
    print(f"  Y: [{joint_coords[:, 1].min():.4f}, {joint_coords[:, 1].max():.4f}] meters")
    print(f"  Z: [{joint_coords[:, 2].min():.4f}, {joint_coords[:, 2].max():.4f}] meters")
    
    print("\nFirst 10 joints:")
    for i in range(min(10, len(joint_coords))):
        print(f"  Joint {i:3d}: [{joint_coords[i, 0]:7.4f}, {joint_coords[i, 1]:7.4f}, {joint_coords[i, 2]:7.4f}]")
    
    print("\nCreating visualization...")
    fig = visualize_joints_interactive(joint_coords, image_data['image_name'], 0)
    
    # Save
    output_path = f"output_coordinates/images/joints_visualization_{image_data['image_name'].split('.')[0]}.png"
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved visualization to: {output_path}")
    
    # Show interactive plot
    print("\nDisplaying interactive plot (close window to exit)...")
    plt.show()

