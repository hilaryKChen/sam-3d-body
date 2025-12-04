#!/usr/bin/env python3
"""
Quick script to extract and display joint indices and their parent relationships.
Useful for understanding which joints to use for exercise tracking.
"""

import torch
import numpy as np

# Load MHR model
mhr_model_path = 'checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt'
mhr_model = torch.jit.load(mhr_model_path, map_location='cpu')

# Get joint names
joint_names = mhr_model.get_joint_names()

# Get joint parents
joint_parents = mhr_model.character_torch.skeleton.joint_parents
if isinstance(joint_parents, torch.Tensor):
    joint_parents = joint_parents.cpu().numpy()
else:
    joint_parents = np.array(joint_parents)
joint_parents = np.clip(joint_parents, 0, np.inf).astype(np.int32)

print("=" * 80)
print("MHR 127 Joint Reference")
print("=" * 80)

# Categorize joints
primary_joints = []
twist_joints = []
null_joints = []
other_joints = []

for i, name in enumerate(joint_names):
    if '_twist' in name or '_proc' in name:
        twist_joints.append((i, name))
    elif '_null' in name:
        null_joints.append((i, name))
    elif name in ['body_world', 'root'] or any(x in name for x in ['spine', 'neck', 'head', 'upleg', 'lowleg', 'foot', 'ball', 'uparm', 'lowarm', 'wrist', 'clavicle']):
        primary_joints.append((i, name))
    else:
        other_joints.append((i, name))

print("\n### PRIMARY JOINTS (Recommended for exercise tracking) ###")
print(f"Count: {len(primary_joints)}")
print("-" * 60)
for idx, name in primary_joints:
    parent_idx = joint_parents[idx]
    parent_name = joint_names[parent_idx] if parent_idx < len(joint_names) else "root"
    print(f"  {idx:3d}: {name:25s}  ← parent: {parent_name}")

print("\n### TWIST/PROCEDURAL JOINTS (Use with caution) ###")
print(f"Count: {len(twist_joints)}")
print("-" * 60)
for idx, name in twist_joints:
    print(f"  {idx:3d}: {name}")

print("\n### NULL/END JOINTS (Not useful for tracking) ###")
print(f"Count: {len(null_joints)}")
print("-" * 60)
for idx, name in null_joints:
    print(f"  {idx:3d}: {name}")

print("\n### OTHER JOINTS (Hand, face, foot detail) ###")
print(f"Count: {len(other_joints)}")
print("-" * 60)
for idx, name in other_joints:
    parent_idx = joint_parents[idx]
    parent_name = joint_names[parent_idx] if parent_idx < len(joint_names) else "root"
    print(f"  {idx:3d}: {name:25s}  ← parent: {parent_name}")

# Print summary
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"Total joints: {len(joint_names)}")
print(f"Primary joints (recommended): {len(primary_joints)}")
print(f"Twist joints (interpolated): {len(twist_joints)}")
print(f"Null joints (endpoints): {len(null_joints)}")
print(f"Other joints (hands, face, feet): {len(other_joints)}")

# Export recommended indices for exercise tracking
print("\n" + "=" * 80)
print("RECOMMENDED JOINT INDICES FOR EXERCISE TRACKING")
print("=" * 80)
recommended = [idx for idx, name in primary_joints if 'twist' not in name.lower()]
print(f"Indices: {recommended}")
print(f"Names: {[joint_names[i] for i in recommended]}")

