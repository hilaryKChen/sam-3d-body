#!/usr/bin/env python3
"""
Extract joint parent relationships from MHR model and save to JSON.

Run this script to update all_joint_names.json with parent relationships:
    python extract_joint_parents.py
"""

import json
import torch
import numpy as np

def main():
    # Load MHR model
    mhr_model_path = 'checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt'
    print(f"Loading MHR model from: {mhr_model_path}")
    mhr_model = torch.jit.load(mhr_model_path, map_location='cpu')
    
    # Get joint names
    joint_names = mhr_model.get_joint_names()
    print(f"Found {len(joint_names)} joints")
    
    # Get joint parents
    joint_parents = mhr_model.character_torch.skeleton.joint_parents
    if isinstance(joint_parents, torch.Tensor):
        joint_parents = joint_parents.cpu().numpy()
    else:
        joint_parents = np.array(joint_parents)
    
    # Clip so root points to itself (as in MHR notebook)
    joint_parents = np.clip(joint_parents, 0, np.inf).astype(np.int32)
    
    # Build the output structure
    output = {
        "description": "MHR 127 Joint Skeleton Structure",
        "total_joints": len(joint_names),
        "rig_joint_names": list(joint_names),
        "joint_parents": joint_parents.tolist(),
        "joint_parent_names": [joint_names[p] for p in joint_parents],
        "joint_connections": []
    }
    
    # Build human-readable connections list
    for i, name in enumerate(joint_names):
        parent_idx = joint_parents[i]
        parent_name = joint_names[parent_idx]
        is_root = bool(i == parent_idx)  # Convert to native Python bool for JSON
        output["joint_connections"].append({
            "index": i,
            "joint": name,
            "parent_index": int(parent_idx),
            "parent": parent_name,
            "is_root": is_root
        })
    
    # Save to file
    output_path = 'all_joint_names.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Saved to {output_path}")
    print(f"\nStructure:")
    print(f"  - rig_joint_names: list of {len(joint_names)} joint names")
    print(f"  - joint_parents: list of {len(joint_parents)} parent indices")
    print(f"  - joint_parent_names: list of {len(joint_parents)} parent names")
    print(f"  - joint_connections: detailed list with index, joint, parent_index, parent, is_root")
    
    print("\nSample connections (first 15):")
    print("-" * 60)
    for conn in output["joint_connections"][:15]:
        arrow = "→ ROOT" if conn['is_root'] else f"← {conn['parent']}"
        print(f"  {conn['index']:3d}: {conn['joint']:25s} {arrow}")
    print("  ...")
    
    # Print skeleton hierarchy summary
    print("\n" + "=" * 60)
    print("SKELETON HIERARCHY SUMMARY")
    print("=" * 60)
    
    # Find roots
    roots = [c for c in output["joint_connections"] if c["is_root"]]
    print(f"\nRoot joints: {[r['joint'] for r in roots]}")
    
    # Count children per joint
    children_count = {}
    for c in output["joint_connections"]:
        parent = c["parent"]
        if parent not in children_count:
            children_count[parent] = []
        if not c["is_root"]:
            children_count[parent].append(c["joint"])
    
    # Show joints with multiple children (branching points)
    print("\nBranching points (joints with multiple children):")
    for joint, children in sorted(children_count.items()):
        if len(children) > 1:
            print(f"  {joint}: {children}")

if __name__ == "__main__":
    main()

