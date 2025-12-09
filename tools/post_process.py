import json
import numpy as np
from pathlib import Path


def angle_between_bones(joint_a, joint_b, joint_c):
    """
    Calculate angle at joint_b between bones A→B and B→C.
    
    Returns:
        Angle in degrees (0° = straight, 180° = fully bent)
    """
    bone1 = np.array(joint_b) - np.array(joint_a)
    bone2 = np.array(joint_c) - np.array(joint_b)
    
    bone1 = bone1 / np.linalg.norm(bone1)
    bone2 = bone2 / np.linalg.norm(bone2)
    
    cos_angle = np.clip(np.dot(bone1, bone2), -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


# Common angles using rig_joint_names (127 joints)
COMMON_ANGLES = {
    "left_elbow": ("l_uparm", "l_lowarm", "l_wrist"),
    "right_elbow": ("r_uparm", "r_lowarm", "r_wrist"),
    "left_knee": ("l_upleg", "l_lowleg", "l_foot"),
    "right_knee": ("r_upleg", "r_lowleg", "r_foot"),
    "left_shoulder": ("c_spine3", "l_uparm", "l_lowarm"),
    "right_shoulder": ("c_spine3", "r_uparm", "r_lowarm"),
    "left_hip": ("c_spine0", "l_upleg", "l_lowleg"),
    "right_hip": ("c_spine0", "r_upleg", "r_lowleg"),
    "spine_lower": ("root", "c_spine0", "c_spine1"),
    "spine_mid": ("c_spine0", "c_spine1", "c_spine2"),
    "spine_upper": ("c_spine1", "c_spine2", "c_spine3"),
    "neck": ("c_spine3", "c_neck", "c_head"),
}


def compute_angles_from_json(json_path, image_idx=0, person_idx=0, output_path=None):
    """
    Compute common joint angles from exported JSON.
    
    Args:
        json_path: Path to verbose all_coordinates.json
        image_idx: Which image (default 0)
        person_idx: Which person (default 0)
        output_path: Optional path to save results as JSON
    
    Returns:
        Dict of angle_name -> degrees
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    person = data["results"][image_idx]["persons"][person_idx]
    joint_names = person["rig_joint_names"]
    coords = np.array(person["joint_coordinates"])
    
    name_to_idx = {name: i for i, name in enumerate(joint_names)}
    
    angles = {}
    for angle_name, (j_a, j_b, j_c) in COMMON_ANGLES.items():
        try:
            a = coords[name_to_idx[j_a]]
            b = coords[name_to_idx[j_b]]
            c = coords[name_to_idx[j_c]]
            angles[angle_name] = round(angle_between_bones(a, b, c), 2)
        except KeyError:
            angles[angle_name] = None
    
    if output_path:
        with open(output_path, 'w') as f:
            json.dump(angles, f, indent=2)
        print(f"Saved to: {output_path}")
    
    return angles


def compute_custom_angle(json_path, joint_a, joint_b, joint_c, image_idx=0, person_idx=0):
    """
    Compute angle at joint_b using any three rig joints.
    
    Args:
        json_path: Path to verbose all_coordinates.json
        joint_a, joint_b, joint_c: Joint names from rig_joint_names
        image_idx, person_idx: Which image/person
    
    Returns:
        Angle in degrees
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    person = data["results"][image_idx]["persons"][person_idx]
    joint_names = person["rig_joint_names"]
    coords = np.array(person["joint_coordinates"])
    
    name_to_idx = {name: i for i, name in enumerate(joint_names)}
    
    a = coords[name_to_idx[joint_a]]
    b = coords[name_to_idx[joint_b]]
    c = coords[name_to_idx[joint_c]]
    
    return angle_between_bones(a, b, c)


if __name__ == "__main__":
    import sys
    
    json_path = sys.argv[1] if len(sys.argv) > 1 else "output_coordinates/verbose/all_coordinates.json"
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    print(f"Loading: {json_path}\n")
    
    angles = compute_angles_from_json(json_path, output_path=output_path)
    
    for name, val in angles.items():
        print(f"{name}: {val}°")
