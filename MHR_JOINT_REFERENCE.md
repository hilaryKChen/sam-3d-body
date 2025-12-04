# MHR 127 Joint Reference Guide

This document provides a comprehensive reference for the 127 joints in the MHR (Meta Human Rig) skeleton used by SAM 3D Body.

## Overview

| Category | Primary Joints | Twist Joints | Null Joints | Total |
|----------|---------------|--------------|-------------|-------|
| Root & World | 2 | 0 | 0 | 2 |
| Spine | 4 | 0 | 0 | 4 |
| Left Leg | 7 | 9 | 0 | 16 |
| Right Leg | 7 | 9 | 0 | 16 |
| Left Arm | 4 | 9 | 0 | 13 |
| Right Arm | 4 | 9 | 0 | 13 |
| Left Hand | 16 | 0 | 5 | 21 |
| Right Hand | 16 | 0 | 5 | 21 |
| Head & Neck | 3 | 2 | 1 | 6 |
| Face | 10 | 0 | 5 | 15 |
| **Total** | **73** | **38** | **16** | **127** |

### Joint Type Legend

- **Primary** ✅ - Core skeleton joints, recommended for motion tracking
- **Twist** 🔄 - Procedural joints for smooth skin deformation (use with caution)
- **Null** ⚪ - End markers/leaf joints (not useful for tracking)

---

## ⚠️ Important: Foot/Toe Detail Limitation

The **127 joints do NOT include individual toe joints**. The foot chain ends at the ball of foot:

```
ankle (l_foot) → l_talocrural → l_subtalar → l_transversetarsal → l_ball (END)
```

### 127 Joints vs 70 Keypoints - Foot Comparison

| Feature | 127 Joints (`pred_joint_coords`) | 70 Keypoints (`pred_keypoints_3d`) |
|---------|----------------------------------|-----------------------------------|
| **Ankle** | ✅ `l_foot` / `r_foot` | ✅ `left-ankle` / `right-ankle` |
| **Heel** | ❌ Not available | ✅ `left-heel` / `right-heel` |
| **Ball of foot** | ✅ `l_ball` / `r_ball` | ❌ Not available |
| **Big toe tip** | ❌ Not available | ✅ `left-big-toe-tip` / `right-big-toe-tip` |
| **Small toe tip** | ❌ Not available | ✅ `left-small-toe-tip` / `right-small-toe-tip` |
| **Fingers** | ✅ 21 joints per hand (detailed) | ✅ 21 keypoints per hand |

### Recommendation for Foot-Sensitive Exercises

For exercises requiring foot detail (squats, running, balance), **combine both outputs**:

```python
# Use 127 joints for body/spine/arms
joint_coords = person_output["pred_joint_coords"]  # 127 x 3

# Use 70 keypoints for toe/heel positions
keypoints_3d = person_output["pred_keypoints_3d"]  # 70 x 3

# Toe/heel indices in 70 keypoints (MHR70):
# 15: left-big-toe-tip
# 16: left-small-toe-tip
# 17: left-heel
# 18: right-big-toe-tip
# 19: right-small-toe-tip
# 20: right-heel
```

### 70 Keypoints Skeleton Connectivity

The 70 keypoints have **65 skeleton links** defined in `skeleton_info`. Here are the foot connections:

| Link ID | From | To | Description |
|---------|------|-----|-------------|
| 19 | `left_ankle` (13) | `left_big_toe` (15) | Left big toe |
| 20 | `left_ankle` (13) | `left_small_toe` (16) | Left pinky toe |
| 21 | `left_ankle` (13) | `left_heel` (17) | Left heel |
| 22 | `right_ankle` (14) | `right_big_toe` (18) | Right big toe |
| 23 | `right_ankle` (14) | `right_small_toe` (19) | Right pinky toe |
| 24 | `right_ankle` (14) | `right_heel` (20) | Right heel |

**Usage:**
```python
from sam_3d_body.metadata.mhr70 import pose_info

# Get skeleton links
skeleton_info = pose_info["skeleton_info"]

# Build skeleton lines from keypoints
keypoints_3d = person_output["pred_keypoints_3d"]  # 70 x 3

# Example: Get all skeleton edges
keypoint_names = list(pose_info["keypoint_info"].values())
name_to_idx = {kp["name"]: kp["id"] for kp in keypoint_names}

skeleton_edges = []
for link_id, link_info in skeleton_info.items():
    start_name, end_name = link_info["link"]
    start_idx = name_to_idx[start_name]
    end_idx = name_to_idx[end_name]
    skeleton_edges.append((start_idx, end_idx))
    # Draw line from keypoints_3d[start_idx] to keypoints_3d[end_idx]
```

---

## 1. Root & World (2 joints)

| Index | Joint Name | Parent | Type | Description |
|-------|------------|--------|------|-------------|
| 0 | `body_world` | body_world | ✅ Root | World origin |
| 1 | `root` | body_world | ✅ Primary | Pelvis/hip center |

---

## 2. Spine (4 joints)

| Index | Joint Name | Parent | Type | Description |
|-------|------------|--------|------|-------------|
| 34 | `c_spine0` | root | ✅ Primary | Lower spine (lumbar) |
| 35 | `c_spine1` | c_spine0 | ✅ Primary | Mid-lower spine |
| 36 | `c_spine2` | c_spine1 | ✅ Primary | Mid-upper spine |
| 37 | `c_spine3` | c_spine2 | ✅ Primary | Upper spine (thoracic/chest) |

**Hierarchy:** `root` → `c_spine0` → `c_spine1` → `c_spine2` → `c_spine3`

---

## 3. Left Leg (16 joints)

### Primary Joints (7)

| Index | Joint Name | Parent | Type | Description |
|-------|------------|--------|------|-------------|
| 2 | `l_upleg` | root | ✅ Primary | Left hip |
| 3 | `l_lowleg` | l_upleg | ✅ Primary | Left knee |
| 4 | `l_foot` | l_lowleg | ✅ Primary | Left ankle |
| 5 | `l_talocrural` | l_foot | ✅ Primary | Ankle detail |
| 6 | `l_subtalar` | l_talocrural | ✅ Primary | Foot rotation |
| 7 | `l_transversetarsal` | l_subtalar | ✅ Primary | Mid-foot |
| 8 | `l_ball` | l_transversetarsal | ✅ Primary | Ball of foot (no toe joints!) |

### Twist Joints (9)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 9 | `l_lowleg_twist1_proc` | l_lowleg | 🔄 Twist |
| 10 | `l_lowleg_twist2_proc` | l_lowleg | 🔄 Twist |
| 11 | `l_lowleg_twist3_proc` | l_lowleg | 🔄 Twist |
| 12 | `l_lowleg_twist4_proc` | l_lowleg | 🔄 Twist |
| 13 | `l_upleg_twist0_proc` | l_upleg | 🔄 Twist |
| 14 | `l_upleg_twist1_proc` | l_upleg | 🔄 Twist |
| 15 | `l_upleg_twist2_proc` | l_upleg | 🔄 Twist |
| 16 | `l_upleg_twist3_proc` | l_upleg | 🔄 Twist |
| 17 | `l_upleg_twist4_proc` | l_upleg | 🔄 Twist |

**Hierarchy:** `root` → `l_upleg` → `l_lowleg` → `l_foot` → `l_talocrural` → `l_subtalar` → `l_transversetarsal` → `l_ball`

---

## 4. Right Leg (16 joints)

### Primary Joints (7)

| Index | Joint Name | Parent | Type | Description |
|-------|------------|--------|------|-------------|
| 18 | `r_upleg` | root | ✅ Primary | Right hip |
| 19 | `r_lowleg` | r_upleg | ✅ Primary | Right knee |
| 20 | `r_foot` | r_lowleg | ✅ Primary | Right ankle |
| 21 | `r_talocrural` | r_foot | ✅ Primary | Ankle detail |
| 22 | `r_subtalar` | r_talocrural | ✅ Primary | Foot rotation |
| 23 | `r_transversetarsal` | r_subtalar | ✅ Primary | Mid-foot |
| 24 | `r_ball` | r_transversetarsal | ✅ Primary | Ball of foot (no toe joints!) |

### Twist Joints (9)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 25 | `r_lowleg_twist1_proc` | r_lowleg | 🔄 Twist |
| 26 | `r_lowleg_twist2_proc` | r_lowleg | 🔄 Twist |
| 27 | `r_lowleg_twist3_proc` | r_lowleg | 🔄 Twist |
| 28 | `r_lowleg_twist4_proc` | r_lowleg | 🔄 Twist |
| 29 | `r_upleg_twist0_proc` | r_upleg | 🔄 Twist |
| 30 | `r_upleg_twist1_proc` | r_upleg | 🔄 Twist |
| 31 | `r_upleg_twist2_proc` | r_upleg | 🔄 Twist |
| 32 | `r_upleg_twist3_proc` | r_upleg | 🔄 Twist |
| 33 | `r_upleg_twist4_proc` | r_upleg | 🔄 Twist |

**Hierarchy:** `root` → `r_upleg` → `r_lowleg` → `r_foot` → `r_talocrural` → `r_subtalar` → `r_transversetarsal` → `r_ball`

---

## 5. Left Arm (13 joints)

### Primary Joints (4)

| Index | Joint Name | Parent | Type | Description |
|-------|------------|--------|------|-------------|
| 74 | `l_clavicle` | c_spine3 | ✅ Primary | Left collarbone |
| 75 | `l_uparm` | l_clavicle | ✅ Primary | Left shoulder |
| 76 | `l_lowarm` | l_uparm | ✅ Primary | Left elbow |
| 77 | `l_wrist_twist` | l_lowarm | ✅ Primary | Wrist rotation |
| 78 | `l_wrist` | l_wrist_twist | ✅ Primary | Left wrist |

### Twist Joints (9)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 101 | `l_lowarm_twist1_proc` | l_lowarm | 🔄 Twist |
| 102 | `l_lowarm_twist2_proc` | l_lowarm | 🔄 Twist |
| 103 | `l_lowarm_twist3_proc` | l_lowarm | 🔄 Twist |
| 104 | `l_lowarm_twist4_proc` | l_lowarm | 🔄 Twist |
| 105 | `l_uparm_twist0_proc` | l_uparm | 🔄 Twist |
| 106 | `l_uparm_twist1_proc` | l_uparm | 🔄 Twist |
| 107 | `l_uparm_twist2_proc` | l_uparm | 🔄 Twist |
| 108 | `l_uparm_twist3_proc` | l_uparm | 🔄 Twist |
| 109 | `l_uparm_twist4_proc` | l_uparm | 🔄 Twist |

**Hierarchy:** `c_spine3` → `l_clavicle` → `l_uparm` → `l_lowarm` → `l_wrist_twist` → `l_wrist`

---

## 6. Right Arm (13 joints)

### Primary Joints (4)

| Index | Joint Name | Parent | Type | Description |
|-------|------------|--------|------|-------------|
| 38 | `r_clavicle` | c_spine3 | ✅ Primary | Right collarbone |
| 39 | `r_uparm` | r_clavicle | ✅ Primary | Right shoulder |
| 40 | `r_lowarm` | r_uparm | ✅ Primary | Right elbow |
| 41 | `r_wrist_twist` | r_lowarm | ✅ Primary | Wrist rotation |
| 42 | `r_wrist` | r_wrist_twist | ✅ Primary | Right wrist |

### Twist Joints (9)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 65 | `r_lowarm_twist1_proc` | r_lowarm | 🔄 Twist |
| 66 | `r_lowarm_twist2_proc` | r_lowarm | 🔄 Twist |
| 67 | `r_lowarm_twist3_proc` | r_lowarm | 🔄 Twist |
| 68 | `r_lowarm_twist4_proc` | r_lowarm | 🔄 Twist |
| 69 | `r_uparm_twist0_proc` | r_uparm | 🔄 Twist |
| 70 | `r_uparm_twist1_proc` | r_uparm | 🔄 Twist |
| 71 | `r_uparm_twist2_proc` | r_uparm | 🔄 Twist |
| 72 | `r_uparm_twist3_proc` | r_uparm | 🔄 Twist |
| 73 | `r_uparm_twist4_proc` | r_uparm | 🔄 Twist |

**Hierarchy:** `c_spine3` → `r_clavicle` → `r_uparm` → `r_lowarm` → `r_wrist_twist` → `r_wrist`

---

## 7. Left Hand (21 joints)

| Index | Joint Name | Parent | Type | Description |
|-------|------------|--------|------|-------------|
| 96 | `l_thumb0` | l_wrist | ✅ Primary | Left thumb base at wrist / 左手拇指根部（连接手腕） |
| 97 | `l_thumb1` | l_thumb0 | ✅ Primary | Left thumb first joint / 左手拇指第一指关节 |
| 98 | `l_thumb2` | l_thumb1 | ✅ Primary | Left thumb second joint / 左手拇指第二指关节 |
| 99 | `l_thumb3` | l_thumb2 | ✅ Primary | Left thumb tip joint / 左手拇指指尖关节 |
| 92 | `l_index1` | l_wrist | ✅ Primary | Left index finger base / 左手食指根部关节 |
| 93 | `l_index2` | l_index1 | ✅ Primary | Left index finger middle joint / 左手食指中间关节 |
| 94 | `l_index3` | l_index2 | ✅ Primary | Left index finger tip joint / 左手食指指尖关节 |
| 88 | `l_middle1` | l_wrist | ✅ Primary | Left middle finger base / 左手中指根部关节 |
| 89 | `l_middle2` | l_middle1 | ✅ Primary | Left middle finger middle joint / 左手中指中间关节 |
| 90 | `l_middle3` | l_middle2 | ✅ Primary | Left middle finger tip joint / 左手中指指尖关节 |
| 84 | `l_ring1` | l_wrist | ✅ Primary | Left ring finger base / 左手无名指根部关节 |
| 85 | `l_ring2` | l_ring1 | ✅ Primary | Left ring finger middle joint / 左手无名指中间关节 |
| 86 | `l_ring3` | l_ring2 | ✅ Primary | Left ring finger tip joint / 左手无名指指尖关节 |
| 79 | `l_pinky0` | l_wrist | ✅ Primary | Left pinky base at wrist / 左手小指根部（连接手腕） |
| 80 | `l_pinky1` | l_pinky0 | ✅ Primary | Left pinky first joint / 左手小指第一指关节 |
| 81 | `l_pinky2` | l_pinky1 | ✅ Primary | Left pinky second joint / 左手小指第二指关节 |
| 82 | `l_pinky3` | l_pinky2 | ✅ Primary | Left pinky tip joint / 左手小指指尖关节 |


### Thumb (5 joints)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 96 | `l_thumb0` | l_wrist | ✅ Primary |
| 97 | `l_thumb1` | l_thumb0 | ✅ Primary |
| 98 | `l_thumb2` | l_thumb1 | ✅ Primary |
| 99 | `l_thumb3` | l_thumb2 | ✅ Primary |
| 100 | `l_thumb_null` | l_thumb3 | ⚪ Null |

### Index Finger (4 joints)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 92 | `l_index1` | l_wrist | ✅ Primary |
| 93 | `l_index2` | l_index1 | ✅ Primary |
| 94 | `l_index3` | l_index2 | ✅ Primary |
| 95 | `l_index_null` | l_index3 | ⚪ Null |

### Middle Finger (4 joints)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 88 | `l_middle1` | l_wrist | ✅ Primary |
| 89 | `l_middle2` | l_middle1 | ✅ Primary |
| 90 | `l_middle3` | l_middle2 | ✅ Primary |
| 91 | `l_middle_null` | l_middle3 | ⚪ Null |

### Ring Finger (4 joints)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 84 | `l_ring1` | l_wrist | ✅ Primary |
| 85 | `l_ring2` | l_ring1 | ✅ Primary |
| 86 | `l_ring3` | l_ring2 | ✅ Primary |
| 87 | `l_ring_null` | l_ring3 | ⚪ Null |

### Pinky Finger (5 joints)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 79 | `l_pinky0` | l_wrist | ✅ Primary |
| 80 | `l_pinky1` | l_pinky0 | ✅ Primary |
| 81 | `l_pinky2` | l_pinky1 | ✅ Primary |
| 82 | `l_pinky3` | l_pinky2 | ✅ Primary |
| 83 | `l_pinky_null` | l_pinky3 | ⚪ Null |

---

## 8. Right Hand (21 joints)

| Index | Joint Name | Parent | Type | Description |
|-------|------------|--------|------|-------------|
| 60 | `r_thumb0` | r_wrist | ✅ Primary | Right thumb base at wrist / 右手拇指根部（连接手腕） |
| 61 | `r_thumb1` | r_thumb0 | ✅ Primary | Right thumb first joint / 右手拇指第一指关节 |
| 62 | `r_thumb2` | r_thumb1 | ✅ Primary | Right thumb second joint / 右手拇指第二指关节 |
| 63 | `r_thumb3` | r_thumb2 | ✅ Primary | Right thumb tip joint / 右手拇指指尖关节 |
| 56 | `r_index1` | r_wrist | ✅ Primary | Right index finger base / 右手食指根部关节 |
| 57 | `r_index2` | r_index1 | ✅ Primary | Right index finger middle joint / 右手食指中间关节 |
| 58 | `r_index3` | r_index2 | ✅ Primary | Right index finger tip joint / 右手食指指尖关节 |
| 52 | `r_middle1` | r_wrist | ✅ Primary | Right middle finger base / 右手中指根部关节 |
| 53 | `r_middle2` | r_middle1 | ✅ Primary | Right middle finger middle joint / 右手中指中间关节 |
| 54 | `r_middle3` | r_middle2 | ✅ Primary | Right middle finger tip joint / 右手中指指尖关节 |
| 48 | `r_ring1` | r_wrist | ✅ Primary | Right ring finger base / 右手无名指根部关节 |
| 49 | `r_ring2` | r_ring1 | ✅ Primary | Right ring finger middle joint / 右手无名指中间关节 |
| 50 | `r_ring3` | r_ring2 | ✅ Primary | Right ring finger tip joint / 右手无名指指尖关节 |
| 43 | `r_pinky0` | r_wrist | ✅ Primary | Right pinky base at wrist / 右手小指根部（连接手腕） |
| 44 | `r_pinky1` | r_pinky0 | ✅ Primary | Right pinky first joint / 右手小指第一指关节 |
| 45 | `r_pinky2` | r_pinky1 | ✅ Primary | Right pinky second joint / 右手小指第二指关节 |
| 46 | `r_pinky3` | r_pinky2 | ✅ Primary | Right pinky tip joint / 右手小指指尖关节 |





### Thumb (5 joints)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 60 | `r_thumb0` | r_wrist | ✅ Primary |
| 61 | `r_thumb1` | r_thumb0 | ✅ Primary |
| 62 | `r_thumb2` | r_thumb1 | ✅ Primary |
| 63 | `r_thumb3` | r_thumb2 | ✅ Primary |
| 64 | `r_thumb_null` | r_thumb3 | ⚪ Null |

### Index Finger (4 joints)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 56 | `r_index1` | r_wrist | ✅ Primary |
| 57 | `r_index2` | r_index1 | ✅ Primary |
| 58 | `r_index3` | r_index2 | ✅ Primary |
| 59 | `r_index_null` | r_index3 | ⚪ Null |

### Middle Finger (4 joints)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 52 | `r_middle1` | r_wrist | ✅ Primary |
| 53 | `r_middle2` | r_middle1 | ✅ Primary |
| 54 | `r_middle3` | r_middle2 | ✅ Primary |
| 55 | `r_middle_null` | r_middle3 | ⚪ Null |

### Ring Finger (4 joints)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 48 | `r_ring1` | r_wrist | ✅ Primary |
| 49 | `r_ring2` | r_ring1 | ✅ Primary |
| 50 | `r_ring3` | r_ring2 | ✅ Primary |
| 51 | `r_ring_null` | r_ring3 | ⚪ Null |

### Pinky Finger (5 joints)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 43 | `r_pinky0` | r_wrist | ✅ Primary |
| 44 | `r_pinky1` | r_pinky0 | ✅ Primary |
| 45 | `r_pinky2` | r_pinky1 | ✅ Primary |
| 46 | `r_pinky3` | r_pinky2 | ✅ Primary |
| 47 | `r_pinky_null` | r_pinky3 | ⚪ Null |

---

## 9. Head & Neck (6 joints)

| Index | Joint Name | Parent | Type | Description |
|-------|------------|--------|------|-------------|
| 110 | `c_neck` | c_spine3 | ✅ Primary | Neck base |
| 111 | `c_neck_twist1_proc` | c_neck | 🔄 Twist | Neck twist |
| 112 | `c_neck_twist0_proc` | c_neck | 🔄 Twist | Neck twist |
| 113 | `c_head` | c_neck | ✅ Primary | Head center |
| 126 | `c_head_null` | c_head | ⚪ Null | Head endpoint |

**Hierarchy:** `c_spine3` → `c_neck` → `c_head`

---

## 10. Face (15 joints)
| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 122 | `r_eye` | c_head | ✅ Primary |
| 124 | `l_eye` | c_head | ✅ Primary |
| 114 | `c_jaw` | c_head | ✅ Primary |
| 115 | `c_teeth` | c_jaw | ✅ Primary |
| 117 | `c_tongue0` | c_jaw | ✅ Primary |
| 118 | `c_tongue1` | c_tongue0 | ✅ Primary |
| 119 | `c_tongue2` | c_tongue1 | ✅ Primary |
| 120 | `c_tongue3` | c_tongue2 | ✅ Primary |
| 121 | `c_tongue4` | c_tongue3 | ✅ Primary |

### Eyes (4 joints)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 122 | `r_eye` | c_head | ✅ Primary |
| 123 | `r_eye_null` | r_eye | ⚪ Null |
| 124 | `l_eye` | c_head | ✅ Primary |
| 125 | `l_eye_null` | l_eye | ⚪ Null |

### Jaw & Mouth (4 joints)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 114 | `c_jaw` | c_head | ✅ Primary |
| 115 | `c_teeth` | c_jaw | ✅ Primary |
| 116 | `c_jaw_null` | c_jaw | ⚪ Null |

### Tongue (5 joints)

| Index | Joint Name | Parent | Type |
|-------|------------|--------|------|
| 117 | `c_tongue0` | c_jaw | ✅ Primary |
| 118 | `c_tongue1` | c_tongue0 | ✅ Primary |
| 119 | `c_tongue2` | c_tongue1 | ✅ Primary |
| 120 | `c_tongue3` | c_tongue2 | ✅ Primary |
| 121 | `c_tongue4` | c_tongue3 | ✅ Primary |

---

## Quick Reference: Recommended Joints for Exercise Tracking

For exercise/motion recognition, use these **primary joints** (excluding twist, null, and face joints):

```python
EXERCISE_TRACKING_JOINTS = [
    # Root
    1,   # root (pelvis)
    
    # Spine
    34,  # c_spine0
    35,  # c_spine1
    36,  # c_spine2
    37,  # c_spine3
    
    # Head/Neck
    110, # c_neck
    113, # c_head
    
    # Left Leg
    2,   # l_upleg (hip)
    3,   # l_lowleg (knee)
    4,   # l_foot (ankle)
    8,   # l_ball (toe)
    
    # Right Leg
    18,  # r_upleg (hip)
    19,  # r_lowleg (knee)
    20,  # r_foot (ankle)
    24,  # r_ball (toe)
    
    # Left Arm
    74,  # l_clavicle
    75,  # l_uparm (shoulder)
    76,  # l_lowarm (elbow)
    78,  # l_wrist
    
    # Right Arm
    38,  # r_clavicle
    39,  # r_uparm (shoulder)
    40,  # r_lowarm (elbow)
    42,  # r_wrist
]
```

**Total: 24 joints** - sufficient for most exercise form detection.

---

## Skeleton Hierarchy Diagram

```
body_world (0)
└── root (1) [Pelvis]
    ├── l_upleg (2) → l_lowleg (3) → l_foot (4) → ... → l_ball (8)
    ├── r_upleg (18) → r_lowleg (19) → r_foot (20) → ... → r_ball (24)
    └── c_spine0 (34) → c_spine1 (35) → c_spine2 (36) → c_spine3 (37)
        ├── l_clavicle (74) → l_uparm (75) → l_lowarm (76) → l_wrist (78) → [fingers]
        ├── r_clavicle (38) → r_uparm (39) → r_lowarm (40) → r_wrist (42) → [fingers]
        └── c_neck (110) → c_head (113)
            ├── l_eye (124)
            ├── r_eye (122)
            └── c_jaw (114) → c_tongue0-4 (117-121)
```

---

## Appendix: MHR70 Keypoints Reference (70 keypoints)

For foot/toe tracking, use `pred_keypoints_3d` which provides these 70 keypoints:

### Body & Face (0-14)

| Index | Name | Parent Connection |
|-------|------|-------------------|
| 0 | `nose` | - |
| 1 | `left_eye` | nose |
| 2 | `right_eye` | nose |
| 3 | `left_ear` | left_eye |
| 4 | `right_ear` | right_eye |
| 5 | `left_shoulder` | left_ear |
| 6 | `right_shoulder` | right_ear |
| 7 | `left_elbow` | left_shoulder |
| 8 | `right_elbow` | right_shoulder |
| 9 | `left_hip` | left_shoulder |
| 10 | `right_hip` | right_shoulder |
| 11 | `left_knee` | left_hip |
| 12 | `right_knee` | right_hip |
| 13 | `left_ankle` | left_knee |
| 14 | `right_ankle` | right_knee |

### Feet with Toes & Heel (15-20) ✅

| Index | Name | Parent Connection |
|-------|------|-------------------|
| 15 | `left_big_toe_tip` | left_ankle |
| 16 | `left_small_toe_tip` | left_ankle |
| 17 | `left_heel` | left_ankle |
| 18 | `right_big_toe_tip` | right_ankle |
| 19 | `right_small_toe_tip` | right_ankle |
| 20 | `right_heel` | right_ankle |

### Right Hand (21-41)

| Index | Name | Parent Connection |
|-------|------|-------------------|
| 21 | `right_thumb_tip` | 22 |
| 22 | `right_thumb_first_joint` | 23 |
| 23 | `right_thumb_second_joint` | 24 |
| 24 | `right_thumb_third_joint` | right_wrist |
| 25 | `right_index_tip` | 26 |
| 26 | `right_index_first_joint` | 27 |
| 27 | `right_index_second_joint` | 28 |
| 28 | `right_index_third_joint` | right_wrist |
| 29 | `right_middle_tip` | 30 |
| 30 | `right_middle_first_joint` | 31 |
| 31 | `right_middle_second_joint` | 32 |
| 32 | `right_middle_third_joint` | right_wrist |
| 33 | `right_ring_tip` | 34 |
| 34 | `right_ring_first_joint` | 35 |
| 35 | `right_ring_second_joint` | 36 |
| 36 | `right_ring_third_joint` | right_wrist |
| 37 | `right_pinky_tip` | 38 |
| 38 | `right_pinky_first_joint` | 39 |
| 39 | `right_pinky_second_joint` | 40 |
| 40 | `right_pinky_third_joint` | right_wrist |
| 41 | `right_wrist` | right_elbow |

### Left Hand (42-62)

| Index | Name | Parent Connection |
|-------|------|-------------------|
| 42 | `left_thumb_tip` | 43 |
| 43 | `left_thumb_first_joint` | 44 |
| 44 | `left_thumb_second_joint` | 45 |
| 45 | `left_thumb_third_joint` | left_wrist |
| 46 | `left_index_tip` | 47 |
| 47 | `left_index_first_joint` | 48 |
| 48 | `left_index_second_joint` | 49 |
| 49 | `left_index_third_joint` | left_wrist |
| 50 | `left_middle_tip` | 51 |
| 51 | `left_middle_first_joint` | 52 |
| 52 | `left_middle_second_joint` | 53 |
| 53 | `left_middle_third_joint` | left_wrist |
| 54 | `left_ring_tip` | 55 |
| 55 | `left_ring_first_joint` | 56 |
| 56 | `left_ring_second_joint` | 57 |
| 57 | `left_ring_third_joint` | left_wrist |
| 58 | `left_pinky_tip` | 59 |
| 59 | `left_pinky_first_joint` | 60 |
| 60 | `left_pinky_second_joint` | 61 |
| 61 | `left_pinky_third_joint` | left_wrist |
| 62 | `left_wrist` | left_elbow |

### Extra Anatomical Points (63-69)

| Index | Name | Description |
|-------|------|-------------|
| 63 | `left_olecranon` | Back of left elbow |
| 64 | `right_olecranon` | Back of right elbow |
| 65 | `left_cubital_fossa` | Inner left elbow |
| 66 | `right_cubital_fossa` | Inner right elbow |
| 67 | `left_acromion` | Left shoulder tip |
| 68 | `right_acromion` | Right shoulder tip |
| 69 | `neck` | Base of neck |

