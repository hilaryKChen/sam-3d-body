"""
深蹲动作分析模块
基于SAM 3D Body模型的127个rig joints坐标进行深蹲动作错误检测

坐标系说明:
- SAM 3D Body输出的joint_coordinates是在"body_world"坐标系下
- 该坐标系以身体为中心,Y轴不一定与重力方向一致
- 需要使用global_rotation进行坐标系校准,转换到世界坐标系

校准后的世界坐标系约定:
- Y轴: 垂直方向 (正值向上,与重力相反)
- Z轴: 前后方向 (正值向前/离开摄像头)
- X轴: 左右方向 (正值向右)
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
from scipy.spatial.transform import Rotation


class SquatPhase(Enum):
    """深蹲阶段"""
    STANDING = "站立位"
    DESCENDING = "下蹲阶段"
    BOTTOM = "底部位"
    ASCENDING = "上升阶段"
    RETURNING = "还原站立"


@dataclass
class ErrorReport:
    """错误报告"""
    phase: SquatPhase
    body_part: str  # 腰部/髋部/膝部/腕掌
    error_type: str
    severity: str  # low/medium/high
    value: float  # 实际检测值
    threshold: float  # 阈值
    description: str


# ============================================
# 关键关节名称映射
# ============================================
JOINT_NAMES = {
    # 骨盆/腰部
    "root": "root",
    "spine0": "c_spine0",
    "spine1": "c_spine1", 
    "spine2": "c_spine2",
    "spine3": "c_spine3",
    
    # 髋部/腿部
    "l_hip": "l_upleg",
    "r_hip": "r_upleg",
    "l_knee": "l_lowleg",
    "r_knee": "r_lowleg",
    "l_ankle": "l_foot",
    "r_ankle": "r_foot",
    "l_toe": "l_ball", #前脚掌
    "r_toe": "r_ball",
    
    # 上肢
    "l_shoulder": "l_uparm",
    "r_shoulder": "r_uparm",
    "l_elbow": "l_lowarm",
    "r_elbow": "r_lowarm",
    "l_wrist": "l_wrist",
    "r_wrist": "r_wrist",
    
    # 手部中指(用于判断手掌朝向)
    "l_middle": "l_middle1",
    "r_middle": "r_middle1",
    
    # 头颈
    "neck": "c_neck",
    "head": "c_head",
}


# ============================================
# 阈值配置 (可根据实际情况调整)
# ============================================
THRESHOLDS = {
    # 阶段判断阈值 (膝关节角度)
    "phase_standing_knee_min": 160,      # 站立时膝关节最小角度
    "phase_bottom_knee_max": 100,        # 底部时膝关节最大角度
    
    # 腰部检测阈值
    "torso_forward_lean_max": 45,        # 躯干前倾最大角度
    "torso_forward_lean_warning": 35,    # 躯干前倾警告角度
    "spine_flexion_change_max": 15,      # 脊椎弯曲变化阈值(塌腰检测)
    "butt_wink_threshold": 20,           # 屁股眨眼检测阈值(骨盆后倾角度)
    "torso_hyperextension_max": 10,      # 腰部过伸最大角度
    
    # 髋部检测阈值
    "hip_asymmetry_max": 0.03,           # 髋部左右高度差(相对身高比例)
    "hip_shift_max": 0.05,               # 髋部水平偏移最大值
    "hip_backward_ratio_max": 0.4,       # 髋部后移与下蹲深度比例
    "good_morning_angle_diff": 20,       # Good Morning检测:躯干角度变化与膝角度变化差
    
    # 膝部检测阈值
    "knee_valgus_angle_max": 10,         # 膝内扣最大角度
    "knee_forward_max": 0.14,             # 膝超前移(超过脚尖的距离)
    "knee_hyperextension_max": 5,        # 膝超伸角度
    "knee_wobble_threshold": 5,          # 膝盖摇晃检测阈值
    
    # 腕部检测阈值
    "wrist_height_diff_max": 0.03,       # 左右手腕高度差
    "wrist_extension_max": 30,           # 手腕伸展最大角度
    "wrist_deviation_max": 15,           # 手腕桡偏/尺偏最大角度
    "wrist_angle_variance_max": 10,      # 手腕角度变化阈值(不稳)
}


# ============================================
# 工具函数
# ============================================

def angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """计算两个向量之间的夹角(度)"""
    v1_norm = v1 / np.linalg.norm(v1)
    v2_norm = v2 / np.linalg.norm(v2)
    cos_angle = np.clip(np.dot(v1_norm, v2_norm), -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def angle_at_joint(joint_a: np.ndarray, joint_b: np.ndarray, joint_c: np.ndarray) -> float:
    """
    计算在joint_b处由A→B和B→C两个骨骼形成的夹角
    返回: 角度 (0° = 完全折叠, 180° = 完全伸直)
    """
    bone1 = joint_a - joint_b
    bone2 = joint_c - joint_b
    return angle_between_vectors(bone1, bone2)


def signed_angle_in_plane(v1: np.ndarray, v2: np.ndarray, normal: np.ndarray) -> float:
    """
    计算在指定平面内两向量的有符号夹角
    用于判断内扣/外翻方向
    """
    angle = angle_between_vectors(v1, v2)
    cross = np.cross(v1, v2)
    if np.dot(cross, normal) < 0:
        angle = -angle
    return angle


def project_to_plane(point: np.ndarray, plane_normal: np.ndarray) -> np.ndarray:
    """将点投影到平面上"""
    return point - np.dot(point, plane_normal) * plane_normal


def euler_zyx_to_rotation_matrix(euler_angles: np.ndarray) -> np.ndarray:
    """
    将ZYX顺序的Euler角转换为旋转矩阵
    
    SAM 3D Body使用ZYX顺序的Euler角:
    - 先绕Z轴旋转
    - 再绕Y轴旋转  
    - 最后绕X轴旋转
    
    Args:
        euler_angles: [rz, ry, rx] 弧度制
    
    Returns:
        3x3旋转矩阵
    """
    r = Rotation.from_euler('ZYX', euler_angles, degrees=False)
    return r.as_matrix()


class SquatAnalyzer:
    """
    深蹲动作分析器
    
    重要: 该分析器会自动使用global_rotation将坐标从body_world转换到世界坐标系,
    使得Y轴与重力方向对齐(负Y方向为重力方向)
    """
    
    def __init__(self, thresholds: dict = None, calibrate_coords: bool = True):
        """
        Args:
            thresholds: 自定义阈值字典
            calibrate_coords: 是否使用global_rotation校准坐标系 (默认True)
                - True: 应用global_rotation, Y轴对齐重力
                - False: 使用原始body_world坐标 (仅当你确定不需要方向判断时使用)
        """
        self.thresholds = thresholds or THRESHOLDS
        self.joint_names = None
        self.name_to_idx = None
        self.calibrate_coords = calibrate_coords
        self.global_rotation = None
        self.rotation_matrix = None
        
    def load_frame(self, json_path: str, image_idx: int = 0, person_idx: int = 0) -> dict:
        """
        加载单帧数据并校准坐标系
        
        支持两种JSON格式:
        1. 单图像格式: {"image_name": ..., "persons": [...]}
        2. 多图像格式: {"results": [{"image_name": ..., "persons": [...]}, ...]}
        
        坐标校准说明:
        - joint_coordinates是在body_world坐标系下
        - global_rotation是身体相对于世界/相机的旋转(ZYX Euler角)
        - 通过应用global_rotation,将坐标转换到世界坐标系
        - 世界坐标系中,Y轴与重力方向对齐
        """
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # 支持两种格式
        if "results" in data:
            # 多图像格式
            person = data["results"][image_idx]["persons"][person_idx]
        elif "persons" in data:
            # 单图像格式
            person = data["persons"][person_idx]
        else:
            raise ValueError(f"Unsupported JSON format. Expected 'results' or 'persons' key.")
        self.joint_names = person["rig_joint_names"]
        self.coords_raw = np.array(person["joint_coordinates"])  # 原始body_world坐标
        self.name_to_idx = {name: i for i, name in enumerate(self.joint_names)}
        
        # 加载global_rotation并进行坐标校准
        if self.calibrate_coords and "global_rotation" in person:
            self.global_rotation = np.array(person["global_rotation"])
            self.rotation_matrix = euler_zyx_to_rotation_matrix(self.global_rotation)
            
            # 应用旋转: 将body_world坐标转换到世界坐标系
            # 世界坐标 = R @ body_world坐标
            self.coords = (self.rotation_matrix @ self.coords_raw.T).T
            
            # 调试信息 (仅在verbose模式显示)
            # print(f"[Calibration] global_rotation (ZYX Euler): {np.degrees(self.global_rotation)}")
        else:
            self.coords = self.coords_raw.copy()
            if self.calibrate_coords:
                print("[Warning] global_rotation not found, using raw body_world coordinates")
        
        return person
    
    def load_frame_data(self, person_data: dict) -> None:
        """
        从person字典直接加载数据(用于批量处理)
        
        Args:
            person_data: 包含rig_joint_names, joint_coordinates, global_rotation的字典
        """
        self.joint_names = person_data["rig_joint_names"]
        self.coords_raw = np.array(person_data["joint_coordinates"])
        self.name_to_idx = {name: i for i, name in enumerate(self.joint_names)}
        
        if self.calibrate_coords and "global_rotation" in person_data:
            self.global_rotation = np.array(person_data["global_rotation"])
            self.rotation_matrix = euler_zyx_to_rotation_matrix(self.global_rotation)
            self.coords = (self.rotation_matrix @ self.coords_raw.T).T
        else:
            self.coords = self.coords_raw.copy()
    
    def get_joint(self, name: str) -> np.ndarray:
        """获取关节坐标"""
        joint_name = JOINT_NAMES.get(name, name)
        return self.coords[self.name_to_idx[joint_name]]
    
    # ============================================
    # 基础测量函数
    # ============================================
    
    def get_knee_angle(self, side: str = "both") -> float:
        """获取膝关节角度"""
        if side == "left":
            return angle_at_joint(
                self.get_joint("l_hip"),
                self.get_joint("l_knee"),
                self.get_joint("l_ankle")
            )
        elif side == "right":
            return angle_at_joint(
                self.get_joint("r_hip"),
                self.get_joint("r_knee"),
                self.get_joint("r_ankle")
            )
        else:
            left = self.get_knee_angle("left")
            right = self.get_knee_angle("right")
            return (left + right) / 2
    
    def get_hip_angle(self, side: str = "both") -> float:
        """获取髋关节角度 (躯干与大腿的夹角)"""
        if side == "left":
            return angle_at_joint(
                self.get_joint("spine1"),
                self.get_joint("l_hip"),
                self.get_joint("l_knee")
            )
        elif side == "right":
            return angle_at_joint(
                self.get_joint("spine1"),
                self.get_joint("r_hip"),
                self.get_joint("r_knee")
            )
        else:
            left = self.get_hip_angle("left")
            right = self.get_hip_angle("right")
            return (left + right) / 2
    
    def get_torso_lean_angle(self) -> float:
        """
        获取躯干前倾角度 (相对于垂直方向)
        
        注意: 
        - SAM 3D Body坐标系: Y轴负方向为上(与重力相反)
        - 返回值: 0°=直立, 正值=前倾, 负值=后仰
        
        Returns:
            角度(度): 0°=直立, 正值=前倾, 90°=水平前倾
        """
        spine_bottom = self.get_joint("spine0")
        spine_top = self.get_joint("spine3")
        torso_vector = spine_top - spine_bottom
        
        # Y轴负方向为上(头的方向)
        vertical_up = np.array([0, -1, 0])
        
        # 计算躯干与垂直向上方向的夹角
        angle = angle_between_vectors(torso_vector, vertical_up)
        
        # 判断前倾/后仰方向
        # 在SAM坐标系中,Z轴负方向是朝向相机(前方)
        # 前倾时spine_top的Z应该比spine_bottom更负(更靠近相机)
        if torso_vector[2] > 0:  # 后仰(Z正方向=远离相机)
            angle = -angle
            
        return angle
    
    def get_spine_curvature(self) -> dict:
        """获取脊椎各段曲率"""
        return {
            "lower": angle_at_joint(
                self.get_joint("root"),
                self.get_joint("spine0"),
                self.get_joint("spine1")
            ),
            "mid": angle_at_joint(
                self.get_joint("spine0"),
                self.get_joint("spine1"),
                self.get_joint("spine2")
            ),
            "upper": angle_at_joint(
                self.get_joint("spine1"),
                self.get_joint("spine2"),
                self.get_joint("spine3")
            )
        }
    
    def get_pelvis_tilt(self) -> float:
        """
        获取骨盆倾斜角度
        用于检测butt wink (骨盆后倾)
        """
        root = self.get_joint("root")
        spine0 = self.get_joint("spine0")
        
        # 骨盆向量 (从root到spine0)
        pelvis_vector = spine0 - root
        
        # 在矢状面(YZ平面)投影
        pelvis_2d = np.array([pelvis_vector[1], pelvis_vector[2]])
        vertical_2d = np.array([-1, 0])  # Y轴负方向
        
        angle = np.degrees(np.arctan2(
            pelvis_2d[1] * vertical_2d[0] - pelvis_2d[0] * vertical_2d[1],
            np.dot(pelvis_2d, vertical_2d)
        ))
        return angle
    
    def get_hip_position_relative_to_feet(self) -> dict:
        """获取髋部相对于脚的位置"""
        l_hip = self.get_joint("l_hip")
        r_hip = self.get_joint("r_hip")
        l_ankle = self.get_joint("l_ankle")
        r_ankle = self.get_joint("r_ankle")
        
        hip_center = (l_hip + r_hip) / 2
        ankle_center = (l_ankle + r_ankle) / 2
        
        return {
            "backward_shift": hip_center[2] - ankle_center[2],  # Z方向(前后)
            "lateral_shift": hip_center[0] - ankle_center[0],   # X方向(左右)
            "height_diff": hip_center[1] - ankle_center[1],     # Y方向(上下)
        }
    
    def get_hip_symmetry(self) -> dict:
        """获取髋部对称性"""
        l_hip = self.get_joint("l_hip")
        r_hip = self.get_joint("r_hip")
        
        return {
            "height_diff": abs(l_hip[1] - r_hip[1]),  # 左右高度差
            "depth_diff": abs(l_hip[2] - r_hip[2]),   # 前后差
        }
    
    def get_knee_valgus_angle(self, side: str) -> float:
        """
        获取膝内扣/外翻角度
        正值 = 内扣, 负值 = 外翻
        """
        if side == "left":
            hip = self.get_joint("l_hip")
            knee = self.get_joint("l_knee")
            ankle = self.get_joint("l_ankle")
        else:
            hip = self.get_joint("r_hip")
            knee = self.get_joint("r_knee")
            ankle = self.get_joint("r_ankle")
        
        # 投影到冠状面(XY平面)
        thigh_2d = np.array([knee[0] - hip[0], knee[1] - hip[1]])
        shank_2d = np.array([ankle[0] - knee[0], ankle[1] - knee[1]])
        
        # 计算偏离角度
        ideal_vertical = np.array([0, 1])
        
        # 膝盖相对于髋-踝连线的偏离
        hip_ankle_line = np.array([ankle[0] - hip[0], ankle[2] - hip[2]]) # XZ平面踝-髋连线
        knee_offset = np.array([knee[0] - hip[0], knee[2] - hip[2]]) # XZ平面膝-髋连线
        
        # 在水平面上计算膝盖的内/外偏移
        cross = hip_ankle_line[0] * knee_offset[1] - hip_ankle_line[1] * knee_offset[0]
        
        # 计算偏移角度
        if np.linalg.norm(hip_ankle_line) > 0.01:
            offset_dist = cross / np.linalg.norm(hip_ankle_line)
            thigh_length = np.linalg.norm(knee - hip)
            if thigh_length > 0.01:
                valgus_angle = np.degrees(np.arcsin(np.clip(offset_dist / thigh_length, -1, 1))) # offset_dist向量（XZ平面内）与thigh 3D向量之间的夹角
                return valgus_angle if side == "left" else -valgus_angle  # 存疑to verify
        return 0
    
    def get_knee_forward_position(self, side: str) -> float:
        """
        获取膝盖前移量(相对于脚尖)
        正值 = 膝盖超过脚尖
        """
        if side == "left":
            knee = self.get_joint("l_knee")
            toe = self.get_joint("l_toe")
        else:
            knee = self.get_joint("r_knee")
            toe = self.get_joint("r_toe")
        
        return knee[2] - toe[2]  # Z方向差值：正值膝盖向后移，负值膝盖向前移 存疑to verify是否应为toe-knee
    
    def get_wrist_angle(self, side: str) -> dict:
        """获取手腕角度"""
        if side == "left":
            elbow = self.get_joint("l_elbow")
            wrist = self.get_joint("l_wrist")
            middle = self.get_joint("l_middle")
        else:
            elbow = self.get_joint("r_elbow")
            wrist = self.get_joint("r_wrist")
            middle = self.get_joint("r_middle")
        
        # 手腕弯曲角度 (伸展角度)
        extension_angle = 180 - angle_at_joint(elbow, wrist, middle) #0为手腕伸直
        
        # 计算桡偏/尺偏 (在水平面的偏移)
        forearm = wrist - elbow
        hand = middle - wrist
        
        # 投影到水平面
        forearm_h = np.array([forearm[0], forearm[2]])
        hand_h = np.array([hand[0], hand[2]])
        
        if np.linalg.norm(forearm_h) > 0.01 and np.linalg.norm(hand_h) > 0.01:
            deviation = angle_between_vectors(
                np.append(forearm_h, 0),
                np.append(hand_h, 0)
            )
        else:
            deviation = 0
        
        return {
            "extension": extension_angle,
            "deviation": deviation
        }
    
    def get_wrist_heights(self) -> dict:
        """获取左右手腕高度"""
        l_wrist = self.get_joint("l_wrist")
        r_wrist = self.get_joint("r_wrist")
        
        return {
            "left": l_wrist[1],
            "right": r_wrist[1],
            "diff": abs(l_wrist[1] - r_wrist[1])
        }
    
    # ============================================
    # 阶段判断
    # ============================================
    
    def determine_phase(self, prev_knee_angle: float = None) -> SquatPhase:
        """
        根据膝关节角度判断当前深蹲阶段
        
        Args:
            prev_knee_angle: 前一帧的膝关节角度(用于判断运动方向)
        """
        knee_angle = self.get_knee_angle()
        
        if knee_angle >= self.thresholds["phase_standing_knee_min"]:
            return SquatPhase.STANDING
        elif knee_angle <= self.thresholds["phase_bottom_knee_max"]:
            return SquatPhase.BOTTOM
        else:
            # 中间阶段,需要判断是下蹲还是上升
            if prev_knee_angle is not None:
                if knee_angle < prev_knee_angle:
                    return SquatPhase.DESCENDING
                else:
                    return SquatPhase.ASCENDING
            return SquatPhase.DESCENDING  # 默认假设下蹲
    
    # ============================================
    # 错误检测函数
    # ============================================
    
    def check_waist_errors(self, phase: SquatPhase, prev_spine_curvature: dict = None) -> List[ErrorReport]:
        """检测腰部错误"""
        errors = []
        
        torso_lean = self.get_torso_lean_angle()
        spine_curvature = self.get_spine_curvature()
        pelvis_tilt = self.get_pelvis_tilt()
        
        # 1. 过度前倾检测 (站立位/各阶段通用)
        if torso_lean > self.thresholds["torso_forward_lean_max"]:
            errors.append(ErrorReport(
                phase=phase,
                body_part="腰部",
                error_type="过度前倾",
                severity="high" if torso_lean > 50 else "medium",
                value=torso_lean,
                threshold=self.thresholds["torso_forward_lean_max"],
                description=f"躯干前倾角度{torso_lean:.1f}°超过阈值{self.thresholds['torso_forward_lean_max']}°"
            ))
        
        # 2. 塌腰/折腰检测 (下蹲阶段)
        if phase == SquatPhase.DESCENDING and prev_spine_curvature:
            lower_change = abs(spine_curvature["lower"] - prev_spine_curvature["lower"])
            if lower_change > self.thresholds["spine_flexion_change_max"]:
                errors.append(ErrorReport(
                    phase=phase,
                    body_part="腰部",
                    error_type="提前折腰/塌腰",
                    severity="medium",
                    value=lower_change,
                    threshold=self.thresholds["spine_flexion_change_max"],
                    description=f"下腰椎弯曲变化{lower_change:.1f}°过大,可能存在塌腰"
                ))
        
        # 3. Butt Wink检测 (底部位)
        if phase == SquatPhase.BOTTOM:
            if abs(pelvis_tilt) > self.thresholds["butt_wink_threshold"]:
                errors.append(ErrorReport(
                    phase=phase,
                    body_part="腰部",
                    error_type="屁股眨眼(Butt Wink)",
                    severity="medium",
                    value=pelvis_tilt,
                    threshold=self.thresholds["butt_wink_threshold"],
                    description=f"骨盆后倾角度{abs(pelvis_tilt):.1f}°过大"
                ))
        
        # 4. 腰部塌陷检测 (上升阶段)
        if phase == SquatPhase.ASCENDING and prev_spine_curvature:
            if spine_curvature["lower"] < prev_spine_curvature["lower"] - 10:
                errors.append(ErrorReport(
                    phase=phase,
                    body_part="腰部",
                    error_type="腰部塌陷",
                    severity="high",
                    value=spine_curvature["lower"],
                    threshold=prev_spine_curvature["lower"] - 10,
                    description="上升过程中腰椎弯曲加剧,腰部塌陷"
                ))
        
        # 5. 腰部过伸检测 (还原站立)
        if phase in [SquatPhase.RETURNING, SquatPhase.STANDING]:
            # 检查是否过度后仰
            if torso_lean < -self.thresholds["torso_hyperextension_max"]:
                errors.append(ErrorReport(
                    phase=phase,
                    body_part="腰部",
                    error_type="腰部过伸",
                    severity="medium",
                    value=abs(torso_lean),
                    threshold=self.thresholds["torso_hyperextension_max"],
                    description=f"躯干后仰{abs(torso_lean):.1f}°,腰部过伸"
                ))
        
        return errors
    
    def check_hip_errors(self, phase: SquatPhase, 
                         prev_hip_angle: float = None,
                         prev_knee_angle: float = None) -> List[ErrorReport]:
        """检测髋部错误"""
        errors = []
        
        hip_symmetry = self.get_hip_symmetry()
        hip_position = self.get_hip_position_relative_to_feet()
        hip_angle = self.get_hip_angle()
        knee_angle = self.get_knee_angle()
        
        # 1. 髋不对称检测 (站立位/各阶段)
        if hip_symmetry["height_diff"] > self.thresholds["hip_asymmetry_max"]:
            errors.append(ErrorReport(
                phase=phase,
                body_part="髋部",
                error_type="髋不对称",
                severity="medium",
                value=hip_symmetry["height_diff"],
                threshold=self.thresholds["hip_asymmetry_max"],
                description=f"左右髋高度差{hip_symmetry['height_diff']:.3f}m"
            ))
        
        # 2. 髋位后移过多检测 (下蹲阶段)
        if phase == SquatPhase.DESCENDING:
            squat_depth = abs(hip_position["height_diff"])
            if squat_depth > 0.01:  # 避免除零
                backward_ratio = abs(hip_position["backward_shift"]) / squat_depth
                if backward_ratio > self.thresholds["hip_backward_ratio_max"]:
                    errors.append(ErrorReport(
                        phase=phase,
                        body_part="髋部",
                        error_type="髋位后移过多",
                        severity="medium",
                        value=backward_ratio,
                        threshold=self.thresholds["hip_backward_ratio_max"],
                        description=f"髋部后移与下蹲深度比例{backward_ratio:.2f}过大"
                    ))
        
        # 3. 髋偏移检测 (底部位)
        if phase == SquatPhase.BOTTOM:
            if abs(hip_position["lateral_shift"]) > self.thresholds["hip_shift_max"]:
                errors.append(ErrorReport(
                    phase=phase,
                    body_part="髋部",
                    error_type="髋偏移(Hip Shift)",
                    severity="medium",
                    value=abs(hip_position["lateral_shift"]),
                    threshold=self.thresholds["hip_shift_max"],
                    description=f"髋部水平偏移{abs(hip_position['lateral_shift']):.3f}m"
                ))
        
        # 4. Good Morning检测 (上升阶段)
        if phase == SquatPhase.ASCENDING and prev_hip_angle and prev_knee_angle:
            hip_change = hip_angle - prev_hip_angle  # 髋角度变化
            knee_change = knee_angle - prev_knee_angle  # 膝角度变化
            
            # Good Morning: 髋先起 = 髋角度增大而膝角度几乎不变
            if hip_change > self.thresholds["good_morning_angle_diff"] and knee_change < 5:
                errors.append(ErrorReport(
                    phase=phase,
                    body_part="髋部",
                    error_type="髋先起(Good Morning)",
                    severity="high",
                    value=hip_change - knee_change,
                    threshold=self.thresholds["good_morning_angle_diff"],
                    description=f"髋角度变化{hip_change:.1f}°远大于膝角度变化{knee_change:.1f}°"
                ))
        
        # 5. 臀夹/髋伸过度检测 (还原站立)
        if phase == SquatPhase.RETURNING:
            if hip_angle > 190:  # 髋过伸
                errors.append(ErrorReport(
                    phase=phase,
                    body_part="髋部",
                    error_type="臀夹/髋伸过度",
                    severity="low",
                    value=hip_angle,
                    threshold=190,
                    description=f"髋关节过伸至{hip_angle:.1f}°"
                ))
        
        return errors
    
    def check_knee_errors(self, phase: SquatPhase, 
                          prev_knee_valgus: dict = None) -> List[ErrorReport]:
        """检测膝部错误"""
        errors = []
        
        l_valgus = self.get_knee_valgus_angle("left")
        r_valgus = self.get_knee_valgus_angle("right")
        l_forward = self.get_knee_forward_position("left")
        r_forward = self.get_knee_forward_position("right")
        knee_angle = self.get_knee_angle()
        
        # 1. 膝内扣检测 (各阶段)
        for side, valgus in [("左", l_valgus), ("右", r_valgus)]:
            if valgus > self.thresholds["knee_valgus_angle_max"]:
                errors.append(ErrorReport(
                    phase=phase,
                    body_part="膝部",
                    error_type=f"{side}膝内扣",
                    severity="high" if valgus > 15 else "medium",
                    value=valgus,
                    threshold=self.thresholds["knee_valgus_angle_max"],
                    description=f"{side}膝内扣角度{valgus:.1f}°"
                ))
        
        # 2. 膝盖摇晃检测 (下蹲阶段)
        if phase == SquatPhase.DESCENDING and prev_knee_valgus:
            l_wobble = abs(l_valgus - prev_knee_valgus.get("left", l_valgus))
            r_wobble = abs(r_valgus - prev_knee_valgus.get("right", r_valgus))
            
            if l_wobble > self.thresholds["knee_wobble_threshold"]:
                errors.append(ErrorReport(
                    phase=phase,
                    body_part="膝部",
                    error_type="左膝摇晃",
                    severity="medium",
                    value=l_wobble,
                    threshold=self.thresholds["knee_wobble_threshold"],
                    description=f"左膝内外摇晃幅度{l_wobble:.1f}°"
                ))
            if r_wobble > self.thresholds["knee_wobble_threshold"]:
                errors.append(ErrorReport(
                    phase=phase,
                    body_part="膝部",
                    error_type="右膝摇晃",
                    severity="medium",
                    value=r_wobble,
                    threshold=self.thresholds["knee_wobble_threshold"],
                    description=f"右膝内外摇晃幅度{r_wobble:.1f}°"
                ))
        
        # 3. 膝超前移检测 (底部位)
        if phase == SquatPhase.BOTTOM:
            avg_forward = (l_forward + r_forward) / 2
            if avg_forward > self.thresholds["knee_forward_max"]:
                errors.append(ErrorReport(
                    phase=phase,
                    body_part="膝部",
                    error_type="膝超前移",
                    severity="medium",
                    value=avg_forward,
                    threshold=self.thresholds["knee_forward_max"],
                    description=f"膝盖超过脚尖{avg_forward:.3f}m"
                ))
        
        # 4. 膝超伸检测 (还原站立)
        if phase in [SquatPhase.RETURNING, SquatPhase.STANDING]:
            if knee_angle > 180 + self.thresholds["knee_hyperextension_max"]:
                errors.append(ErrorReport(
                    phase=phase,
                    body_part="膝部",
                    error_type="膝超伸",
                    severity="medium",
                    value=knee_angle - 180,
                    threshold=self.thresholds["knee_hyperextension_max"],
                    description=f"膝关节过伸{knee_angle - 180:.1f}°"
                ))
        
        return errors
    
    def check_wrist_errors(self, phase: SquatPhase,
                           prev_wrist_angle: dict = None) -> List[ErrorReport]:
        """检测腕掌错误"""
        errors = []
        
        l_wrist = self.get_wrist_angle("left")
        r_wrist = self.get_wrist_angle("right")
        wrist_heights = self.get_wrist_heights()
        
        # 1. 左右高度不一致检测 (各阶段)
        if wrist_heights["diff"] > self.thresholds["wrist_height_diff_max"]:
            errors.append(ErrorReport(
                phase=phase,
                body_part="腕掌",
                error_type="左右手腕高度不一致",
                severity="low",
                value=wrist_heights["diff"],
                threshold=self.thresholds["wrist_height_diff_max"],
                description=f"左右手腕高度差{wrist_heights['diff']:.3f}m"
            ))
        
        # 2. 手腕过度伸展检测 (站立位)
        if phase == SquatPhase.STANDING:
            for side, wrist in [("左", l_wrist), ("右", r_wrist)]:
                if wrist["extension"] > self.thresholds["wrist_extension_max"]:
                    errors.append(ErrorReport(
                        phase=phase,
                        body_part="腕掌",
                        error_type=f"{side}手腕过度伸展",
                        severity="medium",
                        value=wrist["extension"],
                        threshold=self.thresholds["wrist_extension_max"],
                        description=f"{side}手腕伸展角度{wrist['extension']:.1f}°"
                    ))
        
        # 3. 桡偏/尺偏检测 (下蹲阶段)
        if phase == SquatPhase.DESCENDING:
            for side, wrist in [("左", l_wrist), ("右", r_wrist)]:
                if wrist["deviation"] > self.thresholds["wrist_deviation_max"]:
                    errors.append(ErrorReport(
                        phase=phase,
                        body_part="腕掌",
                        error_type=f"{side}手腕桡偏/尺偏",
                        severity="low",
                        value=wrist["deviation"],
                        threshold=self.thresholds["wrist_deviation_max"],
                        description=f"{side}手腕偏离中立位{wrist['deviation']:.1f}°"
                    ))
        
        # 4. 手腕角度不稳检测 (下蹲阶段)
        if phase == SquatPhase.DESCENDING and prev_wrist_angle:
            l_change = abs(l_wrist["extension"] - prev_wrist_angle.get("left", {}).get("extension", l_wrist["extension"]))
            r_change = abs(r_wrist["extension"] - prev_wrist_angle.get("right", {}).get("extension", r_wrist["extension"]))
            
            if l_change > self.thresholds["wrist_angle_variance_max"]:
                errors.append(ErrorReport(
                    phase=phase,
                    body_part="腕掌",
                    error_type="左手腕角度不稳",
                    severity="low",
                    value=l_change,
                    threshold=self.thresholds["wrist_angle_variance_max"],
                    description=f"左手腕角度变化{l_change:.1f}°"
                ))
        
        # 5. 底部位手腕被迫折弯检测
        if phase == SquatPhase.BOTTOM:
            for side, wrist in [("左", l_wrist), ("右", r_wrist)]:
                if wrist["extension"] > self.thresholds["wrist_extension_max"] + 10:
                    errors.append(ErrorReport(
                        phase=phase,
                        body_part="腕掌",
                        error_type=f"{side}手腕被迫折弯",
                        severity="medium",
                        value=wrist["extension"],
                        threshold=self.thresholds["wrist_extension_max"] + 10,
                        description=f"底部位{side}手腕过度弯曲{wrist['extension']:.1f}°,杠铃可能偏向掌根或掌指区"
                    ))
        
        return errors
    
    def analyze_frame(self, phase: SquatPhase = None, 
                      prev_data: dict = None) -> dict:
        """
        分析单帧数据
        
        Args:
            phase: 强制指定阶段,如果为None则自动判断
            prev_data: 前一帧的数据,用于时序分析
        
        Returns:
            包含阶段、测量值和错误列表的字典
        """
        prev_knee_angle = prev_data.get("knee_angle") if prev_data else None
        
        if phase is None:
            phase = self.determine_phase(prev_knee_angle)
        
        # 收集当前帧测量值
        measurements = {
            "knee_angle": self.get_knee_angle(),
            "hip_angle": self.get_hip_angle(),
            "torso_lean": self.get_torso_lean_angle(),
            "spine_curvature": self.get_spine_curvature(),
            "pelvis_tilt": self.get_pelvis_tilt(),
            "knee_valgus": {
                "left": self.get_knee_valgus_angle("left"),
                "right": self.get_knee_valgus_angle("right")
            },
            "wrist_angle": {
                "left": self.get_wrist_angle("left"),
                "right": self.get_wrist_angle("right")
            }
        }
        
        # 检测各部位错误
        errors = []
        errors.extend(self.check_waist_errors(
            phase, 
            prev_data.get("spine_curvature") if prev_data else None
        ))
        errors.extend(self.check_hip_errors(
            phase,
            prev_data.get("hip_angle") if prev_data else None,
            prev_knee_angle
        ))
        errors.extend(self.check_knee_errors(
            phase,
            prev_data.get("knee_valgus") if prev_data else None
        ))
        errors.extend(self.check_wrist_errors(
            phase,
            prev_data.get("wrist_angle") if prev_data else None
        ))
        
        return {
            "phase": phase,
            "measurements": measurements,
            "errors": errors
        }
    
    def analyze_video(self, json_path: str, person_idx: int = 0, verbose: bool = True) -> dict:
        """
        分析整个视频序列
        
        Args:
            json_path: 包含多帧数据的JSON文件路径 (需要verbose格式,包含global_rotation)
            person_idx: 人物索引
            verbose: 是否输出调试信息
        
        Returns:
            完整分析报告
        """
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        results = data["results"]
        frame_analyses = []
        prev_data = None
        
        if verbose:
            print(f"[SquatAnalyzer] 加载 {len(results)} 帧数据")
            print(f"[SquatAnalyzer] 坐标校准: {'启用' if self.calibrate_coords else '禁用'}")
        
        for frame_idx, frame in enumerate(results):
            if person_idx < len(frame["persons"]):
                person = frame["persons"][person_idx]
                
                # 使用load_frame_data进行坐标校准
                self.load_frame_data(person)
                
                analysis = self.analyze_frame(prev_data=prev_data)
                analysis["frame_idx"] = frame_idx
                analysis["image_name"] = frame.get("image_name", f"frame_{frame_idx}")
                
                # 记录校准信息
                if self.global_rotation is not None:
                    analysis["global_rotation_deg"] = np.degrees(self.global_rotation).tolist()
                
                frame_analyses.append(analysis)
                prev_data = analysis["measurements"]
                
                if verbose and frame_idx % 10 == 0:
                    print(f"  处理帧 {frame_idx}/{len(results)}")
        
        # 汇总错误统计
        error_summary = self._summarize_errors(frame_analyses)
        
        if verbose:
            print(f"[SquatAnalyzer] 分析完成, 检测到 {sum(error_summary['error_counts'].values())} 个错误")
        
        return {
            "total_frames": len(frame_analyses),
            "frame_analyses": frame_analyses,
            "error_summary": error_summary,
            "calibration_enabled": self.calibrate_coords
        }
    
    def _summarize_errors(self, frame_analyses: List[dict]) -> dict:
        """汇总错误统计"""
        error_counts = {}
        error_frames = {}
        
        for analysis in frame_analyses:
            for error in analysis["errors"]:
                key = f"{error.body_part}_{error.error_type}"
                if key not in error_counts:
                    error_counts[key] = 0
                    error_frames[key] = []
                error_counts[key] += 1
                error_frames[key].append(analysis["frame_idx"])
        
        return {
            "error_counts": error_counts,
            "error_frames": error_frames,
            "most_common": sorted(error_counts.items(), key=lambda x: -x[1])[:5]
        }


def generate_report(analysis_result: dict, output_path: str = None) -> str:
    """生成可读性报告"""
    lines = []
    lines.append("=" * 60)
    lines.append("深蹲动作分析报告")
    lines.append("=" * 60)
    lines.append(f"\n总帧数: {analysis_result['total_frames']}")
    
    lines.append("\n" + "-" * 40)
    lines.append("错误汇总")
    lines.append("-" * 40)
    
    for error_type, count in analysis_result["error_summary"]["most_common"]:
        frames = analysis_result["error_summary"]["error_frames"][error_type]
        lines.append(f"  {error_type}: {count}次 (帧: {frames[:5]}{'...' if len(frames) > 5 else ''})")
    
    lines.append("\n" + "-" * 40)
    lines.append("各帧详细分析")
    lines.append("-" * 40)
    
    for frame in analysis_result["frame_analyses"]:
        if frame["errors"]:
            lines.append(f"\n帧 {frame['frame_idx']} [{frame['phase'].value}]:")
            for error in frame["errors"]:
                lines.append(f"  [{error.severity.upper()}] {error.body_part} - {error.error_type}")
                lines.append(f"    {error.description}")
    
    report = "\n".join(lines)
    
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"报告已保存至: {output_path}")
    
    return report


# ============================================
# 坐标校准调试工具
# ============================================

def debug_calibration(json_path: str, image_idx: int = 0, person_idx: int = 0):
    """
    调试坐标校准效果,对比校准前后的关键测量值
    
    这个函数帮助你理解:
    1. global_rotation如何影响坐标
    2. 校准前后躯干角度等测量值的差异
    3. 判断是否需要启用坐标校准
    """
    print("=" * 60)
    print("坐标校准调试")
    print("=" * 60)
    
    # 不校准
    analyzer_raw = SquatAnalyzer(calibrate_coords=False)
    analyzer_raw.load_frame(json_path, image_idx, person_idx)
    
    # 校准
    analyzer_cal = SquatAnalyzer(calibrate_coords=True)
    person = analyzer_cal.load_frame(json_path, image_idx, person_idx)
    
    print(f"\n[global_rotation] ZYX Euler角 (度):")
    if analyzer_cal.global_rotation is not None:
        euler_deg = np.degrees(analyzer_cal.global_rotation)
        print(f"  Z轴旋转: {euler_deg[0]:.2f}°")
        print(f"  Y轴旋转: {euler_deg[1]:.2f}°")
        print(f"  X轴旋转: {euler_deg[2]:.2f}°")
    else:
        print("  [未找到global_rotation]")
    
    print(f"\n[关键测量值对比]")
    print(f"{'测量项':<20} {'未校准':>12} {'校准后':>12} {'差值':>12}")
    print("-" * 60)
    
    # 躯干前倾
    raw_torso = analyzer_raw.get_torso_lean_angle()
    cal_torso = analyzer_cal.get_torso_lean_angle()
    print(f"{'躯干前倾角度':<20} {raw_torso:>10.2f}° {cal_torso:>10.2f}° {cal_torso-raw_torso:>10.2f}°")
    
    # 膝关节角度 (应该不变,因为是相对角度)
    raw_knee = analyzer_raw.get_knee_angle()
    cal_knee = analyzer_cal.get_knee_angle()
    print(f"{'膝关节角度':<20} {raw_knee:>10.2f}° {cal_knee:>10.2f}° {cal_knee-raw_knee:>10.2f}°")
    
    # 髋关节角度 (应该不变,因为是相对角度)
    raw_hip = analyzer_raw.get_hip_angle()
    cal_hip = analyzer_cal.get_hip_angle()
    print(f"{'髋关节角度':<20} {raw_hip:>10.2f}° {cal_hip:>10.2f}° {cal_hip-raw_hip:>10.2f}°")
    
    # 骨盆倾斜
    raw_pelvis = analyzer_raw.get_pelvis_tilt()
    cal_pelvis = analyzer_cal.get_pelvis_tilt()
    print(f"{'骨盆倾斜角度':<20} {raw_pelvis:>10.2f}° {cal_pelvis:>10.2f}° {cal_pelvis-raw_pelvis:>10.2f}°")
    
    # spine3位置 (Y坐标)
    raw_spine3_y = analyzer_raw.get_joint("spine3")[1]
    cal_spine3_y = analyzer_cal.get_joint("spine3")[1]
    print(f"{'spine3高度(Y)':<20} {raw_spine3_y:>10.4f}m {cal_spine3_y:>10.4f}m {cal_spine3_y-raw_spine3_y:>10.4f}m")
    
    print("\n[结论]")
    if analyzer_cal.global_rotation is not None:
        max_rot = np.max(np.abs(np.degrees(analyzer_cal.global_rotation)))
        if max_rot > 5:
            print(f"  ⚠️ global_rotation较大 (最大{max_rot:.1f}°), 建议启用坐标校准")
            print(f"  躯干前倾角度差异: {abs(cal_torso - raw_torso):.1f}°")
        else:
            print(f"  ✓ global_rotation较小 (最大{max_rot:.1f}°), 校准影响不大")
    
    return {
        "global_rotation_deg": np.degrees(analyzer_cal.global_rotation).tolist() if analyzer_cal.global_rotation is not None else None,
        "raw": {
            "torso_lean": raw_torso,
            "knee_angle": raw_knee,
            "hip_angle": raw_hip,
            "pelvis_tilt": raw_pelvis,
        },
        "calibrated": {
            "torso_lean": cal_torso,
            "knee_angle": cal_knee,
            "hip_angle": cal_hip,
            "pelvis_tilt": cal_pelvis,
        }
    }


# ============================================
# 命令行入口
# ============================================

if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(
        description="深蹲动作分析工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 分析单帧/多帧
  python squat_analysis.py output_coordinates/verbose/test_2.json
  
  # 保存报告
  python squat_analysis.py output_coordinates/verbose/all_coordinates.json -o report.txt
  
  # 调试坐标校准
  python squat_analysis.py output_coordinates/verbose/test_2.json --debug-calibration
  
  # 禁用坐标校准 (仅用于测试)
  python squat_analysis.py output_coordinates/verbose/test_2.json --no-calibration
        """
    )
    parser.add_argument("json_path", help="包含关节坐标的JSON文件路径 (需要verbose格式)")
    parser.add_argument("-o", "--output", help="输出报告路径")
    parser.add_argument("--debug-calibration", action="store_true", 
                        help="调试坐标校准效果")
    parser.add_argument("--no-calibration", action="store_true",
                        help="禁用坐标校准 (使用原始body_world坐标)")
    
    args = parser.parse_args()
    
    json_path = args.json_path
    
    print(f"Loading: {json_path}")
    
    # 调试模式
    if args.debug_calibration:
        debug_calibration(json_path)
        sys.exit(0)
    
    # 创建分析器
    analyzer = SquatAnalyzer(calibrate_coords=not args.no_calibration)
    
    # 检测是单帧还是多帧
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # 判断JSON格式
    if "results" in data:
        num_frames = len(data["results"])
    elif "persons" in data:
        num_frames = 1  # 单图像格式
    else:
        print("Error: Unsupported JSON format")
        sys.exit(1)
    
    if num_frames == 1:
        # 单帧分析
        analyzer.load_frame(json_path)
        result = analyzer.analyze_frame()
        
        print(f"\n{'='*40}")
        print(f"单帧分析结果")
        print(f"{'='*40}")
        print(f"阶段: {result['phase'].value}")
        print(f"膝关节角度: {result['measurements']['knee_angle']:.1f}°")
        print(f"髋关节角度: {result['measurements']['hip_angle']:.1f}°")
        print(f"躯干前倾: {result['measurements']['torso_lean']:.1f}°")
        
        if analyzer.global_rotation is not None:
            print(f"global_rotation (deg): {np.degrees(analyzer.global_rotation).round(2)}")
        
        if result['errors']:
            print(f"\n检测到 {len(result['errors'])} 个问题:")
            for error in result['errors']:
                print(f"  [{error.severity.upper()}] {error.body_part} - {error.error_type}")
                print(f"    {error.description}")
        else:
            print("\n✓ 未检测到明显问题")
    else:
        # 多帧分析
        result = analyzer.analyze_video(json_path)
        report = generate_report(result, args.output)
        print(report)
