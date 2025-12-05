# Copyright (c) Meta Platforms, Inc. and affiliates.
# 数据导出脚本 - 导出 SAM-3D-Body 的坐标数据用于动作跟踪
import argparse
import cv2
import json
import os
from glob import glob
from track_exercise_subject import SubjectTracker
import torch

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml", ".sl"],
    pythonpath=True,
    dotenv=True,
)

import numpy as np
import torch
from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from sam_3d_body.metadata.mhr70 import mhr_names
from tqdm import tqdm


# MHR70 关节点名称列表（70个关节点）
JOINT_NAMES = mhr_names

# Load rig model joint names
mhr_model_path = 'checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt'
mhr_model = torch.jit.load(mhr_model_path, map_location='cpu')
JOINT_NAMES_127 = mhr_model.get_joint_names()

def numpy_to_list(obj):
    """递归将 numpy 数组转换为 Python 列表，以便 JSON 序列化"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: numpy_to_list(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [numpy_to_list(item) for item in obj]
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    else:
        return obj


def export_person_data(person_output, person_id):
    """
    将单人输出转换为可序列化的字典格式
    
    Args:
        person_output: SAM3DBodyEstimator 输出的单人数据
        person_id: 人物索引
    
    Returns:
        dict: 包含所有坐标数据的字典
    """
    data = {
        "person_id": person_id,
        "bbox": numpy_to_list(person_output["bbox"]),
        "focal_length": numpy_to_list(person_output["focal_length"]),
        
        # 关节点坐标 - 用于动作跟踪的核心数据
        "keypoints_2d": numpy_to_list(person_output["pred_keypoints_2d"]),
        "keypoints_3d": numpy_to_list(person_output["pred_keypoints_3d"]),
        "joint_names": JOINT_NAMES,
        
        # 3D 网格顶点（可选，数据量大）
        "vertices_3d": numpy_to_list(person_output["pred_vertices"]),
        
        # 相机参数
        "camera_translation": numpy_to_list(person_output["pred_cam_t"]),
        
        # 姿态参数
        "global_rotation": numpy_to_list(person_output["global_rot"]),
        "body_pose_params": numpy_to_list(person_output["body_pose_params"]),
        "hand_pose_params": numpy_to_list(person_output["hand_pose_params"]),
        "shape_params": numpy_to_list(person_output["shape_params"]),
        "scale_params": numpy_to_list(person_output["scale_params"]),
        "expression_params": numpy_to_list(person_output["expr_params"]),
        
        # 关节坐标和旋转
        "rig_joint_names": JOINT_NAMES_127,
        "joint_coordinates": numpy_to_list(person_output["pred_joint_coords"]),
        "joint_global_rotations": numpy_to_list(person_output["pred_global_rots"]),
    }
    
    # 添加手部边界框（如果存在）
    if "lhand_bbox" in person_output:
        data["left_hand_bbox"] = numpy_to_list(person_output["lhand_bbox"])
    if "rhand_bbox" in person_output:
        data["right_hand_bbox"] = numpy_to_list(person_output["rhand_bbox"])
    
    return data


def export_keypoints_only(person_output, person_id):
    """
    导出精简版数据（仅关节点坐标），适用于动作跟踪
    
    Args:
        person_output: SAM3DBodyEstimator 输出的单人数据
        person_id: 人物索引
    
    Returns:
        dict: 仅包含关键坐标数据的字典
    """
    return {
        "person_id": person_id,
        "bbox": numpy_to_list(person_output["bbox"]),
        "keypoints_2d": numpy_to_list(person_output["pred_keypoints_2d"]),
        "keypoints_3d": numpy_to_list(person_output["pred_keypoints_3d"]),
        "joint_names": JOINT_NAMES,

        # 关节坐标和旋转
        "rig_joint_names": JOINT_NAMES_127,
        "joint_coordinates": numpy_to_list(person_output["pred_joint_coords"]),
        "joint_global_rotations": numpy_to_list(person_output["pred_global_rots"]),
        
        "camera_translation": numpy_to_list(person_output["pred_cam_t"]),
    }


def main(args):
    # 设置输出文件夹
    if args.output_folder == "":
        output_folder = os.path.join("./output_coordinates", os.path.basename(args.image_folder))
    else:
        output_folder = args.output_folder
    os.makedirs(output_folder, exist_ok=True)

    # 使用命令行参数或环境变量
    mhr_path = args.mhr_path or os.environ.get("SAM3D_MHR_PATH", "")
    detector_path = args.detector_path or os.environ.get("SAM3D_DETECTOR_PATH", "")
    segmentor_path = args.segmentor_path or os.environ.get("SAM3D_SEGMENTOR_PATH", "")
    fov_path = args.fov_path or os.environ.get("SAM3D_FOV_PATH", "")

    # 初始化 sam-3d-body 模型
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"使用设备: {device}")
    
    model, model_cfg = load_sam_3d_body(
        args.checkpoint_path, device=device, mhr_path=mhr_path
    )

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

    # 初始化主体跟踪器（当 --subject_only 时使用）
    tracker = None
    if args.subject_only:
        tracker = SubjectTracker(
            selection_strategy="largest",  # 选择最大边界框的人（通常是最靠近摄像头的）
            iou_threshold=0.3,
            fallback_on_loss=True,
        )
        print("已启用主体筛选模式：仅导出主要人物的坐标数据")

    # 获取图片列表
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.gif", "*.bmp", "*.tiff", "*.webp"]
    images_list = sorted([
        image
        for ext in image_extensions
        for image in glob(os.path.join(args.image_folder, ext))
    ])

    print(f"找到 {len(images_list)} 张图片待处理")
    
    # 用于存储所有图片的汇总数据
    all_results = []

    for image_path in tqdm(images_list, desc="处理图片"):
        image_name = os.path.basename(image_path)
        
        image = cv2.imread(image_path)
        image_width, image_height = image.shape[:2]

        # 运行模型推理
        outputs = estimator.process_one_image(
            image_path,
            bbox_thr=args.bbox_thresh,
            use_mask=args.use_mask,
        )

        # 根据 --subject_only 决定处理哪些人物
        if args.subject_only and tracker:
            # 仅选择主要人物
            selected_person = tracker.select_subject(outputs, image_width, image_height)
            persons_to_process = [selected_person] if selected_person else []
        else:
            # 处理所有检测到的人物
            persons_to_process = outputs

        # 构建单张图片的输出数据
        image_result = {
            "image_name": image_name,
            "image_path": image_path,
            "num_persons": len(persons_to_process),
            "persons": []
        }

        # 处理每个需要导出的人物
        for person_id, person_output in enumerate(persons_to_process):
            if args.keypoints_only:
                person_data = export_keypoints_only(person_output, person_id)
            else:
                person_data = export_person_data(person_output, person_id)
            image_result["persons"].append(person_data)

        all_results.append(image_result)


        # 为每张图片单独保存 JSON 文件
        if args.save_individual:
            output_path = os.path.join(output_folder, f"{os.path.splitext(image_name)[0]}.json")
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(image_result, f, indent=2, ensure_ascii=False)

    # 保存汇总 JSON 文件
    summary_path = os.path.join(output_folder, "all_coordinates.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump({
            "total_images": len(all_results),
            "joint_names_reference": JOINT_NAMES,
            "results": all_results
        }, f, indent=2, ensure_ascii=False)

    print(f"\n导出完成!")
    print(f"汇总文件: {summary_path}")
    if args.save_individual:
        print(f"单独文件保存在: {output_folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SAM 3D Body 坐标数据导出工具 - 用于动作跟踪",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 基本用法 - 导出所有坐标数据
  python export_coordinates.py --image_folder ./images --checkpoint_path ./checkpoints/model.ckpt

  # 仅导出关节点坐标（精简版，适用于动作跟踪）
  python export_coordinates.py --image_folder ./images --checkpoint_path ./checkpoints/model.ckpt --keypoints_only

  # 仅导出主要人物的坐标（多人场景中只关注主体）
  python export_coordinates.py --image_folder ./images --checkpoint_path ./checkpoints/model.ckpt --subject_only

  # 组合使用：仅导出主要人物的关节点坐标
  python export_coordinates.py --image_folder ./images --checkpoint_path ./checkpoints/model.ckpt --subject_only --keypoints_only

  # 为每张图片单独保存 JSON 文件
  python export_coordinates.py --image_folder .\images --checkpoint_path checkpoints\sam-3d-body-dinov3\model.ckpt --mhr_path .\checkpoints\sam-3d-body-dinov3\assets\mhr_model.pt --fov_name none --save_individual

环境变量:
  SAM3D_MHR_PATH: MHR asset 路径
  SAM3D_DETECTOR_PATH: 人体检测模型路径
  SAM3D_SEGMENTOR_PATH: 人体分割模型路径
  SAM3D_FOV_PATH: FOV 估计模型路径

输出说明:
  - keypoints_2d: 70个2D关节点坐标 [x, y]，单位为像素
  - keypoints_3d: 70个3D关节点坐标 [x, y, z]，单位为米
  - joint_names: 关节点名称列表，与坐标索引一一对应
  - camera_translation: 相机平移向量 [tx, ty, tz]
        """,
    )
    parser.add_argument(
        "--subject_only",
        action="store_true",
        default=False,
        help="仅导出主要人物的坐标数据（自动选择最大边界框的人，适用于多人场景中只关注主体的情况）",
    )
    parser.add_argument(
        "--image_folder",
        required=True,
        type=str,
        help="输入图片文件夹路径",
    )
    parser.add_argument(
        "--output_folder",
        default="",
        type=str,
        help="输出文件夹路径（默认: ./output_coordinates/<image_folder_name>）",
    )
    parser.add_argument(
        "--checkpoint_path",
        required=True,
        type=str,
        help="SAM 3D Body 模型检查点路径",
    )
    parser.add_argument(
        "--detector_name",
        default="vitdet",
        type=str,
        help="人体检测模型名称（默认: vitdet）",
    )
    parser.add_argument(
        "--segmentor_name",
        default="sam2",
        type=str,
        help="人体分割模型名称（默认: sam2）",
    )
    parser.add_argument(
        "--fov_name",
        default="moge2",
        type=str,
        help="FOV 估计模型名称（默认: moge2）",
    )
    parser.add_argument(
        "--detector_path",
        default="",
        type=str,
        help="人体检测模型文件夹路径（或设置 SAM3D_DETECTOR_PATH 环境变量）",
    )
    parser.add_argument(
        "--segmentor_path",
        default="",
        type=str,
        help="人体分割模型文件夹路径（或设置 SAM3D_SEGMENTOR_PATH 环境变量）",
    )
    parser.add_argument(
        "--fov_path",
        default="",
        type=str,
        help="FOV 估计模型文件夹路径（或设置 SAM3D_FOV_PATH 环境变量）",
    )
    parser.add_argument(
        "--mhr_path",
        default="",
        type=str,
        help="MoHR/assets 文件夹路径（或设置 SAM3D_MHR_PATH 环境变量）",
    )
    parser.add_argument(
        "--bbox_thresh",
        default=0.8,
        type=float,
        help="边界框检测阈值（默认: 0.8）",
    )
    parser.add_argument(
        "--use_mask",
        action="store_true",
        default=False,
        help="使用掩码条件预测",
    )
    parser.add_argument(
        "--keypoints_only",
        action="store_true",
        default=False,
        help="仅导出关节点坐标（精简版，不包含网格顶点和姿态参数）",
    )
    parser.add_argument(
        "--save_individual",
        action="store_true",
        default=False,
        help="为每张图片单独保存 JSON 文件",
    )
    
    args = parser.parse_args()
    main(args)

