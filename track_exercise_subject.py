# Copyright (c) Meta Platforms, Inc. and affiliates.
# 运动主体跟踪脚本 - 在多人场景中跟踪单一运动主体并导出坐标
import argparse
import json
import os
from glob import glob
from typing import Optional, List, Dict, Any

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
from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from sam_3d_body.metadata.mhr70 import mhr_names
from tools.vis_utils import visualize_sample_together
from tqdm import tqdm


# MHR70 关节点名称
JOINT_NAMES = mhr_names


class SubjectTracker:
    """运动主体跟踪器 - 在多人场景中跟踪单一目标"""
    
    def __init__(
        self,
        selection_strategy: str = "largest",
        iou_threshold: float = 0.3,
        fallback_on_loss: bool = True,
    ):
        """
        初始化跟踪器
        
        Args:
            selection_strategy: 主体选择策略
                - "largest": 选择最大的边界框（最靠近摄像头）
                - "center": 选择最靠近画面中心的人
                - "leftmost": 选择最左侧的人
                - "rightmost": 选择最右侧的人
            iou_threshold: IoU 跟踪阈值
            fallback_on_loss: 跟踪丢失时是否使用选择策略重新选择

        Usage of this class:
            tracker = SubjectTracker(
                selection_strategy="largest",
                iou_threshold=0.3,
                fallback_on_loss=True,
            )
            for frame in frames:
                outputs = estimator.process_one_image(
                    frame,
                    bbox_thr=args.bbox_thresh,
                    use_mask=args.use_mask,
                )
            # tracking across images
            tracked_person = tracker.track(outputs, width, height)
            # no tracking across images, just select the subject for each frame
            tracked_person = tracker.select_subject(outputs, width, height)
            if tracked_person:
                print(tracked_person)
            else:
                print("No person tracked")
        """
        self.selection_strategy = selection_strategy
        self.iou_threshold = iou_threshold
        self.fallback_on_loss = fallback_on_loss
        
        self.tracked_bbox: Optional[np.ndarray] = None
        self.track_id: int = 0
        self.frames_since_detection: int = 0
        self.max_frames_to_skip: int = 5  # 允许跳过的最大帧数
    
    def reset(self):
        """重置跟踪状态"""
        self.tracked_bbox = None
        self.track_id = 0
        self.frames_since_detection = 0
    
    @staticmethod
    def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
        """计算两个边界框的 IoU"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        return inter / (area1 + area2 - inter + 1e-6)
    
    @staticmethod
    def bbox_area(bbox: np.ndarray) -> float:
        """计算边界框面积"""
        return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    
    @staticmethod
    def bbox_center(bbox: np.ndarray) -> tuple:
        """计算边界框中心"""
        return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
    
    def select_subject(
        self,
        outputs: List[Dict],
        image_width: int,
        image_height: int,
    ) -> Optional[Dict]:
        """
        根据策略选择主体
        
        Args:
            outputs: 模型输出列表
            image_width: 图像宽度
            image_height: 图像高度
            
        Returns:
            选中的人物数据，如果没有检测到人则返回 None
        """
        if not outputs:
            return None
        
        if self.selection_strategy == "largest":
            # 选择最大的边界框
            return max(outputs, key=lambda p: self.bbox_area(p['bbox']))
        
        elif self.selection_strategy == "center":
            # 选择最靠近画面中心的人
            center_x, center_y = image_width / 2, image_height / 2
            
            def distance_to_center(person):
                px, py = self.bbox_center(person['bbox'])
                return ((px - center_x) ** 2 + (py - center_y) ** 2) ** 0.5
            
            return min(outputs, key=distance_to_center)
        
        elif self.selection_strategy == "leftmost":
            # 选择最左侧的人（按 bbox 左边缘）
            return min(outputs, key=lambda p: p['bbox'][0])
        
        elif self.selection_strategy == "rightmost":
            # 选择最右侧的人（按 bbox 右边缘）
            return max(outputs, key=lambda p: p['bbox'][2])
        
        else:
            # 默认选择第一个
            return outputs[0]
    
    def track(
        self,
        outputs: List[Dict],
        image_width: int,
        image_height: int,
    ) -> Optional[Dict]:
        """
        跟踪主体
        
        Args:
            outputs: 当前帧的模型输出列表
            image_width: 图像宽度
            image_height: 图像高度
            
        Returns:
            跟踪到的人物数据，如果跟踪失败返回 None
        """
        # 如果没有检测到任何人
        if not outputs:
            self.frames_since_detection += 1
            if self.frames_since_detection > self.max_frames_to_skip:
                self.reset()
            return None
        
        # 首帧或跟踪丢失后重新选择
        if self.tracked_bbox is None:
            selected = self.select_subject(outputs, image_width, image_height)
            if selected:
                self.tracked_bbox = selected['bbox'].copy()
                self.track_id += 1
                self.frames_since_detection = 0
            return selected
        
        # 基于 IoU 跟踪
        best_match = None
        best_iou = 0
        
        for person in outputs:
            iou = self.compute_iou(self.tracked_bbox, person['bbox'])
            if iou > best_iou:
                best_iou = iou
                best_match = person
        
        # 检查 IoU 是否满足阈值
        if best_iou >= self.iou_threshold:
            self.tracked_bbox = best_match['bbox'].copy()
            self.frames_since_detection = 0
            return best_match
        
        # IoU 不满足 - 跟踪可能丢失
        self.frames_since_detection += 1
        
        if self.fallback_on_loss and self.frames_since_detection > self.max_frames_to_skip:
            # 使用选择策略重新选择
            print(f"跟踪丢失，使用 '{self.selection_strategy}' 策略重新选择主体")
            selected = self.select_subject(outputs, image_width, image_height)
            if selected:
                self.tracked_bbox = selected['bbox'].copy()
                self.track_id += 1
                self.frames_since_detection = 0
            return selected
        
        # 短暂丢失，返回 None 但保持跟踪状态
        return None


def numpy_to_list(obj):
    """递归将 numpy 数组转换为 Python 列表"""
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


def extract_keypoints_data(person_output: Dict) -> Dict:
    """提取关节点数据（精简版）"""
    return {
        "bbox": numpy_to_list(person_output["bbox"]),
        "keypoints_2d": numpy_to_list(person_output["pred_keypoints_2d"]),
        "keypoints_3d": numpy_to_list(person_output["pred_keypoints_3d"]),
        "camera_translation": numpy_to_list(person_output["pred_cam_t"]),
        "global_rotation": numpy_to_list(person_output["global_rot"]),
        "body_pose_params": numpy_to_list(person_output["body_pose_params"]),
    }


def get_video_frames(video_path: str):
    """从视频文件读取帧"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield frame_idx, frame
        frame_idx += 1
    
    cap.release()


def get_image_frames(image_folder: str):
    """从图片文件夹读取帧"""
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp"]
    images_list = sorted([
        image
        for ext in image_extensions
        for image in glob(os.path.join(image_folder, ext))
    ])
    
    for frame_idx, image_path in enumerate(images_list):
        frame = cv2.imread(image_path)
        if frame is not None:
            yield frame_idx, frame, image_path


def main(args):
    # 设置输出文件夹
    if args.output_folder == "":
        if args.video_path:
            base_name = os.path.splitext(os.path.basename(args.video_path))[0]
        else:
            base_name = os.path.basename(args.image_folder)
        output_folder = os.path.join("./output_tracking", base_name)
    else:
        output_folder = args.output_folder
    os.makedirs(output_folder, exist_ok=True)

    # 加载模型
    mhr_path = args.mhr_path or os.environ.get("SAM3D_MHR_PATH", "")
    detector_path = args.detector_path or os.environ.get("SAM3D_DETECTOR_PATH", "")
    segmentor_path = args.segmentor_path or os.environ.get("SAM3D_SEGMENTOR_PATH", "")
    fov_path = args.fov_path or os.environ.get("SAM3D_FOV_PATH", "")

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

    # 初始化跟踪器
    tracker = SubjectTracker(
        selection_strategy=args.selection_strategy,
        iou_threshold=args.iou_threshold,
        fallback_on_loss=args.fallback_on_loss,
    )

    # 准备帧迭代器
    if args.video_path:
        print(f"处理视频: {args.video_path}")
        cap = cv2.VideoCapture(args.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        frame_iterator = get_video_frames(args.video_path)
        frame_source = "video"
    else:
        print(f"处理图片文件夹: {args.image_folder}")
        image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp"]
        images_list = sorted([
            image
            for ext in image_extensions
            for image in glob(os.path.join(args.image_folder, ext))
        ])
        total_frames = len(images_list)
        fps = args.assumed_fps
        frame_source = "images"

    print(f"总帧数: {total_frames}, 主体选择策略: {args.selection_strategy}")

    # 创建渲染图像输出文件夹
    if args.save_images:
        images_output_folder = os.path.join(output_folder, "rendered_images")
        os.makedirs(images_output_folder, exist_ok=True)
        print(f"渲染图像将保存到: {images_output_folder}")

    # 获取网格面片数据用于渲染
    faces = estimator.faces

    # 跟踪结果
    tracking_results = {
        "metadata": {
            "source": args.video_path if args.video_path else args.image_folder,
            "total_frames": total_frames,
            "fps": fps,
            "selection_strategy": args.selection_strategy,
            "iou_threshold": args.iou_threshold,
        },
        "joint_names": JOINT_NAMES,
        "frames": []
    }

    # 统计
    tracked_frames = 0
    lost_frames = 0

    # 处理帧
    if frame_source == "video":
        pbar = tqdm(total=total_frames, desc="跟踪进度")
        for frame_idx, frame in get_video_frames(args.video_path):
            # 帧采样
            if args.frame_skip > 0 and frame_idx % (args.frame_skip + 1) != 0:
                pbar.update(1)
                continue
            
            height, width = frame.shape[:2]
            
            # 运行推理
            # 注意：estimator 期望 BGR 格式（从 cv2 读取的默认格式）
            outputs = estimator.process_one_image(
                frame,
                bbox_thr=args.bbox_thresh,
                use_mask=args.use_mask,
            )
            
            # 跟踪主体
            if args.per_frame_selection:
                # 每帧独立选择，不进行跨帧跟踪
                tracked_person = tracker.select_subject(outputs, width, height)
            else:
                tracked_person = tracker.track(outputs, width, height)
            
            frame_data = {
                "frame_idx": frame_idx,
                "timestamp": frame_idx / fps if fps > 0 else 0,
                "num_detected": len(outputs),
                "tracked": tracked_person is not None,
                "track_id": tracker.track_id if not args.per_frame_selection else 0,
            }
            
            if tracked_person:
                frame_data["subject"] = extract_keypoints_data(tracked_person)
                tracked_frames += 1
                
                # 保存渲染图像（仅跟踪到的主体）
                if args.save_images:
                    # 只渲染跟踪到的主体
                    rend_img = visualize_sample_together(frame, [tracked_person], faces)
                    output_image_path = os.path.join(images_output_folder, f"frame_{frame_idx:06d}.jpg")
                    cv2.imwrite(output_image_path, rend_img.astype(np.uint8))
            else:
                frame_data["subject"] = None
                lost_frames += 1
                
                # 跟踪丢失时保存原图
                if args.save_images:
                    output_image_path = os.path.join(images_output_folder, f"frame_{frame_idx:06d}.jpg")
                    cv2.imwrite(output_image_path, frame)
            
            tracking_results["frames"].append(frame_data)
            pbar.update(1)
        
        pbar.close()
    
    else:  # 图片序列
        for frame_idx, (image_path) in enumerate(tqdm(images_list, desc="跟踪进度")):
            # 帧采样
            if args.frame_skip > 0 and frame_idx % (args.frame_skip + 1) != 0:
                continue
            
            frame = cv2.imread(image_path)
            if frame is None:
                print(f"警告: 无法读取图片 {image_path}")
                continue
            
            height, width = frame.shape[:2]
            
            # 运行推理
            outputs = estimator.process_one_image(
                image_path,
                bbox_thr=args.bbox_thresh,
                use_mask=args.use_mask,
            )
            
            # 跟踪主体
            if args.per_frame_selection:
                # 每帧独立选择，不进行跨帧跟踪
                tracked_person = tracker.select_subject(outputs, width, height)
            else:
                tracked_person = tracker.track(outputs, width, height)
            
            frame_data = {
                "frame_idx": frame_idx,
                "image_name": os.path.basename(image_path),
                "timestamp": frame_idx / fps if fps > 0 else 0,
                "num_detected": len(outputs),
                "tracked": tracked_person is not None,
                "track_id": tracker.track_id if not args.per_frame_selection else 0,
            }
            
            if tracked_person:
                frame_data["subject"] = extract_keypoints_data(tracked_person)
                tracked_frames += 1
                
                # 保存渲染图像（仅跟踪到的主体）
                if args.save_images:
                    rend_img = visualize_sample_together(frame, [tracked_person], faces)
                    output_image_name = f"{os.path.splitext(os.path.basename(image_path))[0]}.jpg"
                    output_image_path = os.path.join(images_output_folder, output_image_name)
                    cv2.imwrite(output_image_path, rend_img.astype(np.uint8))
            else:
                frame_data["subject"] = None
                lost_frames += 1
                
                # 跟踪丢失时保存原图
                if args.save_images:
                    output_image_name = f"{os.path.splitext(os.path.basename(image_path))[0]}.jpg"
                    output_image_path = os.path.join(images_output_folder, output_image_name)
                    cv2.imwrite(output_image_path, frame)
            
            tracking_results["frames"].append(frame_data)

    # 添加统计信息
    tracking_results["statistics"] = {
        "tracked_frames": tracked_frames,
        "lost_frames": lost_frames,
        "tracking_rate": tracked_frames / (tracked_frames + lost_frames) if (tracked_frames + lost_frames) > 0 else 0,
        "total_track_switches": tracker.track_id,
    }

    # 保存结果
    output_path = os.path.join(output_folder, "tracking_results.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(tracking_results, f, indent=2, ensure_ascii=False)

    print(f"\n跟踪完成!")
    print(f"成功跟踪帧数: {tracked_frames}")
    print(f"丢失帧数: {lost_frames}")
    print(f"跟踪率: {tracking_results['statistics']['tracking_rate']:.2%}")
    print(f"身份切换次数: {tracker.track_id}")
    print(f"结果保存到: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="运动主体跟踪工具 - 在多人场景中跟踪单一运动主体",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 处理视频文件，使用"最大边界框"策略
  python track_exercise_subject.py --video_path ./videos/exercise.mp4 --checkpoint_path ./checkpoints/sam-3d-body-dinov3/model.ckpt --mhr_path ./checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt

  # 处理图片序列，使用"最大边界框"策略
  python track_exercise_subject.py --image_folder ./images --checkpoint_path ./checkpoints/sam-3d-body-dinov3/model.ckpt --mhr_path ./checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt --selection_strategy largest
  # 每隔2帧处理一次（提高速度）
  python track_exercise_subject.py --video_path ./videos/exercise.mp4 --checkpoint_path ./checkpoints/sam-3d-body-dinov3/model.ckpt --frame_skip 2

主体选择策略:
  - largest: 选择最大的边界框（推荐，假设运动主体最靠近摄像头）
  - center: 选择最靠近画面中心的人
  - leftmost: 选择最左侧的人
  - rightmost: 选择最右侧的人

输出说明:
  - tracking_results.json: 包含每帧的跟踪状态和关节点坐标
  - 每帧数据包含: frame_idx, timestamp, tracked (是否跟踪成功), subject (关节点数据)
  - 使用 --save_images 可保存渲染图像到 rendered_images/ 子文件夹
        """,
    )
    
    # 输入源（二选一）
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--video_path",
        type=str,
        help="输入视频文件路径",
    )
    input_group.add_argument(
        "--image_folder",
        type=str,
        help="输入图片文件夹路径",
    )
    
    parser.add_argument(
        "--output_folder",
        default="",
        type=str,
        help="输出文件夹路径（默认: ./output_tracking/<输入名称>）",
    )
    parser.add_argument(
        "--checkpoint_path",
        required=True,
        type=str,
        help="SAM 3D Body 模型检查点路径",
    )
    
    # 跟踪参数
    parser.add_argument(
        "--selection_strategy",
        default="largest",
        choices=["largest", "center", "leftmost", "rightmost"],
        type=str,
        help="主体选择策略（默认: largest）",
    )
    parser.add_argument(
        "--iou_threshold",
        default=0.3,
        type=float,
        help="IoU 跟踪阈值（默认: 0.3）",
    )
    parser.add_argument(
        "--fallback_on_loss",
        action="store_true",
        default=True,
        help="跟踪丢失时自动重新选择（默认: True）",
    )
    parser.add_argument(
        "--per_frame_selection",
        action="store_true",
        default=False,
        help="每帧独立选择主体（禁用跨帧跟踪，适用于独立图片而非视频序列）",
    )
    parser.add_argument(
        "--frame_skip",
        default=0,
        type=int,
        help="帧采样间隔，0表示处理所有帧，N表示每N+1帧处理一次（默认: 0）",
    )
    parser.add_argument(
        "--assumed_fps",
        default=30.0,
        type=float,
        help="图片序列的假设帧率，用于计算时间戳（默认: 30）",
    )
    
    # 模型参数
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
        default="none",
        type=str,
        help="FOV 估计模型名称（默认: none）",
    )
    parser.add_argument(
        "--detector_path",
        default="",
        type=str,
        help="人体检测模型文件夹路径",
    )
    parser.add_argument(
        "--segmentor_path",
        default="",
        type=str,
        help="人体分割模型文件夹路径",
    )
    parser.add_argument(
        "--fov_path",
        default="",
        type=str,
        help="FOV 估计模型文件夹路径",
    )
    parser.add_argument(
        "--mhr_path",
        default="",
        type=str,
        help="MoHR/assets 文件夹路径",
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
        "--save_images",
        action="store_true",
        default=False,
        help="保存渲染图像（包含骨架和3D网格可视化）",
    )
    
    args = parser.parse_args()
    main(args)

