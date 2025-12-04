# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
Interactive 3D Visualization for SAM 3D Body outputs using ScenePic.

This module provides interactive WebGL-based 3D visualization of human mesh
reconstruction outputs. It renders meshes, skeletons, and keypoints in an
interactive HTML viewer that supports rotation, zoom, and pan.

Requirements:
    pip install scenepic trimesh

Usage:
    from tools.interactive_vis import create_interactive_visualization
    
    # After running SAM 3D Body inference
    html_path = create_interactive_visualization(
        outputs=outputs,
        faces=estimator.faces,
        output_path="interactive_output.html",
        show_skeleton=True,
        show_keypoints=True,
    )
"""

from typing import List, Optional, Union
import numpy as np

try:
    import scenepic as sp
    import trimesh
    SCENEPIC_AVAILABLE = True
except ImportError:
    SCENEPIC_AVAILABLE = False
    print("Warning: scenepic not installed. Install with: pip install scenepic trimesh")


# Color definitions
MESH_COLORS = [
    np.array([0.4, 0.6, 0.9]),   # Blue
    np.array([0.9, 0.4, 0.6]),   # Pink
    np.array([0.6, 0.9, 0.4]),   # Green
    np.array([0.9, 0.7, 0.4]),   # Orange
    np.array([0.7, 0.4, 0.9]),   # Purple
    np.array([0.4, 0.9, 0.9]),   # Cyan
]

SKELETON_COLOR = np.array([0.2, 0.8, 0.2])  # Green
KEYPOINT_COLOR = np.array([1.0, 0.3, 0.3])  # Red


# MHR70 skeleton connections (pairs of keypoint indices)
MHR70_SKELETON = [
    # Body
    (13, 11), (11, 9),   # Left leg
    (14, 12), (12, 10),  # Right leg
    (9, 10),             # Hips
    (5, 9), (6, 10),     # Torso
    (5, 6),              # Shoulders
    (5, 7), (7, 62),     # Left arm
    (6, 8), (8, 41),     # Right arm
    # Face
    (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
    # Feet
    (13, 15), (13, 16), (13, 17),  # Left foot
    (14, 18), (14, 19), (14, 20),  # Right foot
]




class InteractiveVisualizer:
    """
    ScenePic-based interactive 3D visualizer for SAM 3D Body outputs.
    """
    
    def __init__(self):
        if not SCENEPIC_AVAILABLE:
            raise ImportError(
                "scenepic is required for interactive visualization. "
                "Install with: pip install scenepic trimesh"
            )
        self.scene = sp.Scene()
        self.meshes = []
        self.line_sets_start = []
        self.line_sets_end = []
        self.point_clouds = []
        self.point_labels = []
        
    def add_person(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        cam_t: np.ndarray,
        keypoints_3d: Optional[np.ndarray] = None,
        person_id: int = 0,
        mesh_opacity: float = 0.8,
        show_skeleton: bool = True,
        show_keypoints: bool = True,
    ):
        """
        Add a person's mesh and skeleton to the visualization.
        
        Args:
            vertices: Mesh vertices (V, 3)
            faces: Mesh faces (F, 3)
            cam_t: Camera translation (3,)
            keypoints_3d: 3D keypoints (N, 3), optional
            person_id: Person index for color assignment
            mesh_opacity: Mesh transparency (0.0-1.0)
            show_skeleton: Whether to show skeleton lines
            show_keypoints: Whether to show keypoint spheres
        """
        # Transform vertices to world coordinates
        vertices_world = vertices + cam_t
        
        # Create mesh
        mesh = trimesh.Trimesh(vertices_world, faces, process=False)
        mesh_color = MESH_COLORS[person_id % len(MESH_COLORS)]
        
        self.meshes.append({
            'mesh': mesh,
            'color': mesh_color,
            'opacity': mesh_opacity,
            'name': f'person_{person_id}_mesh',
        })
        
        # Add keypoints and skeleton if available
        if keypoints_3d is not None:
            kpts_world = keypoints_3d + cam_t
            
            if show_keypoints:
                self.point_clouds.append({
                    'points': kpts_world,
                    'color': KEYPOINT_COLOR,
                    'name': f'person_{person_id}_keypoints',
                    'size': 0.015,
                })
            
            if show_skeleton:
                start_points = []
                end_points = []
                for (i, j) in MHR70_SKELETON:
                    if i < len(kpts_world) and j < len(kpts_world):
                        start_points.append(kpts_world[i])
                        end_points.append(kpts_world[j])
                
                if start_points:
                    self.line_sets_start.append({
                        'points': np.array(start_points),
                        'color': SKELETON_COLOR,
                        'name': f'person_{person_id}_skeleton',
                    })
                    self.line_sets_end.append({
                        'points': np.array(end_points),
                    })
    
    def render(
        self,
        output_path: Optional[str] = None,
        view_height: int = 800,
        view_width: int = 800,
        background_color: np.ndarray = np.array([1.0, 1.0, 1.0]),
    ) -> str:
        """
        Render the visualization to HTML.
        
        Args:
            output_path: Path to save HTML file. If None, returns HTML string.
            view_height: Viewport height in pixels
            view_width: Viewport width in pixels
            background_color: Background RGB color
            
        Returns:
            HTML string or path to saved file
        """
        # Setup shading
        shading = sp.Shading(
            bg_color=background_color,
            ambient_light_color=np.array([0.6, 0.6, 0.6]),
            directional_light_color=np.array([0.4, 0.4, 0.4]),
            directional_light_dir=np.array([2, 1, 2]),
        )
        
        canvas = self.scene.create_canvas_3d(
            height=view_height,
            width=view_width,
            shading=shading,
        )
        
        # Calculate scene bounds for camera
        all_vertices = []
        for mesh_data in self.meshes:
            all_vertices.append(mesh_data['mesh'].vertices)
        for pc_data in self.point_clouds:
            all_vertices.append(pc_data['points'])
        
        if all_vertices:
            all_verts = np.vstack(all_vertices)
            scene_center = (all_verts.max(axis=0) + all_verts.min(axis=0)) / 2
            scene_scale = np.max(all_verts.max(axis=0) - all_verts.min(axis=0))
        else:
            scene_center = np.zeros(3)
            scene_scale = 2.0
        
        camera = sp.Camera(
            center=scene_center + np.array([0.0, 0.0, scene_scale * 2]),
            look_at=scene_center + 1e-8,
            fov_y_degrees=30.0,
            aspect_ratio=view_width / view_height,
            far_crop_distance=50.0,
            near_crop_distance=0.01,
        )
        
        # Setup layer settings for opacity control
        layer_settings = {}
        for mesh_data in self.meshes:
            layer_settings[mesh_data['name']] = {
                'filled': True,
                'wireframe': False,
                'opacity': mesh_data['opacity'],
            }
        for pc_data in self.point_clouds:
            layer_settings[pc_data['name']] = {
                'filled': True,
                'opacity': 1.0,
            }
        for i, ls_data in enumerate(self.line_sets_start):
            layer_settings[ls_data['name']] = {
                'filled': True,
                'opacity': 1.0,
            }
        
        canvas.set_layer_settings(layer_settings)
        
        # Create meshes in scene
        scene_meshes = []
        for mesh_data in self.meshes:
            scene_mesh = self.scene.create_mesh(
                mesh_id=mesh_data['name'],
                layer_id=mesh_data['name'],
            )
            per_vertex_color = np.tile(
                mesh_data['color'], 
                (mesh_data['mesh'].vertices.shape[0], 1)
            )
            scene_mesh.add_mesh_without_normals(
                vertices=mesh_data['mesh'].vertices.astype(np.float32),
                triangles=mesh_data['mesh'].faces.astype(np.int32),
                colors=per_vertex_color.astype(np.float32),
            )
            scene_meshes.append(scene_mesh)
        
        # Create point clouds (keypoints)
        for pc_data in self.point_clouds:
            pc_mesh = self.scene.create_mesh(
                mesh_id=pc_data['name'],
                layer_id=pc_data['name'],
            )
            per_point_color = np.tile(
                pc_data['color'],
                (pc_data['points'].shape[0], 1)
            )
            pc_mesh.add_sphere(
                sp.Colors.White,
                transform=sp.Transforms.Scale(pc_data['size']),
            )
            pc_mesh.enable_instancing(
                pc_data['points'].astype(np.float32),
                colors=per_point_color.astype(np.float32),
            )
            scene_meshes.append(pc_mesh)
        
        # Create line sets (skeleton)
        for i, (ls_start, ls_end) in enumerate(zip(self.line_sets_start, self.line_sets_end)):
            line_mesh = self.scene.create_mesh(
                mesh_id=ls_start['name'],
                layer_id=ls_start['name'],
            )
            for start, end in zip(ls_start['points'], ls_end['points']):
                line_mesh.add_thickline(
                    color=ls_start['color'].astype(np.float32),
                    start_point=start.astype(np.float32),
                    end_point=end.astype(np.float32),
                    start_thickness=0.008,
                    end_thickness=0.008,
                )
            scene_meshes.append(line_mesh)
        
        # Create frame
        frame = canvas.create_frame(
            frame_id="0",
            camera=camera,
            focus_point=sp.FocusPoint(scene_center.astype(np.float32), np.zeros(3, dtype=np.float32)),
        )
        frame.add_meshes(scene_meshes)
        
        # Generate HTML
        SP_LIB = sp.js_lib_src()
        SP_SCRIPT = self.scene.get_script().replace(
            "window.onload = function()", "function scenepic_render()"
        )
        html_string = (
            "<!DOCTYPE html>\n"
            '<html lang="en">\n'
            "<head>\n"
            '  <meta charset="utf-8">\n'
            "  <title>SAM 3D Body - Interactive Visualization</title>\n"
            "  <style>\n"
            "    body { margin: 0; padding: 20px; font-family: Arial, sans-serif; background: #f0f0f0; }\n"
            "    h1 { color: #333; }\n"
            "    .controls { margin: 10px 0; padding: 10px; background: #fff; border-radius: 5px; }\n"
            "    .controls p { margin: 5px 0; color: #666; }\n"
            "  </style>\n"
            f"  <script>{SP_LIB}</script>\n"
            f"  <script>{SP_SCRIPT}</script>\n"
            "</head>\n"
            '<body onload="scenepic_render()">\n'
            "  <h1>SAM 3D Body - Interactive 3D Visualization</h1>\n"
            "  <div class='controls'>\n"
            "    <p><b>Controls:</b> Left-click + drag to rotate | Right-click + drag to pan | Scroll to zoom</p>\n"
            "    <p><b>Layers:</b> Use the layer panel (if visible) to toggle mesh/skeleton/keypoints visibility</p>\n"
            "  </div>\n"
            "</body>\n"
            "</html>"
        )
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(html_string)
            return output_path
        
        return html_string


def create_interactive_visualization(
    outputs: List[dict],
    faces: np.ndarray,
    output_path: str = "interactive_visualization.html",
    show_skeleton: bool = True,
    show_keypoints: bool = True,
    mesh_opacity: float = 0.8,
    view_height: int = 800,
    view_width: int = 1200,
) -> str:
    """
    Create an interactive 3D visualization from SAM 3D Body outputs.
    
    Args:
        outputs: List of person outputs from SAM 3D Body estimator
        faces: Mesh faces array from the model
        output_path: Path to save the HTML file
        show_skeleton: Whether to show skeleton lines
        show_keypoints: Whether to show keypoint spheres
        mesh_opacity: Mesh transparency (0.0-1.0)
        view_height: Viewport height in pixels
        view_width: Viewport width in pixels
        
    Returns:
        Path to the saved HTML file
        
    Example:
        >>> from tools.interactive_vis import create_interactive_visualization
        >>> 
        >>> # After running SAM 3D Body inference
        >>> outputs = estimator.process_one_image("image.jpg")
        >>> 
        >>> html_path = create_interactive_visualization(
        ...     outputs=outputs,
        ...     faces=estimator.faces,
        ...     output_path="output/interactive.html",
        ... )
        >>> print(f"Visualization saved to: {html_path}")
    """
    if not SCENEPIC_AVAILABLE:
        raise ImportError(
            "scenepic is required for interactive visualization. "
            "Install with: pip install scenepic trimesh"
        )
    
    visualizer = InteractiveVisualizer()
    
    for pid, person_output in enumerate(outputs):
        # Get 3D keypoints if available
        keypoints_3d = person_output.get("pred_keypoints_3d", None)
        
        # If no 3D keypoints, try to infer from mesh (MHR vertices contain joint info)
        if keypoints_3d is None and "pred_vertices" in person_output:
            # For MHR model, we can't easily get 3D keypoints from vertices
            # So we'll skip skeleton/keypoints in this case
            keypoints_3d = None
        
        visualizer.add_person(
            vertices=person_output["pred_vertices"],
            faces=faces,
            cam_t=person_output["pred_cam_t"],
            keypoints_3d=keypoints_3d,
            person_id=pid,
            mesh_opacity=mesh_opacity,
            show_skeleton=show_skeleton and keypoints_3d is not None,
            show_keypoints=show_keypoints and keypoints_3d is not None,
        )
    
    return visualizer.render(
        output_path=output_path,
        view_height=view_height,
        view_width=view_width,
    )


def visualize_with_scenepic_notebook(
    outputs: List[dict],
    faces: np.ndarray,
    mesh_opacity: float = 0.8,
    view_height: int = 600,
    view_width: int = 800,
):
    """
    Display interactive visualization directly in Jupyter notebook.
    
    Args:
        outputs: List of person outputs from SAM 3D Body estimator
        faces: Mesh faces array from the model
        mesh_opacity: Mesh transparency (0.0-1.0)
        view_height: Viewport height in pixels
        view_width: Viewport width in pixels
    """
    from IPython.display import HTML, display
    
    visualizer = InteractiveVisualizer()
    
    for pid, person_output in enumerate(outputs):
        keypoints_3d = person_output.get("pred_keypoints_3d", None)
        
        visualizer.add_person(
            vertices=person_output["pred_vertices"],
            faces=faces,
            cam_t=person_output["pred_cam_t"],
            keypoints_3d=keypoints_3d,
            person_id=pid,
            mesh_opacity=mesh_opacity,
            show_skeleton=keypoints_3d is not None,
            show_keypoints=keypoints_3d is not None,
        )
    
    html_string = visualizer.render(
        output_path=None,
        view_height=view_height,
        view_width=view_width,
    )
    
    display(HTML(html_string))

