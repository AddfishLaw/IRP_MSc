import gradio as gr
from PIL import Image
import numpy as np
import cv2

def merge_layers(layers):
    """
    Merge a list of PIL image layers into a single RGBA image of the scribbles.
    """
    if not layers:
        return None
    w, h = layers[0].size
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for layer in layers:
        # Each layer already contains alpha from drawing brush
        canvas = Image.alpha_composite(canvas, layer.convert("RGBA"))
    return canvas

def process_scribbles(merged_image, alpha_value):
    """
    处理涂鸦图像，分离正负区域并应用alpha值
    """
    if merged_image is None:
        return None, None, None
    
    # 转换为numpy数组
    img_array = np.array(merged_image)
    
    if len(img_array.shape) == 3 and img_array.shape[2] == 4:  # RGBA
        # 分离红色（正区域）和绿色（负区域）
        red_channel = img_array[:, :, 0].astype(np.float32) / 255.0
        green_channel = img_array[:, :, 1].astype(np.float32) / 255.0
        alpha_channel = img_array[:, :, 3].astype(np.float32) / 255.0
        
        # 应用用户设置的alpha值进行软clamp
        positive_mask = np.clip(red_channel * alpha_channel * alpha_value, 0, 1)
        negative_mask = np.clip(green_channel * alpha_channel * alpha_value, 0, 1)
        
        # 合并为单个mask（正值表示正区域，负值表示负区域）
        combined_mask = positive_mask - negative_mask
        
        return positive_mask, negative_mask, combined_mask
    else:
        return None, None, None

def run_model_inference(image_path, positive_mask=None, negative_mask=None, alpha_value=0.5):
    """
    运行模型推理
    """
    try:
        import try1
        
        # 调用try1的推理函数
        out_mean, out_mask = try1.run_inference(image_path)
        
        print(f"Model inference completed:")
        print(f"- Image path: {image_path}")
        print(f"- Output mask shape: {out_mask.shape}")
        
        return out_mean, out_mask
        
    except Exception as e:
        print(f"Model inference error: {e}")
        # 返回占位符结果
        return np.zeros((128, 128)), np.zeros((128, 128))


def run_inpainting_inference(image_path, positive_mask=None, negative_mask=None, alpha_value=0.5):
    """
    运行带inpainting的模型推理
    """
    try:
        import try_inpainting
        
        # 调用try_inpainting的推理函数
        out_mean, out_mask = try_inpainting.run_inpainting_inference(
            image_path, positive_mask, negative_mask, alpha_value
        )
        
        print(f"Inpainting inference completed:")
        print(f"- Image path: {image_path}")
        print(f"- Positive mask shape: {positive_mask.shape if positive_mask is not None else None}")
        print(f"- Negative mask shape: {negative_mask.shape if negative_mask is not None else None}")
        print(f"- Alpha value: {alpha_value}")
        print(f"- Output mask shape: {out_mask.shape}")
        
        return out_mean, out_mask
        
    except Exception as e:
        print(f"Inpainting inference error: {e}")
        # 返回占位符结果
        return np.zeros((128, 128)), np.zeros((128, 128))

# 定义 Gradio 界面
with gr.Blocks() as demo:
    gr.Markdown("# Interactive Medical Image Segmentation System")
    gr.Markdown("Upload Image → Model Inference → Display Results → User Scribbles → Re-inference")
    
    with gr.Row():
        # 第一列：上传图片
        with gr.Column(scale=1):
            gr.Markdown("### Upload Image")
            file_input = gr.File(label="Upload Image", type="filepath")
            original_display = gr.Image(label="Original Image", interactive=False, height=310)
            
        # 第二列：显示原图+mask覆盖，支持涂抹
        with gr.Column(scale=2):
            gr.Markdown("### Segmentation Results & Scribbles")
            # 图像涂鸦编辑器
            editor = gr.ImageEditor(
                value={"background": None, "layers": [], "composite": None},
                type="pil",
                brush=gr.Brush(
                    colors=["#FF000060", "#00FF0060"], 
                    color_mode="fixed", 
                    default_size=5
                ),
                label="Segmentation Results & Scribbles",
                placeholder="Please upload an image first, then draw red (+) or green (–) scribbles...",
                height=390,
                crop_size=None,
                transforms=None,
                interactive=True
            )
            
        # 第三列：控制面板
        with gr.Column(scale=1):
            gr.Markdown("### Control Panel")
            # Alpha 软笔强度控制条
            alpha_slider = gr.Slider(
                minimum=0.0, maximum=1.0, step=0.05, value=0.5,
                label="Scribble Weight α (0 < α < 1)"
            )
            
            # 重新推理按钮
            reinference_btn = gr.Button("Re-inference", variant="secondary")
            
            # 保存结果按钮
            save_btn = gr.Button("Save Segmentation", variant="primary")
            
            # 保存状态显示
            save_status = gr.Textbox(label="Save Status", interactive=False, lines=6)
    

    
    # 内部状态：保存各种参数供后续模型使用
    scribble_state = gr.State({
        "positive_mask": None, 
        "negative_mask": None, 
        "combined_mask": None,
        "image_path": None,
        "inference_mask": None,  # 保存推理结果
        "current_mask": None     # 保存当前显示的mask
    })

    # 回调：上传图片后立即显示原图
    def init_editor(img_path):
        if img_path is None:
            return gr.update(value={"background": None, "layers": [], "composite": None}), None
        
        # 读取并调整图片大小为256x256，保持合适显示尺寸
        img = Image.open(img_path).convert("RGB")
        img_resized = img.resize((256, 256), Image.BILINEAR)
        
        # 立即显示原图，不等待推理
        return {"background": img_resized, "layers": [], "composite": img_resized}, img_resized
    
    # 回调：异步进行模型推理
    def run_inference_async(img_path):
        if img_path is None:
            return gr.update(), None
        
        try:
            out_mean, out_mask = run_model_inference(img_path)
            
            # 将128x128的mask放大到256x256以匹配显示尺寸
            out_mask_resized = cv2.resize(out_mask, (256, 256), interpolation=cv2.INTER_NEAREST)
            
            # 创建橙色mask覆盖层，固定透明度
            orange_mask = np.zeros((256, 256, 4), dtype=np.uint8)
            orange_mask[:, :, 0] = 255   # R (红色通道)
            orange_mask[:, :, 1] = 165   # G (绿色通道)
            orange_mask[:, :, 2] = 0     # B (蓝色通道)
            orange_mask[:, :, 3] = (out_mask_resized * 65).astype(np.uint8)  # Alpha通道，固定透明度65
            
            # 读取原图并合并mask
            img = Image.open(img_path).convert("RGB")
            img_resized = img.resize((256, 256), Image.BILINEAR)
            img_with_mask = img_resized.copy()
            mask_layer = Image.fromarray(orange_mask, 'RGBA')
            img_with_mask = Image.alpha_composite(img_with_mask.convert('RGBA'), mask_layer)
            
            # 更新状态
            state = {
                "positive_mask": None,
                "negative_mask": None, 
                "combined_mask": None,
                "image_path": img_path,
                "inference_mask": out_mask_resized,
                "current_mask": out_mask  # 保存128x128的原始mask用于保存
            }
            
            return {"background": img_with_mask, "layers": [], "composite": img_with_mask}, state
            
        except Exception as e:
            print(f"Auto inference failed: {e}")
            state = {
                "positive_mask": None,
                "negative_mask": None, 
                "combined_mask": None,
                "image_path": img_path,
                "inference_mask": None,
                "current_mask": None
            }
            return gr.update(), state

    # 上传文件后立即显示原图
    file_input.change(fn=init_editor, inputs=file_input, outputs=[editor, original_display])
    
    # 异步进行模型推理
    file_input.change(fn=run_inference_async, inputs=file_input, outputs=[editor, scribble_state])

    # 回调：处理涂鸦并记录状态（自动触发）
    def update_scribble(editor_value: dict, file_input, current_state):
        merged = merge_layers(editor_value.get("layers", []))
        
        if merged is not None:
            # 处理涂鸦，分离正负区域（不应用alpha值，固定alpha=1.0）
            positive_mask, negative_mask, combined_mask = process_scribbles(merged, 1.0)
            
            # 将256x256的mask缩放到128x128以匹配模型输入
            if positive_mask is not None:
                positive_mask = cv2.resize(positive_mask, (128, 128), interpolation=cv2.INTER_LINEAR)
            if negative_mask is not None:
                negative_mask = cv2.resize(negative_mask, (128, 128), interpolation=cv2.INTER_LINEAR)
            if combined_mask is not None:
                combined_mask = cv2.resize(combined_mask, (128, 128), interpolation=cv2.INTER_LINEAR)
            
            # 获取文件路径
            img_path = file_input.name if file_input is not None else None
            
            # 更新状态（保留之前的current_mask）
            state = {
                "positive_mask": positive_mask,
                "negative_mask": negative_mask, 
                "combined_mask": combined_mask,
                "image_path": img_path,
                "inference_mask": current_state.get("inference_mask") if current_state else None,
                "current_mask": current_state.get("current_mask") if current_state else None  # 保留之前的推理结果
            }
            
            return state
        else:
            # 获取文件路径
            img_path = file_input.name if file_input is not None else None
            
            return {
                "positive_mask": None,
                "negative_mask": None,
                "combined_mask": None,
                "image_path": img_path,
                "inference_mask": current_state.get("inference_mask") if current_state else None,
                "current_mask": current_state.get("current_mask") if current_state else None  # 保留之前的推理结果
            }

    # 重新推理按钮（inpainting功能）
    def run_reinference(state_dict, current_alpha):
        if state_dict["image_path"] is None:
            print("No image path, cannot perform re-inference")
            return gr.update(), state_dict
        
        print(f"Starting re-inference (inpainting), alpha value: {current_alpha}")
        
        # 运行inpainting推理，使用当前alpha值
        out_mean, out_mask = run_inpainting_inference(
            state_dict["image_path"],
            state_dict["positive_mask"],
            state_dict["negative_mask"], 
            current_alpha  # 使用当前alpha值
        )
        
        # 将128x128的mask放大到256x256以匹配显示尺寸
        out_mask_resized = cv2.resize(out_mask, (256, 256), interpolation=cv2.INTER_NEAREST)
        
        # 创建橙色mask覆盖层，固定透明度
        orange_mask = np.zeros((256, 256, 4), dtype=np.uint8)
        orange_mask[:, :, 0] = 255   # R (红色通道)
        orange_mask[:, :, 1] = 165   # G (绿色通道)
        orange_mask[:, :, 2] = 0     # B (蓝色通道)
        orange_mask[:, :, 3] = (out_mask_resized * 65).astype(np.uint8)  # Alpha通道，固定透明度65
        
        # 读取原图并合并mask
        img = Image.open(state_dict["image_path"]).convert("RGB")
        img_resized = img.resize((256, 256), Image.BILINEAR)
        img_with_mask = img_resized.copy()
        mask_layer = Image.fromarray(orange_mask, 'RGBA')
        img_with_mask = Image.alpha_composite(img_with_mask.convert('RGBA'), mask_layer)
        
        # 更新状态，保存当前mask
        updated_state = state_dict.copy()
        updated_state["current_mask"] = out_mask  # 保存128x128的原始mask
        updated_state["inference_mask"] = out_mask_resized
        
        # 更新编辑器显示新的推理结果
        return {"background": img_with_mask, "layers": [], "composite": img_with_mask}, updated_state
    
    # 保存分割结果功能
    def save_segmentation_result(state_dict):
        """保存分割结果为png图片和npy文件"""
        print(f"Save function debug info:")
        print(f"- current_mask: {state_dict.get('current_mask') is not None}")
        if state_dict.get('current_mask') is not None:
            print(f"  - current_mask shape: {state_dict['current_mask'].shape}")
        print(f"- image_path: {state_dict.get('image_path')}")
        print(f"- inference_mask: {state_dict.get('inference_mask') is not None}")
        if state_dict.get('inference_mask') is not None:
            print(f"  - inference_mask shape: {state_dict['inference_mask'].shape}")
        
        # 根据使用场景，只需要检查current_mask和image_path
        if state_dict.get("current_mask") is None or state_dict.get("image_path") is None:
            return "No segmentation result to save (please run inference first)"
        
        try:
            import os
            
            # 创建保存目录
            save_dir = "/root/autodl-tmp/inference"
            os.makedirs(save_dir, exist_ok=True)
            
            # 获取原始文件名（不含扩展名）
            original_filename = os.path.basename(state_dict["image_path"])
            filename_without_ext = os.path.splitext(original_filename)[0]
            
            # 准备要保存的mask（二值化，背景黑）
            mask = state_dict["current_mask"]  # 直接使用current_mask
            binary_mask = (mask > 0).astype(np.uint8) * 255  # 转换为0-255的二值图
            
            # 保存PNG图片（黑白二值图）
            png_path = os.path.join(save_dir, f"{filename_without_ext}_mask.png")
            cv2.imwrite(png_path, binary_mask)
            
            # 保存NPY文件
            npy_path = os.path.join(save_dir, f"{filename_without_ext}_mask.npy")
            np.save(npy_path, mask)  # 保存原始浮点值
            
            print(f"Segmentation result saved:")
            print(f"- PNG: {png_path}")
            print(f"- NPY: {npy_path}")
            
            return f"Save successful!\n\nPNG: {png_path}\nNPY: {npy_path}"
            
        except Exception as e:
            error_msg = f"Save failed: {e}"
            print(error_msg)
            return error_msg

    # 按钮事件
    # 自动处理涂鸦（当编辑器内容变化时）
    editor.change(
        fn=update_scribble,
        inputs=[editor, file_input, scribble_state],  # 添加当前状态作为输入
        outputs=[scribble_state]
    )
    
    # 重新推理按钮
    reinference_btn.click(
        fn=run_reinference,
        inputs=[scribble_state, alpha_slider],  # 添加alpha_slider作为输入
        outputs=[editor, scribble_state]  # 现在也返回更新的状态
    )
    
    # 保存结果按钮
    save_btn.click(
        fn=save_segmentation_result,
        inputs=[scribble_state],
        outputs=[save_status]
    )

# 启动服务
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=6006) 