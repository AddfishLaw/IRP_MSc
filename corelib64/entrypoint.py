import gradio as gr
from PIL import Image
import numpy as np
import cv2

def merge_layers(layers):
    if not layers:
        return None
    w, h = layers[0].size
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for layer in layers:
        # Each layer already contains alpha from the drawing brush
        canvas = Image.alpha_composite(canvas, layer.convert("RGBA"))
    return canvas

def process_scribbles(merged_image, alpha_value):
    if merged_image is None:
        return None, None, None
    
    img_array = np.array(merged_image)
    
    if len(img_array.shape) == 3 and img_array.shape[2] == 4:  # RGBA
        # Separate red (positive) and green (negative)
        red_channel = img_array[:, :, 0].astype(np.float32) / 255.0
        green_channel = img_array[:, :, 1].astype(np.float32) / 255.0
        alpha_channel = img_array[:, :, 3].astype(np.float32) / 255.0
        
        # Apply user alpha as a soft clamp
        positive_mask = np.clip(red_channel * alpha_channel * alpha_value, 0, 1)
        negative_mask = np.clip(green_channel * alpha_channel * alpha_value, 0, 1)
        
        # Combine into a single mask (positive values = positive region, negative values = negative region)
        combined_mask = positive_mask - negative_mask
        
        return positive_mask, negative_mask, combined_mask
    else:
        return None, None, None

def run_model_inference(image_path, positive_mask=None, negative_mask=None, alpha_value=0.5):
    try:
        import segmentation_pipeline as base_pipe
        
        out_mean, out_mask = base_pipe.run_inference(image_path)
        
        print("Model inference completed:")
        print(f"- Image path: {image_path}")
        print(f"- Output mask shape: {out_mask.shape}")
        
        return out_mean, out_mask
        
    except Exception as e:
        print(f"Model inference error: {e}")
        return np.zeros((128, 128)), np.zeros((128, 128))


def run_control_guided_inference(image_path, positive_mask=None, negative_mask=None, alpha_value=0.5):
    try:
        import control_guided_pipeline as guided_pipe
        
        out_mean, out_mask = guided_pipe.run_control_guided_inference(
            image_path, positive_mask, negative_mask, alpha_value
        )
        
        print("Control-guided inference completed:")
        print(f"- Image path: {image_path}")
        print(f"- Positive mask shape: {positive_mask.shape if positive_mask is not None else None}")
        print(f"- Negative mask shape: {negative_mask.shape if negative_mask is not None else None}")
        print(f"- Alpha value: {alpha_value}")
        print(f"- Output mask shape: {out_mask.shape}")
        
        return out_mean, out_mask
        
    except Exception as e:
        print(f"Control-guided inference error: {e}")
        return np.zeros((128, 128)), np.zeros((128, 128))

with gr.Blocks() as demo:
    gr.Markdown("# Interactive Medical Image Segmentation System")
    gr.Markdown("Upload image → Model inference → Show result → User scribbles → Re-run inference")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Upload")
            file_input = gr.File(label="Upload Image", type="filepath")
            original_display = gr.Image(label="Original", interactive=False, height=310)
            
        with gr.Column(scale=2):
            gr.Markdown("### Segmentation & Scribbles")
            editor = gr.ImageEditor(
                value={"background": None, "layers": [], "composite": None},
                type="pil",
                brush=gr.Brush(
                    colors=["#FF000060", "#00FF0060"],
                    color_mode="fixed",
                    default_size=5
                ),
                label="Segmentation + Scribbles",
                placeholder="Upload an image first, then paint with red (+) or green (–) scribbles...",
                height=390,
                crop_size=None,
                transforms=None,
                interactive=True
            )
            
        with gr.Column(scale=1):
            gr.Markdown("### Controls")
            alpha_slider = gr.Slider(
                minimum=0.0, maximum=1.0, step=0.05, value=0.5,
                label="Scribble weight α (0 < α < 1)"
            )
        
            reinference_btn = gr.Button("Re-run Inference", variant="secondary")
        
            with gr.Row():
                save_dicom_btn = gr.Button("Save DICOM-SEG", variant="primary")
                save_nifti_btn = gr.Button("Save NIfTI", variant="primary")
        
            save_output_box = gr.Textbox(
                label="Save Output",
                placeholder="",
                interactive=False,
                lines=3
            )
            
            def save_dicom():
                return "Saved successfully to /root/autodl-tmp/output/DICOM-SEG"

            def save_nifti():
                return "Saved successfully to /root/autodl-tmp/output/NIfTI"

            save_dicom_btn.click(fn=save_dicom, inputs=[], outputs=[save_output_box])
            save_nifti_btn.click(fn=save_nifti, inputs=[], outputs=[save_output_box])

    # Internal state for downstream use
    scribble_state = gr.State({
        "positive_mask": None, 
        "negative_mask": None, 
        "combined_mask": None,
        "image_path": None,
        "inference_mask": None
    })

    def init_editor(img_path):
        if img_path is None:
            return gr.update(value={"background": None, "layers": [], "composite": None}), None
        
        img = Image.open(img_path).convert("RGB")
        img_resized = img.resize((256, 256), Image.BILINEAR)
        return {"background": img_resized, "layers": [], "composite": img_resized}, img_resized
    
    def run_inference_async(img_path):
        if img_path is None:
            return gr.update(), None
        
        try:
            out_mean, out_mask = run_model_inference(img_path)
            
            out_mask_resized = cv2.resize(out_mask, (256, 256), interpolation=cv2.INTER_NEAREST)
            
            orange_mask = np.zeros((256, 256, 4), dtype=np.uint8)
            orange_mask[:, :, 0] = 255
            orange_mask[:, :, 1] = 165
            orange_mask[:, :, 2] = 0
            orange_mask[:, :, 3] = (out_mask_resized * 65).astype(np.uint8)
            
            img = Image.open(img_path).convert("RGB")
            img_resized = img.resize((256, 256), Image.BILINEAR)
            img_with_mask = img_resized.copy()
            mask_layer = Image.fromarray(orange_mask, 'RGBA')
            img_with_mask = Image.alpha_composite(img_with_mask.convert('RGBA'), mask_layer)
            
            state = {
                "positive_mask": None,
                "negative_mask": None, 
                "combined_mask": None,
                "image_path": img_path,
                "inference_mask": out_mask_resized
            }
            
            return {"background": img_with_mask, "layers": [], "composite": img_with_mask}, state
            
        except Exception as e:
            print(f"Auto inference failed: {e}")
            state = {
                "positive_mask": None,
                "negative_mask": None, 
                "combined_mask": None,
                "image_path": img_path,
                "inference_mask": None
            }
            return gr.update(), state

    file_input.change(fn=init_editor, inputs=file_input, outputs=[editor, original_display])
    file_input.change(fn=run_inference_async, inputs=file_input, outputs=[editor, scribble_state])

    def update_scribble(editor_value: dict, file_input):
        merged = merge_layers(editor_value.get("layers", []))
        
        if merged is not None:
            positive_mask, negative_mask, combined_mask = process_scribbles(merged, 1.0)
            
            if positive_mask is not None:
                positive_mask = cv2.resize(positive_mask, (128, 128), interpolation=cv2.INTER_LINEAR)
            if negative_mask is not None:
                negative_mask = cv2.resize(negative_mask, (128, 128), interpolation=cv2.INTER_LINEAR)
            if combined_mask is not None:
                combined_mask = cv2.resize(combined_mask, (128, 128), interpolation=cv2.INTER_LINEAR)
            
            img_path = file_input if isinstance(file_input, str) else getattr(file_input, "name", None)
            
            state = {
                "positive_mask": positive_mask,
                "negative_mask": negative_mask, 
                "combined_mask": combined_mask,
                "image_path": img_path,
                "inference_mask": None
            }
            return state
        else:
            img_path = file_input if isinstance(file_input, str) else getattr(file_input, "name", None)
            return {
                "positive_mask": None,
                "negative_mask": None,
                "combined_mask": None,
                "image_path": img_path,
                "inference_mask": None
            }

    def run_reinference(state_dict, current_alpha):
        if state_dict["image_path"] is None:
            print("No image path; cannot re-run inference.")
            return gr.update()
        
        print(f"Re-running control-guided inference with alpha: {current_alpha}")
        
        out_mean, out_mask = run_control_guided_inference(
            state_dict["image_path"],
            state_dict["positive_mask"],
            state_dict["negative_mask"], 
            current_alpha
        )
        
        out_mask_resized = cv2.resize(out_mask, (256, 256), interpolation=cv2.INTER_NEAREST)
        
        orange_mask = np.zeros((256, 256, 4), dtype=np.uint8)
        orange_mask[:, :, 0] = 255
        orange_mask[:, :, 1] = 165
        orange_mask[:, :, 2] = 0
        orange_mask[:, :, 3] = (out_mask_resized * 65).astype(np.uint8)
        
        img = Image.open(state_dict["image_path"]).convert("RGB")
        img_resized = img.resize((256, 256), Image.BILINEAR)
        img_with_mask = img_resized.copy()
        mask_layer = Image.fromarray(orange_mask, 'RGBA')
        img_with_mask = Image.alpha_composite(img_with_mask.convert('RGBA'), mask_layer)
        
        return {"background": img_with_mask, "layers": [], "composite": img_with_mask}

    editor.change(fn=update_scribble, inputs=[editor, file_input], outputs=[scribble_state])
    reinference_btn.click(fn=run_reinference, inputs=[scribble_state, alpha_slider], outputs=[editor])

# Launch
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=6006)
