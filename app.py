"""Gradio demo: upload a photo, get the crack mask, measurements and severity.

    python app.py --ckpt runs/.../best.pt

To put it on Hugging Face Spaces, copy this folder plus best.pt into a new
Gradio Space and set CKPT_PATH below (or the CKPT env variable).
"""
import argparse
import os

import cv2
import gradio as gr
import numpy as np
import torch

from measure import draw_overlay, gsd_from_camera, measure_cracks
from predict import load_model, predict_prob

CKPT_PATH = os.environ.get("CKPT", "best.pt")


def build_app(ckpt: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tile = load_model(ckpt, device)

    def run(image, mode, mm_per_px, distance_mm, focal_mm, sensor_mm, thr):
        if image is None:
            return None, []
        rgb = np.asarray(image)
        scale = None
        if mode == "mm per pixel" and mm_per_px:
            scale = mm_per_px
        elif mode == "camera distance" and distance_mm and focal_mm and sensor_mm:
            scale = gsd_from_camera(distance_mm, focal_mm, sensor_mm, rgb.shape[1])
        mask = (predict_prob(model, rgb, tile, device) > thr).astype(np.uint8)
        cracks = measure_cracks(mask, scale)
        overlay = draw_overlay(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, cracks)
        table = [[c.id, c.severity or "-",
                  round(c.length_mm, 1) if c.length_mm else round(c.length_px, 1),
                  round(c.max_width_mm, 2) if c.max_width_mm else round(c.max_width_px, 2),
                  "mm" if scale else "px"] for c in cracks]
        return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), table

    with gr.Blocks(title="Crack inspection") as demo:
        gr.Markdown("## Crack detection and measurement\nUpload a photo of concrete or asphalt.")
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="numpy", label="Photo")
                mode = gr.Radio(["pixels only", "mm per pixel", "camera distance"],
                                value="pixels only", label="Scale")
                mmpp = gr.Number(label="mm per pixel")
                dist = gr.Number(label="Distance to surface (mm)")
                focal = gr.Number(label="Focal length (mm)")
                sensor = gr.Number(label="Sensor width (mm)")
                thr = gr.Slider(0.1, 0.9, 0.5, step=0.05, label="Threshold")
                btn = gr.Button("Analyse", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Result")
                out_tbl = gr.Dataframe(headers=["id", "severity", "length", "max width", "unit"])
        btn.click(run, [img, mode, mmpp, dist, focal, sensor, thr], [out_img, out_tbl])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT_PATH)
    build_app(ap.parse_args().ckpt).launch()
