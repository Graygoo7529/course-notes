"""交付目录名、纸质版和演示图册共用的路径。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "07_final_submission"
LOCAL = ROOT / "local"
GUIDE = "00_阅读指南.pdf"
PAPER = "01_课程论文"
TITLE = "面向连续编辑的人脸素描生成"
DEMO = "02_演示材料"
MOVIE = "01_纸上画室演示.mp4"
MODELS = "02_多模型生成效果对比.pdf"
VECTOR = "03_素描与矢量化对比"
EDITS = "04_连续编辑与跨媒介展示"
ENGINE = "03_工程与实验复现"
LICENSE = "CreativeML-Open-RAIL-M.txt"
LICENSE_SHA = "be351ebe7ac01bcdbb018639aadcfd38f136b7dc3f2a3d4d3a24db51d1b210ef"
LICENSE_URL = ("https://huggingface.co/spaces/CompVis/stable-diffusion-license/raw/"
               "14d42d09bffd871b1666a084fc954a50cff72ac0/license.txt")
