import math
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageEnhance, ImageFilter

APP_DIR = Path(__file__).parent
SAMPLE_PATH = APP_DIR / "sample_images" / "sample_landscape.png"


st.set_page_config(
    page_title="A7 Self-Supervised Image Lab",
    page_icon="🧩",
    layout="wide",
)


@st.cache_data
def create_default_sample(size: int = 512) -> Image.Image:
    """Create a colorful built-in sample image if the file is missing."""
    img = Image.new("RGB", (size, size), (255, 255, 255))
    arr = np.zeros((size, size, 3), dtype=np.uint8)

    # sky gradient
    for y in range(size):
        t = y / size
        arr[y, :, 0] = np.clip(95 + 60 * t, 0, 255)
        arr[y, :, 1] = np.clip(175 + 30 * (1 - t), 0, 255)
        arr[y, :, 2] = np.clip(235 - 70 * t, 0, 255)

    # sun
    yy, xx = np.mgrid[:size, :size]
    cx, cy = int(size * 0.76), int(size * 0.18)
    sun = (xx - cx) ** 2 + (yy - cy) ** 2 < (size * 0.08) ** 2
    arr[sun] = [255, 215, 84]

    # mountains
    for x in range(size):
        h1 = int(size * 0.44 + 60 * math.sin(x / 45.0))
        h2 = int(size * 0.55 + 40 * math.sin(x / 32.0 + 1.5))
        arr[h1:, x] = [98, 155, 98]
        arr[h2:, x] = [58, 132, 86]

    # river
    for y in range(int(size * 0.58), size):
        left = int(size * 0.38 - 0.20 * (y - size * 0.58))
        right = int(size * 0.56 + 0.32 * (y - size * 0.58))
        left = max(0, left)
        right = min(size, right)
        if left < right:
            arr[y, left:right] = [58, 150, 208]

    # road / field
    arr[int(size * 0.72):, :int(size * 0.35)] = [198, 170, 92]

    # houses
    def rect(x0, y0, x1, y1, color):
        arr[y0:y1, x0:x1] = color

    def tri(cx, cy, w, h, color):
        for yy0 in range(cy, cy + h):
            span = int((1 - (yy0 - cy) / h) * w / 2)
            arr[yy0, max(0, cx - span):min(size, cx + span)] = color

    rect(75, 300, 160, 380, [232, 206, 165])
    tri(117, 255, 110, 55, [190, 65, 56])
    rect(104, 330, 132, 380, [108, 70, 46])
    rect(215, 285, 310, 365, [244, 224, 172])
    tri(262, 240, 120, 60, [172, 78, 92])
    rect(242, 322, 275, 365, [98, 72, 44])

    # trees
    rng = np.random.default_rng(9)
    for _ in range(35):
        x = int(rng.integers(10, size - 10))
        y = int(rng.integers(int(size * 0.60), size - 20))
        r = int(rng.integers(8, 18))
        cv2.circle(arr, (x, y), r, (35, int(rng.integers(105, 155)), 55), -1)
        cv2.rectangle(arr, (x - 2, y + r // 2), (x + 2, y + r + 14), (94, 68, 42), -1)

    # flowers / bright details
    for _ in range(200):
        x = int(rng.integers(0, size))
        y = int(rng.integers(int(size * 0.72), size))
        color = rng.choice(np.array([[238, 86, 86], [250, 210, 80], [236, 116, 185], [250, 250, 245]]))
        arr[max(0, y-1):min(size, y+2), max(0, x-1):min(size, x+2)] = color

    img = Image.fromarray(arr).filter(ImageFilter.SMOOTH)
    return img


def load_image(uploaded_file) -> Image.Image:
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
    else:
        if SAMPLE_PATH.exists():
            image = Image.open(SAMPLE_PATH).convert("RGB")
        else:
            image = create_default_sample()
    image.thumbnail((512, 512))
    return image


def mask_patches(
    image: Image.Image,
    mask_ratio: float,
    patch_size: int,
    seed: int,
    mask_color: Tuple[int, int, int] = (128, 128, 128),
):
    arr = np.array(image).copy()
    h, w = arr.shape[:2]
    rng = np.random.default_rng(seed)
    patch_positions = []
    for y in range(0, h, patch_size):
        for x in range(0, w, patch_size):
            patch_positions.append((y, x, min(y + patch_size, h), min(x + patch_size, w)))
    n_mask = max(1, int(len(patch_positions) * mask_ratio))
    selected = rng.choice(len(patch_positions), size=n_mask, replace=False)
    mask = np.zeros((h, w), dtype=np.uint8)
    for idx in selected:
        y0, x0, y1, x1 = patch_positions[idx]
        arr[y0:y1, x0:x1] = mask_color
        mask[y0:y1, x0:x1] = 255
    return Image.fromarray(arr), mask


def reconstruct_image(masked: Image.Image, mask: np.ndarray, method: str) -> Image.Image:
    masked_arr = np.array(masked)
    if method == "OpenCV Telea Inpaint":
        result = cv2.inpaint(masked_arr, mask, 3, cv2.INPAINT_TELEA)
    elif method == "OpenCV Navier-Stokes Inpaint":
        result = cv2.inpaint(masked_arr, mask, 3, cv2.INPAINT_NS)
    else:
        blurred = cv2.GaussianBlur(masked_arr, (21, 21), 0)
        result = masked_arr.copy()
        result[mask > 0] = blurred[mask > 0]
    return Image.fromarray(np.uint8(np.clip(result, 0, 255)))


def compute_metrics(original: Image.Image, reconstructed: Image.Image, mask: np.ndarray):
    original_arr = np.array(original).astype(np.float32)
    recon_arr = np.array(reconstructed).astype(np.float32)
    region = mask > 0
    if not np.any(region):
        region = np.ones(mask.shape, dtype=bool)
    diff = original_arr[region] - recon_arr[region]
    mae = float(np.mean(np.abs(diff))) / 255.0
    mse = float(np.mean(diff ** 2)) / (255.0 ** 2)
    psnr = 99.0 if mse == 0 else float(10 * np.log10(1.0 / mse))
    return {"MAE": mae, "MSE": mse, "PSNR": psnr}


def error_heatmap(original: Image.Image, reconstructed: Image.Image) -> Image.Image:
    orig = np.array(original).astype(np.float32)
    recon = np.array(reconstructed).astype(np.float32)
    err = np.mean(np.abs(orig - recon), axis=2)
    if err.max() > 0:
        err = err / err.max()
    heat = np.uint8(255 * err)
    heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)
    return Image.fromarray(heat_color)


def run_mae_pipeline(image, mask_ratio, patch_size, seed, method):
    masked, mask = mask_patches(image, mask_ratio, patch_size, seed)
    reconstructed = reconstruct_image(masked, mask, method)
    metrics = compute_metrics(image, reconstructed, mask)
    heat = error_heatmap(image, reconstructed)
    return masked, reconstructed, heat, metrics


def compare_mask_ratios(image, patch_size, seed, method, ratios):
    rows = []
    for ratio in ratios:
        _, _, _, metrics = run_mae_pipeline(image, ratio, patch_size, seed, method)
        rows.append(
            {
                "mask_ratio": ratio,
                "MAE": metrics["MAE"],
                "MSE": metrics["MSE"],
                "PSNR": metrics["PSNR"],
            }
        )
    return pd.DataFrame(rows)


def augment_image(image: Image.Image, mode: str, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = image.copy()
    if mode == "Horizontal Flip":
        return img.transpose(Image.FLIP_LEFT_RIGHT)
    if mode == "Color Jitter":
        img = ImageEnhance.Color(img).enhance(1.6)
        img = ImageEnhance.Contrast(img).enhance(1.25)
        return img
    if mode == "Gaussian Blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2.0))
    if mode == "Gaussian Noise":
        arr = np.array(img).astype(np.float32)
        noise = rng.normal(0, 18, arr.shape)
        return Image.fromarray(np.uint8(np.clip(arr + noise, 0, 255)))
    if mode == "Rotate 90°":
        return img.rotate(90, expand=True).resize(image.size)
    return img


def color_hist_feature(image: Image.Image, bins: int = 16):
    arr = np.array(image)
    feats = []
    for c in range(3):
        hist, _ = np.histogram(arr[:, :, c], bins=bins, range=(0, 255), density=True)
        feats.append(hist)
    feat = np.concatenate(feats).astype(np.float32)
    norm = np.linalg.norm(feat)
    return feat / (norm + 1e-8)


def cosine_similarity(a, b):
    return float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8)))


def make_negative(image: Image.Image, seed: int):
    rng = np.random.default_rng(seed)
    arr = np.array(image).copy()
    h, w = arr.shape[:2]
    patch = max(32, min(h, w) // 4)
    blocks = []
    for y in range(0, h, patch):
        for x in range(0, w, patch):
            blocks.append(arr[y:min(y + patch, h), x:min(x + patch, w)].copy())
    rng.shuffle(blocks)
    out = arr.copy()
    k = 0
    for y in range(0, h, patch):
        for x in range(0, w, patch):
            block = blocks[k]
            k += 1
            out[y:min(y + patch, h), x:min(x + patch, w)] = block[:min(patch, h - y), :min(patch, w - x)]
    return Image.fromarray(out)


st.title("🧩 A7 Self-Supervised Image Lab")
st.caption("简化版 MAE：遮挡图像 patch → 重建缺失区域 → 可视化 loss / 误差随设置变化。")

with st.sidebar:
    st.header("交互设置")
    uploaded = st.file_uploader("上传一张图片（可选）", type=["png", "jpg", "jpeg"])
    mask_ratio = st.slider("遮挡比例 Mask Ratio", 0.05, 0.80, 0.35, 0.05)
    patch_size = st.select_slider("Patch 大小", options=[8, 16, 24, 32, 48, 64], value=32)
    method = st.selectbox(
        "重建方法",
        ["OpenCV Telea Inpaint", "OpenCV Navier-Stokes Inpaint", "Gaussian Fill Baseline"],
    )
    seed = st.number_input("随机种子", min_value=0, max_value=9999, value=42, step=1)

image = load_image(uploaded)
masked, reconstructed, heat, metrics = run_mae_pipeline(image, mask_ratio, patch_size, int(seed), method)

st.subheader("1. 图像遮挡重建结果")
cols = st.columns(4)
cols[0].image(image, caption="原始输入图像", use_container_width=True)
cols[1].image(masked, caption=f"遮挡图像：mask ratio = {mask_ratio:.2f}", use_container_width=True)
cols[2].image(reconstructed, caption="重建输出", use_container_width=True)
cols[3].image(heat, caption="误差热力图", use_container_width=True)

m1, m2, m3 = st.columns(3)
m1.metric("MAE（越低越好）", f"{metrics['MAE']:.4f}")
m2.metric("MSE（越低越好）", f"{metrics['MSE']:.4f}")
m3.metric("PSNR（越高越好）", f"{metrics['PSNR']:.2f} dB")

st.info(
    "自监督点：模型训练或重建时不需要人工类别标签。原图本身提供监督信号，"
    "系统先随机遮挡部分 patch，再尝试根据上下文恢复被遮挡区域，最后用原图计算重建误差。"
)

st.subheader("2. 不同设置效果对比")
ratios = [0.10, 0.20, 0.35, 0.50, 0.65]
df = compare_mask_ratios(image, patch_size, int(seed), method, ratios)
st.line_chart(df.set_index("mask_ratio")[["MAE", "MSE"]])
st.dataframe(df.style.format({"mask_ratio": "{:.2f}", "MAE": "{:.4f}", "MSE": "{:.4f}", "PSNR": "{:.2f}"}), use_container_width=True)

st.write(
    "一般情况下，遮挡比例越高，可利用的上下文越少，重建误差会更高；"
    "如果图像中存在房屋边缘、树木、花朵等细节纹理，误差热力图会更明显。"
)

st.subheader("3. 数据增强相似度演示（SimCLR 思想补充）")
aug1_mode, aug2_mode = st.columns(2)
with aug1_mode:
    mode_a = st.selectbox("增强视图 A", ["Horizontal Flip", "Color Jitter", "Gaussian Blur", "Gaussian Noise", "Rotate 90°"], index=0)
with aug2_mode:
    mode_b = st.selectbox("增强视图 B", ["Horizontal Flip", "Color Jitter", "Gaussian Blur", "Gaussian Noise", "Rotate 90°"], index=1)

view_a = augment_image(image, mode_a, int(seed) + 1)
view_b = augment_image(image, mode_b, int(seed) + 2)
negative = make_negative(image, int(seed) + 3)
fa, fb, fn = color_hist_feature(view_a), color_hist_feature(view_b), color_hist_feature(negative)
pos_sim = cosine_similarity(fa, fb)
neg_sim = cosine_similarity(fa, fn)

c1, c2, c3 = st.columns(3)
c1.image(view_a, caption=f"正样本视图 A：{mode_a}", use_container_width=True)
c2.image(view_b, caption=f"正样本视图 B：{mode_b}", use_container_width=True)
c3.image(negative, caption="负样本：patch shuffle", use_container_width=True)

s1, s2 = st.columns(2)
s1.metric("Positive Pair Similarity", f"{pos_sim:.3f}")
s2.metric("Negative Pair Similarity", f"{neg_sim:.3f}")
st.write("这里不训练完整 SimCLR，只用颜色直方图特征做概念演示：同一图像的两种增强视图应更相似，打乱 patch 的负样本应更不相似。")

st.subheader("4. 结论")
st.markdown(
    "- 本应用实现了一个可交互的自监督图像任务：不依赖人工标签，而是通过遮挡-重建构造监督信号。\n"
    "- 遮挡比例、patch 大小和重建方法会直接影响 MAE/MSE/PSNR。\n"
    "- 该实验适合作为 MAE / SimCLR 等自监督方法的入门可视化示例。"
)
