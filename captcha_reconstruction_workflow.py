#!/usr/bin/env python3
"""
验证码识别工作流

本脚本实现以下步骤来尝试从动态验证码中还原字符轮廓：
1. 拆解 GIF 动画帧
2. 估计逐帧像素运动方向
3. 标记与主流方向相反的像素（对应文字区域）
4. 提取文字轮廓
5. 对轮廓进行填充得到完整遮罩
6. 输出最终的可视化结果
"""

from __future__ import annotations

import argparse
import os
from collections import deque
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageSequence


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def extract_frames(gif_path: str, output_root: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Step 1: 将 GIF 拆解为帧并保存。"""
    frames_gray: List[np.ndarray] = []
    frames_rgb: List[np.ndarray] = []

    step_dir = ensure_dir(os.path.join(output_root, "01_frames"))

    with Image.open(gif_path) as gif:
        for index, frame in enumerate(ImageSequence.Iterator(gif)):
            rgb_frame = frame.convert("RGB")
            gray_frame = frame.convert("L")
            frame_path = os.path.join(step_dir, f"frame_{index:02d}.png")
            rgb_frame.save(frame_path)

            frames_rgb.append(np.array(rgb_frame))
            frames_gray.append(np.array(gray_frame, dtype=np.uint8))

    if not frames_gray:
        raise ValueError(f"未在 {gif_path} 中读取到任何帧。")

    return frames_gray, frames_rgb


def shift_vertical(arr: np.ndarray, offset: int) -> np.ndarray:
    """沿垂直方向平移数组，空白处使用零填充。"""
    height = arr.shape[0]
    if abs(offset) >= height:
        return np.zeros_like(arr)

    result = np.zeros_like(arr)
    if offset > 0:
        result[offset:] = arr[: height - offset]
    elif offset < 0:
        result[:offset] = arr[-offset:]
    else:
        result = arr.copy()
    return result


def estimate_motion_directions(
    frames_gray: List[np.ndarray], shift: int, output_root: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Step 2: 标记每个像素在相邻帧之间的主要运动方向。"""
    if len(frames_gray) < 2:
        raise ValueError("至少需要两帧才能估计运动方向。")

    height, width = frames_gray[0].shape
    error_down = np.zeros((height, width), dtype=np.float32)
    error_up = np.zeros_like(error_down)
    error_static = np.zeros_like(error_down)

    for curr, nxt in zip(frames_gray[:-1], frames_gray[1:]):
        shifted_down = shift_vertical(nxt, -shift)  # 假设当前像素向下运动
        shifted_up = shift_vertical(nxt, shift)  # 假设当前像素向上运动

        curr_i16 = curr.astype(np.int16)
        error_down += np.abs(curr_i16 - shifted_down.astype(np.int16))
        error_up += np.abs(curr_i16 - shifted_up.astype(np.int16))
        error_static += np.abs(curr_i16 - nxt.astype(np.int16))

    errors = np.stack([error_down, error_static, error_up], axis=-1)
    direction_indices = np.argmin(errors, axis=-1)
    direction_values = np.array([shift, 0, -shift], dtype=np.int8)
    direction_map = direction_values[direction_indices]

    sorted_errors = np.sort(errors, axis=-1)
    best = sorted_errors[:, :, 0]
    second = sorted_errors[:, :, 1]
    confidence = (second - best) / (second + 1e-6)
    confidence = np.clip(confidence, 0.0, 1.0)

    # 生成彩色可视化
    step_dir = ensure_dir(os.path.join(output_root, "02_motion"))
    palette = {
        -shift: (0, 102, 255),  # 向上
        0: (180, 180, 180),  # 基本不动
        shift: (255, 80, 0),  # 向下
    }

    vis = np.zeros((height, width, 3), dtype=np.uint8)
    for dy, color in palette.items():
        vis[direction_map == dy] = color

    vis_img = Image.fromarray(vis)
    vis_img.save(os.path.join(step_dir, "direction_map.png"))

    conf_img = Image.fromarray((confidence * 255).astype(np.uint8))
    conf_img.save(os.path.join(step_dir, "confidence_map.png"))

    return direction_map, confidence


def select_opposite_pixels(
    direction_map: np.ndarray,
    confidence: np.ndarray,
    shift: int,
    output_root: str,
    confidence_threshold: float = 0.15,
) -> Tuple[np.ndarray, int]:
    """Step 3: 标记与主要运动方向相反的像素，近似锁定文字区域。"""
    step_dir = ensure_dir(os.path.join(output_root, "03_opposite_pixels"))

    weights = {
        shift: float(confidence[direction_map == shift].sum()),
        -shift: float(confidence[direction_map == -shift].sum()),
        0: float(confidence[direction_map == 0].sum()),
    }

    # 当静止像素占优时，退回到整体数量判断
    if weights[0] >= max(weights[shift], weights[-shift]):
        counts = {
            shift: np.sum(direction_map == shift),
            -shift: np.sum(direction_map == -shift),
        }
        dominant = shift if counts[shift] >= counts[-shift] else -shift
    else:
        dominant = max((shift, -shift), key=lambda d: weights[d])

    text_direction = -dominant
    raw_mask = direction_map == text_direction
    mask = raw_mask & (confidence >= confidence_threshold)

    Image.fromarray(raw_mask.astype(np.uint8) * 255).save(os.path.join(step_dir, "raw_mask.png"))
    mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
    mask_img.save(os.path.join(step_dir, "opposite_direction_mask.png"))

    return mask, text_direction


def binary_dilation(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """3x3 结构元素的膨胀操作。"""
    result = mask.copy()
    for _ in range(iterations):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        dilated = np.zeros_like(result)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                dilated |= padded[1 + dy : 1 + dy + result.shape[0], 1 + dx : 1 + dx + result.shape[1]]
        result = dilated
    return result


def binary_erosion(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """3x3 结构元素的腐蚀操作。"""
    result = mask.copy()
    for _ in range(iterations):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        eroded = np.ones_like(result, dtype=bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                eroded &= padded[1 + dy : 1 + dy + result.shape[0], 1 + dx : 1 + dx + result.shape[1]]
        result = eroded
    return result


def extract_contours(mask: np.ndarray, output_root: str) -> np.ndarray:
    """Step 4: 通过腐蚀差分的方式提取轮廓。"""
    step_dir = ensure_dir(os.path.join(output_root, "04_contours"))

    eroded = binary_erosion(mask, iterations=1)
    contour = mask & (~eroded)

    contour_img = Image.fromarray(contour.astype(np.uint8) * 255)
    contour_img.save(os.path.join(step_dir, "contour.png"))

    return contour


def fill_mask(seed_mask: np.ndarray, contour: np.ndarray, output_root: str) -> np.ndarray:
    """Step 5: 对轮廓和初始掩码进行闭运算并填充内部空洞，得到完整遮罩。"""
    step_dir = ensure_dir(os.path.join(output_root, "05_filled"))

    # 组合原始掩码与轮廓，增强边界信息
    combined = seed_mask | binary_dilation(contour, iterations=1)

    # 简单的闭运算平滑边缘
    closed = binary_dilation(combined, iterations=2)
    closed = binary_erosion(closed, iterations=2)

    filled = _fill_holes(closed)

    Image.fromarray(closed.astype(np.uint8) * 255).save(os.path.join(step_dir, "closed_mask.png"))
    Image.fromarray(filled.astype(np.uint8) * 255).save(os.path.join(step_dir, "filled_mask.png"))

    return filled


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """利用边界泛洪填充内部空洞。"""
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    queue: deque[Tuple[int, int]] = deque()

    def enqueue(y: int, x: int) -> None:
        if 0 <= y < height and 0 <= x < width and not mask[y, x] and not visited[y, x]:
            visited[y, x] = True
            queue.append((y, x))

    for x in range(width):
        enqueue(0, x)
        enqueue(height - 1, x)
    for y in range(height):
        enqueue(y, 0)
        enqueue(y, width - 1)

    while queue:
        y, x = queue.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            enqueue(ny, nx)

    holes = (~mask) & (~visited)
    filled = mask | holes
    return filled


def produce_final_output(
    mask: np.ndarray,
    frames_rgb: List[np.ndarray],
    frames_gray: List[np.ndarray],
    text_direction: int,
    output_root: str,
) -> None:
    """Step 6: 输出最终的静态结果与可视化。"""
    step_dir = ensure_dir(os.path.join(output_root, "06_final"))

    # 生成纯黑白字符掩码
    final_mask = Image.fromarray(mask.astype(np.uint8) * 255)
    final_mask.save(os.path.join(step_dir, "final_mask.png"))

    # 使用掩码对首帧进行遮罩，突出显示文字轮廓
    base_frame = frames_rgb[0]
    overlay = base_frame.copy()
    overlay[mask] = [255, 0, 0]

    overlay_img = Image.fromarray(overlay)
    overlay_img.save(os.path.join(step_dir, "mask_overlay_on_frame0.png"))

    reconstructed = reconstruct_text_image(frames_gray, mask, text_direction)
    Image.fromarray(reconstructed).save(os.path.join(step_dir, "final_text.png"))

    if mask.any():
        threshold = otsu_threshold(reconstructed[mask])
        binary = np.zeros_like(reconstructed, dtype=np.uint8)
        binary[reconstructed >= threshold] = 255
        Image.fromarray(binary).save(os.path.join(step_dir, "final_text_binary.png"))


def reconstruct_text_image(frames_gray: List[np.ndarray], mask: np.ndarray, text_direction: int) -> np.ndarray:
    """对文字区域进行运动补偿并融合，恢复可读图像。"""
    aligned_frames = []
    for idx, frame in enumerate(frames_gray):
        offset = -idx * int(text_direction)
        aligned = shift_vertical(frame, offset)
        aligned_frames.append(aligned.astype(np.float32))

    stacked = np.stack(aligned_frames, axis=0)
    averaged = stacked.mean(axis=0)
    enhanced = enhance_contrast(averaged, mask)
    enhanced[~mask] = 0
    return enhanced.astype(np.uint8)


def enhance_contrast(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """利用遮罩区域的分布自适应调整对比度。"""
    if not mask.any():
        return np.clip(image, 0, 255)

    pixels = image[mask]
    lo = np.percentile(pixels, 5)
    hi = np.percentile(pixels, 95)
    if hi - lo < 1:
        hi = pixels.max()
        lo = pixels.min()
        if hi - lo < 1:
            return np.clip(image, 0, 255)

    scaled = (image - lo) / (hi - lo)
    scaled = np.clip(scaled, 0, 1) * 255
    return scaled


def otsu_threshold(values: np.ndarray) -> int:
    """对一维像素值执行 Otsu 二值化阈值计算。"""
    hist, _ = np.histogram(values, bins=256, range=(0, 255))
    total = values.size
    sum_total = np.dot(hist, np.arange(256))

    sum_bg = 0.0
    weight_bg = 0.0
    max_var = 0.0
    threshold = 0

    for i in range(256):
        weight_bg += hist[i]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += i * hist[i]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = i
    return threshold


def run_workflow(gif_path: str, output_root: str, shift: int, confidence_threshold: float) -> None:
    """按照预定步骤运行完整的识别工作流。"""
    ensure_dir(output_root)

    frames_gray, frames_rgb = extract_frames(gif_path, output_root)
    direction_map, confidence = estimate_motion_directions(frames_gray, shift=shift, output_root=output_root)
    opposite_mask, text_direction = select_opposite_pixels(
        direction_map,
        confidence,
        shift=shift,
        output_root=output_root,
        confidence_threshold=confidence_threshold,
    )
    contour = extract_contours(opposite_mask, output_root=output_root)
    filled_mask = fill_mask(opposite_mask, contour, output_root=output_root)
    produce_final_output(
        filled_mask,
        frames_rgb,
        frames_gray,
        text_direction,
        output_root=output_root,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="zzyCaptcha 验证码识别工作流")
    default_input = os.path.join("sample", "debug_output", "07_final_captcha.gif")
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        default=default_input,
        help=f"输入 GIF 验证码路径（默认: {default_input}）",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="workflow_output",
        help="输出目录（默认: workflow_output）",
    )
    parser.add_argument(
        "--shift",
        type=int,
        default=2,
        help="估计运动时假设的逐帧垂直位移（默认: 2 像素）",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.15,
        help="反向运动像素筛选的置信度阈值（默认: 0.15）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gif_path = os.path.abspath(args.input)
    output_root = os.path.abspath(os.path.join(os.path.dirname(__file__), args.output))

    if not os.path.exists(gif_path):
        raise FileNotFoundError(f"找不到输入文件: {gif_path}")

    print("=== 验证码识别工作流 ===")
    print(f"输入 GIF: {gif_path}")
    print(f"输出目录: {output_root}")
    print(f"假设的垂直位移: {args.shift} 像素/帧")
    print(f"置信度阈值: {args.confidence_threshold:.2f}")

    run_workflow(
        gif_path,
        output_root,
        shift=args.shift,
        confidence_threshold=args.confidence_threshold,
    )

    print("流程完成，输出已写入上述目录。")


if __name__ == "__main__":
    main()
