# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging

import torch
from hydra import compose
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch.nn as nn

def build_sam2(
    config_file,
    ckpt_path=None,
    device="cuda",
    mode="eval",
    hydra_overrides_extra=[],
    apply_postprocessing=True,
):

    if apply_postprocessing:
        hydra_overrides_extra = hydra_overrides_extra.copy()
        hydra_overrides_extra += [
            # dynamically fall back to multi-mask if the single mask is not stable
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
        ]
    # Read config and init model
    cfg = compose(config_name=config_file, overrides=hydra_overrides_extra)
    OmegaConf.resolve(cfg)
    model = instantiate(cfg.model, _recursive_=True)
    _load_checkpoint(model, ckpt_path)
    model = model.to(device)
    if mode == "eval":
        model.eval()
    return model


def build_sam2_video_predictor(
    config_file,  # 配置文件路径
    ckpt_path=None,  # 模型权重文件路径（可选）
    device="cuda",  # 运行设备（默认GPU）
    mode="eval",  # 运行模式（"eval"为评估模式，"train"为训练模式）
    hydra_overrides_extra=[],  # 额外的配置覆盖参数
    apply_postprocessing=True,  # 是否应用后处理（如掩码优化）
):
    # 基础配置覆盖：指定模型类为SAM2VideoPredictor
    hydra_overrides = [
        "++model._target_=sam2_train.sam2_video_predictor.SAM2VideoPredictor",
    ]
    
    # 如果启用后处理，添加额外的配置参数
    if apply_postprocessing:
        hydra_overrides_extra = hydra_overrides_extra.copy()
        hydra_overrides_extra += [
            # 动态根据掩码稳定性决定是否使用多掩码输出
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
            # 对交互帧的掩码进行二值化处理，确保与用户点击所见一致
            "++model.binarize_mask_from_pts_for_mem_enc=true",
            # 填充低分辨率掩码中的小孔（在resize到原始分辨率前）
            "++model.fill_hole_area=8",
        ]
    # 合并所有配置覆盖参数
    hydra_overrides.extend(hydra_overrides_extra)

    # 读取配置并初始化模型
    cfg = compose(config_name=config_file, overrides=hydra_overrides)  # 解析配置文件并应用覆盖
    OmegaConf.resolve(cfg)  # 解析配置中的变量引用
    model = instantiate(cfg.model, _recursive_=True)  # 根据配置实例化模型
    _load_checkpoint(model, ckpt_path)  # 加载模型权重（如果提供）
    model = model.to(device)  # 将模型移动到指定设备
    if mode == "eval":
        model.eval()  # 设置为评估模式（关闭dropout等训练特有的层）
    return model  # 返回构建好的模型


def _load_checkpoint(model, ckpt_path):
    if ckpt_path is not None:
        sd = torch.load(ckpt_path, map_location="cpu")["model"]
        missing_keys, unexpected_keys = model.load_state_dict(sd, strict=False)
        if missing_keys:
            logging.error(missing_keys)
            
        if unexpected_keys:
            logging.error(unexpected_keys)
            
        logging.info("Loaded checkpoint sucessfully")