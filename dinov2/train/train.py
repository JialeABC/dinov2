# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import argparse
import logging
import math
import os
from functools import partial
from xml.parsers.expat import model

from fvcore.common.checkpoint import Checkpointer, PeriodicCheckpointer
import torch
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from dinov2.data import SamplerType, make_data_loader, make_dataset
from dinov2.data import collate_data_and_cast, DataAugmentationDINO, CellAugmentationDINO, MaskingGenerator
import dinov2.distributed as distributed
from dinov2.fsdp import FSDPCheckpointer
from dinov2.logging import MetricLogger
from dinov2.models import build_model_from_cfg
from dinov2.utils.config import setup
from dinov2.utils.utils import CosineScheduler

from dinov2.train.ssl_meta_arch import SSLMetaArch

from datasets.balanced_dataset import BalancedDataset,BalancedBatchSampler
from models.custom_model import RGBIRDINOv2


torch.backends.cuda.matmul.allow_tf32 = True  # PyTorch 1.12 sets this to False by default
logger = logging.getLogger("dinov2")


def get_args_parser(add_help: bool = True):
    parser = argparse.ArgumentParser("DINOv2 training", add_help=add_help)
    parser.add_argument("--config-file", default="D:/Deeplearning_code/yolov8/dinov2/dinov2/configs/train/vitl16_short.yaml", metavar="FILE", help="path to config file")
    parser.add_argument(
        "--no-resume",
        default=False,
        help="Whether to not attempt to resume from the checkpoint directory. ",
    )
    parser.add_argument("--eval-only", action="store_true", help="perform evaluation only")
    parser.add_argument("--eval", type=str, default="", help="Eval type to perform")
    parser.add_argument(
        "opts",
        help="""
Modify config options at the end of the command. For Yacs configs, use
space-separated "PATH.KEY VALUE" pairs.
For python-based LazyConfig, use "path.key=value".
        """.strip(),
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default="D:/Deeplearning_code/yolov8/dinov2/output",
        type=str,
        help="Output directory to save logs and checkpoints",
    )

    return parser


def build_optimizer(cfg, params_groups):
    return torch.optim.AdamW(params_groups, betas=(cfg.optim.adamw_beta1, cfg.optim.adamw_beta2))


def build_schedulers(cfg):
    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    lr = dict(
        base_value=cfg.optim["lr"],
        final_value=cfg.optim["min_lr"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=cfg.optim["warmup_epochs"] * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=0,
    )
    wd = dict(
        base_value=cfg.optim["weight_decay"],
        final_value=cfg.optim["weight_decay_end"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
    )
    momentum = dict(
        base_value=cfg.teacher["momentum_teacher"],
        final_value=cfg.teacher["final_momentum_teacher"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
    )
    teacher_temp = dict(
        base_value=cfg.teacher["teacher_temp"],
        final_value=cfg.teacher["teacher_temp"],
        total_iters=cfg.teacher["warmup_teacher_temp_epochs"] * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=cfg.teacher["warmup_teacher_temp_epochs"] * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=cfg.teacher["warmup_teacher_temp"],
    )

    lr_schedule = CosineScheduler(**lr)
    wd_schedule = CosineScheduler(**wd)
    momentum_schedule = CosineScheduler(**momentum)
    teacher_temp_schedule = CosineScheduler(**teacher_temp)
    last_layer_lr_schedule = CosineScheduler(**lr)

    last_layer_lr_schedule.schedule[
        : cfg.optim["freeze_last_layer_epochs"] * OFFICIAL_EPOCH_LENGTH
    ] = 0  # mimicking the original schedules

    logger.info("Schedulers ready.")

    return (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
    )


def apply_optim_scheduler(optimizer, lr, wd, last_layer_lr):
    for param_group in optimizer.param_groups:
        is_last_layer = param_group["is_last_layer"]
        lr_multiplier = param_group["lr_multiplier"]
        wd_multiplier = param_group["wd_multiplier"]
        param_group["weight_decay"] = wd * wd_multiplier
        param_group["lr"] = (last_layer_lr if is_last_layer else lr) * lr_multiplier


def do_test(cfg, model, iteration):
    new_state_dict = model.teacher.state_dict()

    if distributed.is_main_process():
        iterstring = str(iteration)
        eval_dir = os.path.join(cfg.train.output_dir, "eval", iterstring)
        os.makedirs(eval_dir, exist_ok=True)
        # save teacher checkpoint
        teacher_ckp_path = os.path.join(eval_dir, "teacher_checkpoint.pth")
        torch.save({"teacher": new_state_dict}, teacher_ckp_path)


def do_train(cfg, model, resume=False):
    model.train()
    device = torch.device("cuda")

    # 冻结 Backbone 时，避免 train() 改变其内部训练状态
    if getattr(model, "freeze_backbone", False):
        model.backbone.eval()

        # 混合精度
    fp16_scaler = torch.cuda.amp.GradScaler(
        enabled=True
    )

    # 构建优化器参数组
    trainable_params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    if len(trainable_params) == 0:
        raise RuntimeError("模型没有可训练参数")

    params_groups = [
        {
            "params": trainable_params,
            "lr_multiplier": 1.0,
            "wd_multiplier": 1.0,
            "is_last_layer": False,
        }
    ]

    optimizer = build_optimizer(cfg, params_groups)

    (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
    ) = build_schedulers(cfg)

    inputs_dtype = torch.half
    # fp16_scaler = model.fp16_scaler  # for mixed precision training

    # setup optimizer

    # optimizer = build_optimizer(cfg, model.get_params_groups())
    # (
    #     lr_schedule,
    #     wd_schedule,
    #     momentum_schedule,
    #     teacher_temp_schedule,
    #     last_layer_lr_schedule,
    # ) = build_schedulers(cfg)

    # checkpointer
    # checkpointer = FSDPCheckpointer(model, cfg.train.output_dir, optimizer=optimizer, save_to_disk=True)
    checkpointer = Checkpointer(
    model,
    cfg.train.output_dir,
    optimizer=optimizer,
    save_to_disk=True
)

    start_iter = checkpointer.resume_or_load(cfg.MODEL.WEIGHTS, resume=resume).get("iteration", -1) + 1

    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    max_iter = cfg.optim.epochs * OFFICIAL_EPOCH_LENGTH

    periodic_checkpointer = PeriodicCheckpointer(
        checkpointer,
        period=3 * OFFICIAL_EPOCH_LENGTH,
        max_iter=max_iter,
        max_to_keep=3,
    )

    # setup data preprocessing

    img_size = cfg.crops.global_crops_size
    patch_size = cfg.student.patch_size
    n_tokens = (img_size // patch_size) ** 2
    mask_generator = MaskingGenerator(
        input_size=(img_size // patch_size, img_size // patch_size),
        max_num_patches=0.5 * img_size // patch_size * img_size // patch_size,
    )

    if cfg.train.cell_augmentation:
        data_transform = CellAugmentationDINO(
            cfg.crops.global_crops_scale,
            cfg.crops.local_crops_scale,
            cfg.crops.local_crops_number,
            global_crops_size=cfg.crops.global_crops_size,
            local_crops_size=cfg.crops.local_crops_size,
        )
    else:
        data_transform = DataAugmentationDINO(
            cfg.crops.global_crops_scale,
            cfg.crops.local_crops_scale,
            cfg.crops.local_crops_number,
            global_crops_size=cfg.crops.global_crops_size,
            local_crops_size=cfg.crops.local_crops_size,
        )


    def collate_rgbir(samples,original_collate_fn):
    # samples:
    # [
    #   (DINO_augmented_image, modality_id),
    #   ...
    # ]

        modality_ids = torch.tensor(
            [sample[1] for sample in samples],
            dtype=torch.long
        )

        # 保留原始 DINOv2 Collate
        data = original_collate_fn(samples)

        # DINOv2 的 Global Crops 通常按裁剪视图分组
        # 假设每张图像产生两个 Global Crops
        num_global_crops = 2

        data["modality_ids"] = modality_ids.repeat(
            num_global_crops
        )

        return data

    original_collate_fn = partial(
    collate_data_and_cast,
    mask_ratio_tuple=cfg.ibot.mask_ratio_min_max,
    mask_probability=cfg.ibot.mask_sample_probability,
    n_tokens=n_tokens,
    mask_generator=mask_generator,
    dtype=inputs_dtype,
)

    collate_fn = partial(
        collate_rgbir,
        original_collate_fn=original_collate_fn
    )

    # collate_fn = partial(
    #     collate_data_and_cast,
    #     mask_ratio_tuple=cfg.ibot.mask_ratio_min_max,
    #     mask_probability=cfg.ibot.mask_sample_probability,
    #     n_tokens=n_tokens,
    #     mask_generator=mask_generator,
    #     dtype=inputs_dtype,
    # )

    # setup data loader

    # dataset = make_dataset(
    #     dataset_str=cfg.train.dataset_path,
    #     transform=data_transform,
    #     target_transform=lambda _: (),
    # )

    # dataset = ImageFolder("D:/Deeplearning_code/yolov8/dinov2/datasets/imagenet/train", transform=data_transform)
    # 分别构建两个数据集
    visible_dataset = ImageFolder("D:/A_my_study/minyong/resize/dinov2", transform=data_transform)
    infrared_dataset = ImageFolder("D:/A_my_study/sample_inf_10%", transform=data_transform)

    # 均衡采样
    dataset = BalancedDataset(visible_dataset,infrared_dataset)

    num_batches = max_iter - start_iter

    batch_sampler = BalancedBatchSampler(
        dataset=dataset,
        batch_size=cfg.train.batch_size_per_gpu,
        num_batches=num_batches,
        seed=cfg.train.seed + start_iter
    )

    data_loader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_sampler=batch_sampler,
        num_workers=cfg.train.num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )

    # sampler_type = SamplerType.INFINITE
    # sampler_type = SamplerType.SHARDED_INFINITE
    # data_loader = make_data_loader(
    #     dataset=dataset,
    #     batch_size=cfg.train.batch_size_per_gpu,
    #     num_workers=cfg.train.num_workers,
    #     shuffle=True,
    #     seed=start_iter,  # TODO: Fix this -- cfg.train.seed
    #     sampler_type=sampler_type,
    #     sampler_advance=0,  # TODO(qas): fix this -- start_iter * cfg.train.batch_size_per_gpu,
    #     drop_last=True,
    #     collate_fn=collate_fn,
    # )
    # data_loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=4)

    # training loop

    iteration = start_iter

    logger.info("Starting training from iteration {}".format(start_iter))
    metrics_file = os.path.join(cfg.train.output_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metrics_file)
    header = "Training"

    print("epochs =", cfg.optim.epochs)
    print("OFFICIAL_EPOCH_LENGTH =", OFFICIAL_EPOCH_LENGTH)
    print("max_iter =", max_iter)
    print("start_iter =", start_iter)

    for data in metric_logger.log_every(
        data_loader,
        10,
        header,
        max_iter,
        start_iter,
    ):
        # current_batch_size = data["collated_global_crops"].shape[0] / 2
        if iteration > max_iter:
            return

        # apply schedules

        lr = lr_schedule[iteration]
        wd = wd_schedule[iteration]
        # mom = momentum_schedule[iteration]
        # teacher_temp = teacher_temp_schedule[iteration]
        last_layer_lr = last_layer_lr_schedule[iteration]
        apply_optim_scheduler(optimizer, lr, wd, last_layer_lr)

        # ======================================
        # 2. 获取 RGB / IR 数据
        # ======================================

        images = data["collated_global_crops"].to(
            device,
            non_blocking=True
        )

        modality_ids = data["modality_ids"].to(
            device,
            non_blocking=True
        )

        assert len(modality_ids) == len(images), (
            "modality_ids 和 images 数量不一致"
        )

        rgb_images = images[modality_ids == 0]
        ir_images = images[modality_ids == 1]

        # 避免某个 Batch 只有一种模态
        if rgb_images.shape[0] == 0 or ir_images.shape[0] == 0:
            raise RuntimeError(
                "当前 Batch 缺少 RGB 或 IR 数据，"
                "需要检查 BalancedDataset 和 Sampler"
            )

        current_batch_size = images.shape[0] // 2


        # compute losses

        optimizer.zero_grad(set_to_none=True)
        # loss_dict = model.forward_backward(data, teacher_temp=teacher_temp)

        with torch.cuda.amp.autocast(enabled=True):

            outputs = model(
                rgb_images,
                ir_images
            )

            # 假设模型返回各项损失
            # loss_dict = {"loss_orth": outputs["loss_orth"],"loss_align": outputs["loss_align"]}
            loss_dict = {
                            "loss_orth": outputs["loss_orth"],
                            "loss_align": outputs["loss_align"],
                            "loss_preserve": 0.1 * outputs["loss_preserve"]
                        }


            total_loss = sum(loss_dict.values())

        # ======================================
        # 5. 反向传播
        # ======================================

        fp16_scaler.scale(total_loss).backward()

        # ======================================
        # 6. 梯度裁剪
        # ======================================

        if cfg.optim.clip_grad:

            fp16_scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=cfg.optim.clip_grad
            )

        # ======================================
        # 7. 更新参数
        # ======================================

        fp16_scaler.step(optimizer)
        fp16_scaler.update()

        # ======================================
        # 8. 记录损失
        # ======================================

        loss_dict_reduced = {
            k: v.detach().item()
            for k, v in loss_dict.items()
        }

        losses_reduced = sum(
            loss_dict_reduced.values()
        )

        if not math.isfinite(losses_reduced):
            raise RuntimeError(
                f"Loss 出现 NaN 或 Inf: {losses_reduced}"
            )

        metric_logger.update(
            lr=lr,
            wd=wd,
            current_batch_size=current_batch_size,
            total_loss=losses_reduced,
            **loss_dict_reduced
        )

        # ======================================
        # 9. 保存模型
        # ======================================

        periodic_checkpointer.step(iteration)

        iteration += 1

    metric_logger.synchronize_between_processes()

    return {
        k: meter.global_avg
        for k, meter in metric_logger.meters.items()
    }

        # clip gradients

        # if fp16_scaler is not None:
        #     if cfg.optim.clip_grad:
        #         fp16_scaler.unscale_(optimizer)
        #         torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=cfg.optim.clip_grad)
        #         # for v in model.student.values():
        #         #     v.clip_grad_norm_(cfg.optim.clip_grad)
        #     fp16_scaler.step(optimizer)
        #     fp16_scaler.update()
        # else:
        #     if cfg.optim.clip_grad:
        #         # for v in model.student.values():
        #         #     v.clip_grad_norm_(cfg.optim.clip_grad)
        #         torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=cfg.optim.clip_grad)
        #     optimizer.step()

        # perform teacher EMA update

        # model.update_teacher(mom)

        # logging

        # if distributed.get_global_size() > 1:
        #     for v in loss_dict.values():
        #         torch.distributed.all_reduce(v)
        # loss_dict_reduced = {k: v.item() / distributed.get_global_size() for k, v in loss_dict.items()}

        # if math.isnan(sum(loss_dict_reduced.values())):
        #     logger.info("NaN detected")
        #     raise AssertionError
        # losses_reduced = sum(loss for loss in loss_dict_reduced.values())

    #     metric_logger.update(lr=lr)
    #     metric_logger.update(wd=wd)
    #     metric_logger.update(mom=mom)
    #     metric_logger.update(last_layer_lr=last_layer_lr)
    #     metric_logger.update(current_batch_size=current_batch_size)
    #     metric_logger.update(total_loss=losses_reduced, **loss_dict_reduced)

    #     # checkpointing and testing

    #     if cfg.evaluation.eval_period_iterations > 0 and (iteration + 1) % cfg.evaluation.eval_period_iterations == 0:
    #         do_test(cfg, model, f"training_{iteration}")
    #         torch.cuda.synchronize()
    #     periodic_checkpointer.step(iteration)

    #     iteration = iteration + 1
    # metric_logger.synchronize_between_processes()
    # return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def main(args):
    cfg = setup(args)

    cfg.student.block_chunks = 0

    student_backbone, teacher_backbone, embed_dim = build_model_from_cfg(cfg)
    checkpoint = torch.load("D:/Deeplearning_code/yolov8/dinov2/weights/dinov2_vits14_pretrain.pth",map_location="cpu",weights_only=True)

    # 3. 将预训练权重加载到 student_backbone
    msg = student_backbone.load_state_dict(checkpoint,strict=True)
    print("DINOv2 预训练权重加载成功！")
    print("Embedding dimension:", embed_dim)
    model = RGBIRDINOv2(backbone=student_backbone, freeze_backbone=True)
    model = model.cuda()

    # dinov2_model = SSLMetaArch(cfg).to(torch.device("cuda"))
    # model = RGBIRDINOv2(backbone=dinov2_model.student["backbone"], freeze_backbone=True)
    # model.prepare_for_distributed_training()

    logger.info("Model:\n{}".format(model))
    if args.eval_only:
        iteration = (
            FSDPCheckpointer(model, save_dir=cfg.train.output_dir)
            .resume_or_load(cfg.MODEL.WEIGHTS, resume=not args.no_resume)
            .get("iteration", -1)
            + 1
        )
        return do_test(cfg, model, f"manual_{iteration}")

    do_train(cfg, model, resume=not args.no_resume)


if __name__ == "__main__":
    args = get_args_parser(add_help=True).parse_args()
    main(args)
