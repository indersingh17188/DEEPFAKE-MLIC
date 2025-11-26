#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified DeepFake MLiC training script.

This merges `train_deepfake.py` and `train_deepfake_general.py` into a single,
cleaner file. The only behavioral difference between the originals was the loss
function; you can now choose it with --loss {asl, softmargin}.

Example:
    python train.py /path/to/data \
        --dataset facial_attributes \
        --model-name tresnet_m \
        --loss asl \
        --epochs 60 \
        --lr 1e-4
"""
import os
import argparse
import time
from typing import Tuple

import torch
from torch import nn
from torch.optim import lr_scheduler, Adam
from torch.cuda.amp import GradScaler, autocast
import torchvision.transforms as transforms

from randaugment import RandAugment

# Project helpers
from src.helper_functions.helper_functions import (
    mAP,
    ModelEma,
    add_weight_decay,
    CutoutPIL,
)
from src.helper_functions.logger import CompleteLogger
from src.helper_functions.meter import AverageMeter, ProgressMeter
import datasets as datasets

from src.models import create_model
from src.models.tresnet.tresnet import *  # noqa: F401,F403 (project style)

# Optional loss (ASL)
try:
    from src.loss_functions.losses import AsymmetricLoss
except Exception:
    AsymmetricLoss = None


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PyTorch DeepFake MLIC Training (Unified)")
    p.add_argument("data", metavar="DIR", help="path to dataset")
    p.add_argument("--dataset", default="facial_attributes",
                   help="dataset name in datasets.__dict__ (e.g., facial_components, facial_attributes)")
    p.add_argument("--logs-dir", default="runs/", help="root directory for logs/checkpoints")
    p.add_argument("--model-name", default="tresnet_m", help="backbone model name")
    p.add_argument("--model-path", default="/data/inpal/models/pretrained/tresnet_m_miil_21k.pth", type=str,
                   help="pretrained weights (for initialization) or fine-tuned weights when --phase test|analysis|analyze")
    p.add_argument("--num-classes", default=5, type=int)
    p.add_argument("-j", "--workers", default=8, type=int, metavar="N", help="data loading workers")
    p.add_argument("--image-size", default=224, type=int, metavar="N", help="input image size")
    p.add_argument("--thre", default=0.8, type=float, metavar="N", help="prediction threshold")
    p.add_argument("-b", "--batch-size", default=128, type=int, metavar="N", help="mini-batch size")
    p.add_argument("--print-freq", "-p", default=64, type=int, metavar="N", help="print frequency (iters)")
    p.add_argument("--dropout", type=float, default=0.0, help="Dropout rate")
    p.add_argument("--alpha", type=float, default=0.2, help="Alpha for leaky_relu (if used in heads)")
    p.add_argument("--phase", default="train", type=str, choices=["train", "test", "analysis", "analyze"],
                   help="execution phase")
    p.add_argument("--epochs", default=60, type=int, help="training epochs")
    p.add_argument("--lr", default=1e-4, type=float, help="base learning rate")
    p.add_argument("--weight-decay", default=2e-4, type=float, help="weight decay (true wd via add_weight_decay)")
    p.add_argument("--loss", default="asl", choices=["asl", "softmargin"],
                   help="training loss: ASL (AsymmetricLoss) or MultiLabelSoftMarginLoss")
    p.add_argument("--bottleneck-head", action="store_true",
                   help="enable bottleneck head in create_model (defaults off)")
    # for analyze/visualize
    p.add_argument("--save-visuals", action="store_true", help="save per-sample visualization during validate_full")
    return p


def main():
    args = get_parser().parse_args()
    args.do_bottleneck_head = bool(args.bottleneck_head)

    logger = CompleteLogger(os.path.join(args.logs_dir, args.dataset), phase=args.phase)
    print("Arguments:", args)

    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        CutoutPIL(cutout_factor=0.5),
        RandAugment(),
        transforms.ToTensor(),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
    ])

    # Datasets / Loaders
    train_dataset = datasets.__dict__[args.dataset](data_dir=args.data, split="train", transform=train_transform)
    val_dataset = datasets.__dict__[args.dataset](data_dir=args.data, split="test", transform=val_transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=False)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=False)

    args.num_classes = getattr(train_dataset, "num_classes", args.num_classes)
    classes = getattr(train_dataset, "classes", None)

    # Model
    print("Creating model...")
    model = create_model(args).cuda()
    print("Model created.")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Trainable params:", total_params)

    if args.phase in {"test", "analysis", "analyze"}:
        model = load_model_weights_finetune(model, args.model_path)

    if args.phase == "analysis":
        print("Analysis phase selected -> running full validation metrics.")
        validate_full(val_loader, model, args, analyze=False, logger=logger, classes=classes)
        return
    if args.phase == "analyze":
        print("Analyze phase selected -> running validation with visualizations.")
        validate_full(val_loader, model, args, analyze=True, logger=logger, classes=classes)
        return
    if args.phase == "test":
        print("Test phase selected -> evaluation only.")
        validate_full(val_loader, model, args, analyze=False, logger=logger, classes=classes)
        return

    # Load pretrained backbone init (for training start)
    if args.model_path and args.phase == "train":
        model = load_model_weights_pretrained(model, args.model_path)

    # Train
    train(model, train_loader, val_loader, args, logger)

    # Final validation
    print("\n------ Final Validation ------")
    model.eval()
    validate_full(val_loader, model, args, analyze=True if args.save_visuals else False, logger=logger, classes=classes)
    print(args.model_name)


def build_criterion(loss_name: str):
    if loss_name == "asl":
        if AsymmetricLoss is None:
            raise RuntimeError("AsymmetricLoss not available. Make sure src.loss_functions.losses is importable.")
        return AsymmetricLoss(gamma_neg=4, gamma_pos=2, clip=0.05, disable_torch_grad_focal_loss=True)
    elif loss_name == "softmargin":
        return nn.MultiLabelSoftMarginLoss()
    else:
        raise ValueError(f"Unsupported loss: {loss_name}")


def train(model: nn.Module, train_loader, val_loader, args, logger):
    ema = ModelEma(model, 0.9997)  # 0.9997^641 ≈ 0.82
    Sig = nn.Sigmoid()

    # Optimizer (true weight decay via add_weight_decay)
    parameters = add_weight_decay(model, args.weight_decay)
    optimizer = Adam(params=parameters, lr=args.lr, weight_decay=0.0)

    # Scheduler
    steps_per_epoch = len(train_loader)
    scheduler = lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, steps_per_epoch=steps_per_epoch, epochs=args.epochs, pct_start=0.2
    )

    # Loss
    criterion = build_criterion(args.loss)

    # Meters
    batch_time = AverageMeter("Time", ":4.2f")
    data_time = AverageMeter("Data", ":3.1f")
    loss_meter = AverageMeter("Loss", ":3.2f")
    map_meter = AverageMeter("mAP", ":3.1f")

    highest_mAP = 0.0
    scaler = GradScaler()

    for epoch in range(args.epochs):
        progress = ProgressMeter(
            steps_per_epoch, [batch_time, data_time, loss_meter, map_meter], prefix=f"Epoch: [{epoch}]"
        )
        model.train()
        end = time.time()

        for i, (inputs, target) in enumerate(train_loader):
            data_time.update(time.time() - end)
            inputs = inputs.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)

            with autocast():
                output = model(inputs).float()
                loss = criterion(output, target)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            # mAP (sigmoid on logits)
            cls_acc = mAP(target.detach().cpu().numpy(), Sig(output).detach().cpu().numpy())

            loss_meter.update(loss.item(), inputs.size(0))
            map_meter.update(cls_acc.item(), inputs.size(0))

            # timing
            batch_time.update(time.time() - end)
            end = time.time()
            if i % args.print_freq == 0:
                progress.display(i)

        scheduler.step()

        # Eval each epoch (EMA vs. regular)
        model.eval()
        mAP_reg, mAP_ema = validate(val_loader, model, ema)
        mAP_score = max(mAP_reg, mAP_ema)

        if mAP_score > highest_mAP:
            highest_mAP = mAP_score
            best_state = model.state_dict() if mAP_reg >= mAP_ema else ema.module.state_dict()
            torch.save(best_state, logger.get_checkpoint_path("best" + args.model_name))

        print(f"current_mAP = {mAP_score:.2f}, highest_mAP = {highest_mAP:.2f}\n")


@torch.no_grad()
def validate(val_loader, model: nn.Module, ema_model: ModelEma) -> Tuple[float, float]:
    Sig = nn.Sigmoid()
    preds_regular, preds_ema, targets = [], [], []

    for _, (inputs, target) in enumerate(val_loader):
        inputs = inputs.cuda(non_blocking=True)
        target = target  # keep on CPU for concat later
        with autocast():
            out_reg = model(inputs)
            out_ema = ema_model.module(inputs)

        preds_regular.append(Sig(out_reg).detach().cpu())
        preds_ema.append(Sig(out_ema).detach().cpu())
        targets.append(target.detach().cpu())

    mAP_reg = mAP(torch.cat(targets).numpy(), torch.cat(preds_regular).numpy())
    mAP_ema = mAP(torch.cat(targets).numpy(), torch.cat(preds_ema).numpy())
    print(f"mAP score regular {mAP_reg:.2f}, mAP score EMA {mAP_ema:.2f}")
    return mAP_reg, mAP_ema


def load_model_weights_pretrained(model: nn.Module, model_path: str) -> nn.Module:
    state = torch.load(model_path, map_location="cpu")
    for key in model.state_dict():
        if "num_batches_tracked" in key:
            continue
        p = model.state_dict()[key]
        if key in state.get("state_dict", {}):
            ip = state["state_dict"][key]
            if p.shape == ip.shape:
                p.data.copy_(ip.data)
            else:
                print(f"could not load layer: {key}, mismatch shape {p.shape} ,{ip.shape}")
        else:
            print(f"could not load layer: {key}, not in checkpoint")
    return model


def load_model_weights_finetune(model: nn.Module, model_path: str) -> nn.Module:
    state = torch.load(model_path, map_location="cpu")
    print("Trying to load model:", model_path)
    for key in model.state_dict():
        if "num_batches_tracked" in key:
            continue
        p = model.state_dict()[key]
        if key in state:
            ip = state[key]
            if p.shape == ip.shape:
                p.data.copy_(ip.data)
            else:
                print(f"could not load layer: {key}, mismatch shape {p.shape} ,{ip.shape}")
        else:
            print(f"could not load layer: {key}, not in checkpoint")
    return model


@torch.no_grad()
def validate_full(val_loader, model: nn.Module, args, analyze: bool = False, logger=None, classes=None):
    Sig = nn.Sigmoid()
    tp = fp = fn = tn = count = 0
    preds, targets = [], []
    model.eval()

    os.makedirs(os.path.join(getattr(logger, "visualize_directory", "vis"), args.model_name), exist_ok=True) \
        if (analyze and logger is not None) else None

    for i, (inputs, target) in enumerate(val_loader):
        target_gpu = target.cuda(non_blocking=True)
        with autocast():
            output = model(inputs.cuda(non_blocking=True))

        preds.append(Sig(output.cpu()))
        targets.append(target.cpu())
        output = Sig(output)

        if analyze and logger is not None and classes is not None:
            save_dir = os.path.join(logger.visualize_directory, args.model_name)
            os.makedirs(save_dir, exist_ok=True)
            image_name = os.path.join(save_dir, f"val_{i}.png")
            visualize(inputs[0].cpu(), classes, output[0].detach().cpu(), target[0].cpu(), image_name)

        pred = output.data.gt(args.thre).long()

        tp += (pred + target_gpu).eq(2).sum(dim=0)
        fp += (pred - target_gpu).eq(1).sum(dim=0)
        fn += (pred - target_gpu).eq(-1).sum(dim=0)
        tn += (pred + target_gpu).eq(0).sum(dim=0)
        count += inputs.size(0)

    p_c = [float(tp[i].float() / (tp[i] + fp[i]).float()) * 100.0 if tp[i] > 0 else 0.0 for i in range(len(tp))]
    r_c = [float(tp[i].float() / (tp[i] + fn[i]).float()) * 100.0 if tp[i] > 0 else 0.0 for i in range(len(tp))]
    f_c = [2 * p_c[i] * r_c[i] / (p_c[i] + r_c[i]) if tp[i] > 0 else 0.0 for i in range(len(tp))]

    mean_p_c = sum(p_c) / len(p_c) if p_c else 0.0
    mean_r_c = sum(r_c) / len(r_c) if r_c else 0.0
    mean_f_c = sum(f_c) / len(f_c) if f_c else 0.0

    p_o = tp.sum().float() / (tp + fp).sum().float() * 100.0 if (tp + fp).sum() > 0 else 0.0
    r_o = tp.sum().float() / (tp + fn).sum().float() * 100.0 if (tp + fn).sum() > 0 else 0.0
    f_o = 2 * p_o * r_o / (p_o + r_o) if (p_o + r_o) > 0 else 0.0

    print("--------------------------------------------------------------------")
    print(f" * P_C {mean_p_c:.2f} R_C {mean_r_c:.2f} F_C {mean_f_c:.2f} "
          f"P_O {p_o:.2f} R_O {r_o:.2f} F_O {f_o:.2f}")
    mAP_score = mAP(torch.cat(targets).numpy(), torch.cat(preds).numpy())
    print("mAP score:", mAP_score)


def visualize(img, classes, output, target, image_name):
    import matplotlib.pyplot as plt
    # ground-truth labels
    if target.sum() == 0:
        class_label = ["original"]
    else:
        idxs = (target == 1).nonzero().squeeze().tolist()
        if isinstance(idxs, int):
            idxs = [idxs]
        class_label = [classes[x] for x in idxs]

    # predictions (thresholded at 0.7)
    output = (output > 0.7).float()
    if output.sum() == 0:
        pred = ["original"]
    else:
        idxs = (output == 1).nonzero().squeeze().tolist()
        if isinstance(idxs, int):
            idxs = [idxs]
        pred = [classes[x] for x in idxs]

    plt.figure()
    plt.imshow(img.permute(1, 2, 0))
    plt.text(0, 10, str(pred), color="red", fontsize=10)
    plt.text(0, 1, str(class_label), color="green", fontsize=10)
    plt.axis("off")
    plt.savefig(image_name, bbox_inches="tight", pad_inches=0)
    plt.close()


if __name__ == "__main__":
    main()
