"""The focal and Dice losses used for the binary segmentation objective."""
import torch
from torch.nn import functional as F


def focal_loss(logits, target, gamma=2.0, alpha=0.5, ignore_index=255):
    num_classes = logits.shape[1]
    prediction = logits.transpose(0, 1).reshape(num_classes, -1).transpose(0, 1).contiguous()
    target = target.reshape(-1)
    valid = (target != ignore_index).view(-1, 1)
    target = torch.where(target == ignore_index, target.new_tensor(0), target)
    encoded = F.one_hot(target, num_classes=num_classes).type_as(prediction)
    probability = prediction.sigmoid()
    one_minus_pt = (1 - probability) * encoded + probability * (1 - encoded)
    focal_weight = (alpha * encoded + (1 - alpha) * (1 - encoded)) * one_minus_pt.pow(gamma)
    loss = F.binary_cross_entropy_with_logits(prediction, encoded, reduction='none') * focal_weight
    return (loss * valid).mean()


def dice_loss(logits, target, ignore_index=255):
    probability = logits.softmax(dim=1)
    num_classes = logits.shape[1]
    encoded = F.one_hot(target.clamp(0, num_classes - 1), num_classes=num_classes)
    valid = (target != ignore_index).long().reshape(target.shape[0], -1)
    total = 0
    for class_id in range(num_classes):
        prediction = probability[:, class_id].reshape(target.shape[0], -1)
        label = encoded[..., class_id].reshape(target.shape[0], -1)
        numerator = torch.sum(prediction * label * valid, dim=1) * 2 + 1
        denominator = torch.sum(prediction.pow(2) + label.pow(2), dim=1) + 1
        total += 1 - numerator / denominator
    return (total / num_classes).mean()


def segmentation_loss(logits, target):
    target = target.long()
    return 0.5 * focal_loss(logits, target) + 0.5 * dice_loss(logits, target)
