"""Custom loss functions for segmentation"""

import tensorflow as tf


def dice_loss(y_true, y_pred):
    """
    Dice coefficient loss for segmentation
    
    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
    
    Returns:
        Dice loss value
    """
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    dice_score = 2.0 * intersection / (union + 1e-5)
    return 1.0 - dice_score


def dice_coefficient(y_true, y_pred):
    """
    Dice coefficient metric
    
    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
    
    Returns:
        Dice coefficient value
    """
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    return 2.0 * intersection / (union + 1e-5)


def jaccard_loss(y_true, y_pred):
    """
    Jaccard (IoU) loss for segmentation
    
    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
    
    Returns:
        Jaccard loss value
    """
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    jaccard_score = intersection / (union + 1e-5)
    return 1.0 - jaccard_score


def combined_loss(y_true, y_pred, alpha=0.5, beta=0.5):
    """
    Combined Dice + Binary Cross-Entropy loss
    
    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
        alpha: Weight for Dice loss
        beta: Weight for BCE loss
    
    Returns:
        Combined loss value
    """
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    bce = tf.reduce_mean(bce)
    
    dice = dice_loss(y_true, y_pred)
    
    return alpha * dice + beta * bce


def focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25):
    """
    Focal loss for handling class imbalance
    
    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
        gamma: Focusing parameter
        alpha: Weighting factor
    
    Returns:
        Focal loss value
    """
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
    
    bce = -y_true * tf.math.log(y_pred) - (1 - y_true) * tf.math.log(1 - y_pred)
    
    pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
    focal_weight = tf.pow(1 - pt, gamma)
    
    focal = alpha * focal_weight * bce
    
    return tf.reduce_mean(focal)


def tversky_loss(y_true, y_pred, alpha=0.5, beta=0.5):
    """
    Tversky loss for better control of false positives and negatives
    
    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
        alpha: Weight for false positives
        beta: Weight for false negatives
    
    Returns:
        Tversky loss value
    """
    true_pos = tf.reduce_sum(y_true * y_pred)
    false_pos = tf.reduce_sum(y_pred * (1 - y_true))
    false_neg = tf.reduce_sum((1 - y_pred) * y_true)
    
    tversky_score = true_pos / (true_pos + alpha * false_pos + beta * false_neg + 1e-5)
    
    return 1.0 - tversky_score
