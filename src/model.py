"""U-Net model architecture"""

import tensorflow as tf
from tensorflow.keras import layers, models


def create_unet(input_shape=(256, 256, 1), num_classes=1):
    """
    Create U-Net model for binary segmentation
    
    Args:
        input_shape: Input image shape (height, width, channels)
        num_classes: Number of output classes (1 for binary)
    
    Returns:
        Compiled Keras model
    """
    inputs = layers.Input(input_shape)
    
    # Encoder blocks
    def encoder_block(x, filters):
        x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        skip = x
        x = layers.MaxPooling2D(2)(x)
        return x, skip
    
    # Decoder blocks
    def decoder_block(x, skip, filters):
        x = layers.UpSampling2D(2)(x)
        x = layers.Concatenate()([x, skip])
        x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        return x
    
    # Encoder
    e1, skip1 = encoder_block(inputs, 32)
    e2, skip2 = encoder_block(e1, 64)
    e3, skip3 = encoder_block(e2, 128)
    e4, skip4 = encoder_block(e3, 256)
    
    # Bottleneck
    bottleneck = layers.Conv2D(512, 3, padding='same', activation='relu')(e4)
    bottleneck = layers.BatchNormalization()(bottleneck)
    bottleneck = layers.Conv2D(512, 3, padding='same', activation='relu')(bottleneck)
    bottleneck = layers.BatchNormalization()(bottleneck)
    bottleneck = layers.Dropout(0.4)(bottleneck)
    
    # Decoder
    d1 = decoder_block(bottleneck, skip4, 256)
    d2 = decoder_block(d1, skip3, 128)
    d3 = decoder_block(d2, skip2, 64)
    d4 = decoder_block(d3, skip1, 32)
    
    # Output layer
    outputs = layers.Conv2D(num_classes, 1, activation='sigmoid')(d4)
    
    model = models.Model(inputs, outputs, name='U-Net')
    
    return model
