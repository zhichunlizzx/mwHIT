import tensorflow as tf
import numpy as np
import os


class Squeeze_excitation_layer(tf.keras.Model):
    def __init__(self, in_channels, se_ratio=0.25):
    	# filter_sq 是 Excitation 中第一个卷积过程中卷积核的个数
        super().__init__()
        squeezed_channels = max(int(in_channels * se_ratio), 1)
        self.avepool = tf.keras.layers.GlobalAveragePooling1D()
        self.dense = tf.keras.layers.Dense(squeezed_channels)
        self.relu = tf.keras.layers.Activation('relu')
        self.sigmoid = tf.keras.layers.Activation('sigmoid')
        self.dense2 = tf.keras.layers.Dense(in_channels)

    def call(self, inputs):
        squeeze = self.avepool(inputs)
        excitation = self.dense(squeeze)
        excitation = self.relu(excitation)
        excitation = self.dense2(excitation)
        excitation = self.sigmoid(excitation)
        excitation = tf.keras.layers.Reshape((1, inputs.shape[-1]))(excitation)

        scale = inputs * excitation

        return scale


# if __name__ == '__main__':
    
#     SE = Squeeze_excitation_layer(16)
#     inputs = np.zeros((1, 1536, 768), dtype=np.float32)
#     print(SE(inputs).shape)

    # 其实是对一个位点所有channel的全局注意力
    # 换换倒数一二维的位置，算一下位点的全局注意力呢？
