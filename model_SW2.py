import tensorflow as tf
import numpy as np
from typing import Any, Callable, Dict, Optional, Text, Union, Iterable
import inspect
from SW_attention_gai import BasicLayer, PatchMerging
from tensorflow.keras.layers import Dense, Dropout, Conv2D, LayerNormalization, GlobalAveragePooling1D
from SEmodule import Squeeze_excitation_layer


SEQUENCE_LENGTH = 196_608
BIN_SIZE = 128
TARGET_LENGTH = 896


class SoftPlus(tf.keras.layers.Layer):
    def __init__(self, name: Optional[str] = "softplus", **kwargs) -> None:
        super(SoftPlus, self).__init__(name=name, **kwargs)

    def call(self, input: tf.Tensor) -> tf.Tensor:
        return tf.nn.softplus(features=input, name=self.name)

    def get_config(self) -> Dict:
        config = super().get_config()
        return config

    def compute_output_shape(self, input_shape: tf.TensorShape) -> tf.TensorShape:
        return input_shape

class GELU(tf.keras.layers.Layer):
    def __init__(
        self, approximate: bool = True, name: Optional[str] = "gelu", **kwargs
    ) -> None:
        super(GELU, self).__init__(name=name, **kwargs)
        self.approximate = approximate
        self.supports_masking = True

    def call(self, input: tf.Tensor) -> tf.Tensor:
        return gelu(input, approximate=self.approximate)

    def get_config(self) -> Dict:
        config = {"approximate": self.approximate}
        base_config = super().get_config()
        return {**base_config, **config}

    def compute_output_shape(self, input_shape: tf.TensorShape) -> tf.TensorShape:
        return input_shape


def gelu(x: tf.Tensor, approximate: bool = True) -> tf.Tensor:
    return tf.nn.sigmoid(1.702 * x) * x
    
class Residual(tf.keras.Model):
    def __init__(self, module: tf.Module, **kwargs) -> None:
        super(Residual, self).__init__(**kwargs)
        self._module = module

    def __call__(self, inputs: tf.Tensor, training: bool) -> tf.Tensor:
        return inputs + self._module(inputs, training=training)

    def get_config(self) -> Dict:
        config = {"module": self._module}
        base_config = super().get_config()
        return {**base_config, **config}

    def compute_output_shape(self, input_shape: tf.TensorShape) -> tf.TensorShape:
        return input_shape

class SoftmaxPooling1D(tf.keras.Model):
    """Pooling operation with optional weights."""

    def __init__(
        self,
        pool_size: int = 2,
        per_channel: bool = False,
        w_init_scale: float = 0.0,
        name: str = "softmax_pooling",
        **kwargs,
    ) -> None:
        super(SoftmaxPooling1D, self).__init__(name=name, **kwargs)
        self._pool_size = pool_size
        self._per_channel = per_channel
        self._w_init_scale = w_init_scale
        self._logit_linear = None

    def _initialize(self, num_features: int) -> None:
        self._logit_linear = tf.keras.layers.Dense(
            units=num_features if self._per_channel else 1,
            use_bias=False,  # Softmax is agnostic to shifts.
            kernel_initializer=tf.keras.initializers.Identity(gain=self._w_init_scale),
        )

    def get_config(self) -> Dict:
        config = {
            "pool_size": self._pool_size,
            "per_channel": self._per_channel,
            "w_init_scale": self._w_init_scale,
        }
        base_config = super().get_config()
        return {**base_config, **config}

    def __call__(self, inputs: tf.Tensor) -> tf.Tensor:
        _, length, num_features = inputs.shape
        self._initialize(num_features)
        inputs = tf.reshape(
            inputs, (-1, length // self._pool_size, self._pool_size, num_features)
        )
        return tf.reduce_sum(
            inputs * tf.nn.softmax(self._logit_linear(inputs), axis=-2), 
            axis=-2)

def pooling_module(kind, pool_size):
    """Pooling module wrapper."""
    if kind == "attention":
        return SoftmaxPooling1D(pool_size=pool_size, per_channel=True, w_init_scale=2.0)
    elif kind == "max":
        return tf.keras.layers.MaxPool1D(pool_size=pool_size, padding="same")
    else:
        raise ValueError(f"Invalid pooling kind: {kind}.")


def exponential_linspace_int(start, end, num, divisible_by=1):
  """Exponentially increasing values of integers."""
  def _round(x):
    return int(np.round(x / divisible_by) * divisible_by)

  base = np.exp(np.log(end / start) / (num - 1))
  return [_round(start * base**i) for i in range(num)]


class TargetLengthCrop1D(tf.keras.Model):
    def __init__(self, target_length: int, name="target_length_crop", **kwargs):
        super(TargetLengthCrop1D, self).__init__(name=name, **kwargs)
        self._target_length = target_length

    # @tf.Module.with_name_scope
    def __call__(self, inputs):
        trim = (inputs.shape[-2] - self._target_length) // 2
        if trim < 0:
            raise ValueError("inputs longer than target length")

        return inputs[..., trim:-trim, :]

def accepts_is_training(module):
  return 'training' in list(inspect.signature(module.__call__).parameters)

class Sequential(tf.keras.Model):
  """snt.Sequential automatically passing is_training where it exists."""

  def __init__(self,
               layers: Optional[Union[Callable[[], Iterable[tf.keras.Model]],
                                      Iterable[Callable[..., Any]]]] = None,
               name: Optional[Text] = None):
    super().__init__(name=name)
    if layers is None:
      self._layers = []
    else:
      # layers wrapped in a lambda function to have a common namespace.
      if hasattr(layers, '__call__'):
        with tf.name_scope(name):
          layers = layers()
      self._layers = [layer for layer in layers if layer is not None]

  def __call__(self, inputs: tf.Tensor, training: bool, **kwargs):
    outputs = inputs
    for _, mod in enumerate(self._layers):
      if accepts_is_training(mod):
        outputs = mod(outputs, training=training, **kwargs)
      else:
        outputs = mod(outputs, **kwargs)
    return outputs


class Enformer(tf.keras.Model):
  """Main model."""

  def __init__(self,
               channels: int = 1536,
               num_transformer_layers: int = 11,
               num_heads: int = 8,
               pooling_type: str = 'attention',
               name: str = 'enformer'):
    
    super(Enformer, self).__init__(name=name)
    # pylint: disable=g-complex-comprehension,g-long-lambda,cell-var-from-loop
    heads_channels = {'human': 10}
    dropout_rate = 0.4
    assert channels % num_heads == 0, ('channels needs to be divisible '
                                       f'by {num_heads}')

    trunk_name_scope = tf.name_scope('trunk')
    trunk_name_scope.__enter__()

    # lambda is used in Sequential to construct the module under tf.name_scope.
    def conv_block(filters, width=1, w_init=None, name='conv_block', **kwargs):
      return Sequential([
          tf.keras.layers.BatchNormalization(scale=True,
                        center=True,
                        momentum=0.9,
                        gamma_initializer=tf.keras.initializers.Ones()
                        ),
          GELU(),
          tf.keras.layers.Conv1D(filters=filters, kernel_size=width, kernel_initializer=w_init, padding="same", **kwargs)
      ], name=name)
    
    filter_list = exponential_linspace_int(start=channels // 2, end=channels,
                                           num=6, divisible_by=64)
    
    stem = Sequential([
        tf.keras.layers.Conv1D(filters=channels // 2, kernel_size=15, padding="same"),
        Residual(conv_block(channels // 2, 1, name='pointwise_conv_block_stem')),
        pooling_module(pooling_type, pool_size=2),
    ], name='stem')

    stem_roseq = Sequential([
        tf.keras.layers.Conv1D(filters=channels // 2, kernel_size=15, padding="same"),
        Residual(conv_block(channels // 2, 1, name='pointwise_conv_block_roseq')),
        pooling_module(pooling_type, pool_size=2),
    ], name='stem_roseq')

    conv_tower = Sequential([
        Sequential([
            conv_block(num_filters, 5),
            Residual(conv_block(num_filters, 1, name='pointwise_conv_block_conv')),
            pooling_module(pooling_type, pool_size=2),
            ],
                   name=f'conv_tower_block_{i}')
        for i, num_filters in enumerate(filter_list)], name='conv_tower')

    conv_tower_roseq = Sequential([
        Sequential([
            conv_block(num_filters, 5),
            Residual(conv_block(num_filters, 1, name='pointwise_conv_block_conv')),
            pooling_module(pooling_type, pool_size=2),
            ],
                   name=f'conv_tower_block_{i}')
        for i, num_filters in enumerate(filter_list)], name='conv_tower')

    self.concat_x_roseq = Sequential([tf.keras.layers.Dense(channels)], name='concat_x_proseq')

    depths=[2, 2, 2, 2, 2, 2, 2, 2]
    num_heads=[16, 16, 16, 16, 8, 8, 8, 8]
    window_size = [192, 192, 384, 384, 768, 768, 1536, 1536]
    num_layers = len(depths)
    # 本次无初始化
    transformer = Sequential([BasicLayer(dim=int(768),
        depth=depths[i_layer],
        num_heads=num_heads[i_layer],
        window_size=window_size[i_layer],
        mlp_ratio=2.,
        qkv_bias=False, qk_scale=None,
        drop=0.4, attn_drop=0,
        drop_path_prob=0,
        norm_layer=LayerNormalization,
        downsample=None,
        use_checkpoint=None,
        prefix=f'layers{i_layer}') for i_layer in range(num_layers)])
    


    crop_final = TargetLengthCrop1D(TARGET_LENGTH, name='target_input')

    final_pointwise = Sequential([
        conv_block(channels * 2, 1),
        tf.keras.layers.Dropout(dropout_rate / 8),
        GELU()], name='final_pointwise')
    
    self._conv = Sequential([stem,
                            conv_tower],
                            name = 'conv_block_conv')

    self._conv_roseq = Sequential([stem_roseq,
                            conv_tower_roseq],
                            name = 'conv_block_roseq')
    
    self._trans = Sequential([transformer], name='trans_sw')

    self._trunk = Sequential([
                            crop_final,
                            final_pointwise],
                             name='trunk')

    trunk_name_scope.__exit__(None, None, None)

    with tf.name_scope('heads'):  
      self._heads = {
          head: Sequential(
            [tf.keras.layers.Dense(units=num_channels), SoftPlus()],
              name=f'head_{head}')
          for head, num_channels in heads_channels.items()
      }
    # pylint: enable=g-complex-comprehension,g-long-lambda,cell-var-from-loop

  @property
  def conv(self):
    return self._conv

  @property
  def conv_roseq(self):
    return self._conv_roseq

  @property
  def trunk(self):
    return self._trunk

  @property
  def heads(self):
    return self._heads

  def __call__(self, inputs: tf.Tensor, proseq_minus: tf.Tensor, proseq_plus: tf.Tensor, proseq_minus_plus: tf.Tensor,
               is_training: bool) -> Dict[str, tf.Tensor]:

    roseq = tf.concat([proseq_minus, proseq_plus, proseq_minus_plus], axis=-1)

    outputs = self.conv(inputs, training=is_training)
    out_roseq = self.conv_roseq(roseq, training=is_training)

    outputs = tf.concat([outputs, out_roseq], axis=-1)
    outputs = self.concat_x_roseq(outputs, training=is_training)

    outputs = self._trans(outputs, training=is_training)

    # outputs = tf.reshape(outputs, shape=[1, 1536, 768])

    outputs = self.trunk(outputs, training=is_training)

    return {
        head: head_module(outputs, training=is_training)
        for head, head_module in self.heads.items()
    }
