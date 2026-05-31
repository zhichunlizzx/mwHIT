from typing import Optional, Callable, List, Any

import numpy as np
from einops import rearrange
import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, Conv2D, LayerNormalization, GlobalAveragePooling1D

def drop_path(inputs, drop_prob, is_training):
    if (not is_training) or (drop_prob == 0.):
        return inputs
    # Compute keep_prob
    keep_prob = 1.0 - drop_prob

    # Compute drop_connect tensor
    random_tensor = keep_prob
    shape = (tf.shape(inputs)[0],) + (1,) * \
        (len(tf.shape(inputs)) - 1)
    # 生成一个[C, 1,...dim-1个1, 1]的随机均匀分布的matrix
    # 下边两句相当于torch.bernoulli
    random_tensor += tf.random.uniform(shape, dtype=inputs.dtype)
    # 向下取整，变成0和1组成的matrix,True or False
    binary_tensor = tf.floor(random_tensor)
    # 先稍微放大，然后取值
    output = tf.math.divide(inputs, keep_prob) * binary_tensor
    return output


class DropPath(tf.keras.layers.Layer):
    """
    若x为输入的张量,其通道为[B,C,H,W],
    那么drop_path的含义为在一个Batch_size中,
    随机有drop_prob的样本,不经过主干,而直接由分支进行恒等映射
    """
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def call(self, x, training=None):
        return drop_path(x, self.drop_prob, training)


# class Permute(tf.keras.layers.Layer):
#     """This module returns a view of the tensor input with its dimensions permuted.

#     Args:
#         dims (List[int]): The desired ordering of dimensions
#     """

#     def __init__(self, dims) -> None:
#         super().__init__()
#         self.dims = dims

#     def forward(self, x: Tensor) -> Tensor:
#         return torch.permute(x, self.dims)


class Mlp(tf.keras.layers.Layer):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=tf.keras.layers.ReLU, drop=0., prefix=''):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = Dense(hidden_features, name=f'{prefix}/mlp/fc1')
        self.act1 = act_layer()
        self.fc2 = Dense(out_features, name=f'{prefix}/mlp/fc2')
        self.drop1 = Dropout(drop)
        self.drop2 = Dropout(drop)

    def call(self, x):
        x = self.fc1(x)
        # x = tf.keras.activations.gelu(x)
        # x = self.act1(x)
        x = self.drop1(x)
        x = tf.nn.relu(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


def window_partition(x, window_size):
    """
    Args:
        x: (B, L, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, C)
    """
    B, L, C = x.get_shape().as_list()
    x = tf.reshape(x, shape=[B, L // window_size, window_size, C])
    x = tf.transpose(x, perm=[0, 1, 2, 3])
    windows = tf.reshape(x, shape=[-1, window_size, C])
    return windows


def window_reverse(windows, window_size, L, C):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        L (int): Sequence length

    Returns:
        x: (B, L, C)
    """
    B = int(windows.shape[0] / (L / window_size))
    x = tf.reshape(windows, shape=[-1, L // window_size, window_size, C])
    x = tf.transpose(x, perm=[0, 1, 2, 3])
    x = tf.reshape(x, shape=[B, L, C])
    return x

def relative_shift(x):
  """Shift the relative logits like in TransformerXL."""
  # We prepend zeros on the final timescale dimension.
  to_pad = tf.zeros_like(x[..., :1])
  x = tf.concat([to_pad, x], -1)
  _, num_heads, t1, t2 = x.shape
  x = tf.reshape(x, [-1, num_heads, t2, t1])
  x = tf.slice(x, [0, 0, 1, 0], [-1, -1, -1, -1])
  x = tf.reshape(x, [-1, num_heads, t1, t2 - 1])
  x = tf.slice(x, [0, 0, 0, 0], [-1, -1, -1, (t2 + 1) // 2])
  return x


# Available feature functions:
def get_positional_feature_function(name):
  """Returns positional feature functions."""
  available = {
      'positional_features_exponential': positional_features_exponential,
      'positional_features_central_mask': positional_features_central_mask,
      'positional_features_gamma': positional_features_gamma,
      'positional_features_cosine': positional_features_cosine,
      'positional_features_linear_masks': positional_features_linear_masks,
      'positional_features_sin_cos': positional_features_sin_cos,
  }
  if name not in available:
    raise ValueError(f'Function {name} not available in {available.keys()}')
  return available[name]


def positional_features_all(positions: tf.Tensor,
                            feature_size: int,
                            seq_length: Optional[int] = None,
                            bin_size: Optional[int] = None,
                            feature_functions: Optional[List[str]] = None,
                            symmetric=False):
  """Compute relative positional encodings/features.

  Each positional feature function will compute/provide the same fraction of
  features, making up the total of feature_size.

  Args:
    positions: Tensor of relative positions of arbitrary shape.
    feature_size: Total number of basis functions.
    seq_length: Sequence length denoting the characteristic length that
      the individual positional features can use. This is required since the
      parametrization of the input features should be independent of `positions`
      while it could still require to use the total number of features.
    bin_size: Bin sized used to partition the sequence. This can be used to
      compute features on the absolute scale relative to the genome.
    feature_functions: List of different feature functions to use. Each function
      will take as argument: positions, sequence length and number of features
      to compute.
    symmetric: If True, the resulting features will be symmetric across the
      relative position of 0 (i.e. only absolute value of positions will
      matter). If false, then both the symmetric and asymmetric version
      (symmetric multiplied by sign(positions)) of the features will be used.

  Returns:
    Tensor of shape: `positions.shape + (feature_size,)`.
  """
  if feature_functions is None:
    feature_functions = ['positional_features_exponential',
                         'positional_features_central_mask',
                         'positional_features_gamma']
  num_components = len(feature_functions)  # 1 per each basis function
  if not symmetric:
    num_components = 2 * num_components

  # For now, we do not allow odd sized embeddings.
  if feature_size % num_components != 0:
    raise ValueError(
        f'feature_size has to be divisible by {num_components}')

  feature_functions = [get_positional_feature_function(f)
                       for f in feature_functions]
  num_basis_per_class = feature_size // num_components
  embeddings = tf.concat([f(tf.abs(positions), num_basis_per_class,
                            seq_length, bin_size)
                          for f in feature_functions],
                         axis=-1)
  if not symmetric:
    embeddings = tf.concat([embeddings,
                            tf.sign(positions)[..., tf.newaxis] * embeddings],
                           axis=-1)
  tf.TensorShape(embeddings.shape).assert_is_compatible_with(
      positions.shape + [feature_size])
  return embeddings


def _prepend_dims(x, num_dims):
  return tf.reshape(x, shape=[1] * num_dims + x.shape)


def positional_features_exponential(positions: tf.Tensor,
                                    feature_size: int,
                                    seq_length: Optional[int] = None,
                                    bin_size: Optional[int] = None,
                                    min_half_life: Optional[float] = 3.0):
  """Create exponentially decaying positional weights.

  Args:
    positions: Position tensor (arbitrary shape).
    feature_size: Number of basis functions to use.
    seq_length: Sequence length.
    bin_size: (unused). See `positional_features_all`.
    min_half_life: Smallest exponential half life in the grid of half lives.

  Returns:
    A Tensor with shape [2 * seq_length - 1, feature_size].
  """
  del bin_size  # Unused.
  if seq_length is None:
    seq_length = tf.reduce_max(tf.abs(positions)) + 1
  # Grid of half lifes from [3, seq_length / 2] with feature_size
  # distributed on the log scale.
  seq_length = tf.cast(seq_length, dtype=tf.float32)
  max_range = tf.math.log(seq_length) / tf.math.log(2.0)
  half_life = tf.pow(2.0, tf.linspace(min_half_life, max_range, feature_size))
  half_life = _prepend_dims(half_life, positions.shape.rank)
  positions = tf.abs(positions)
  outputs = tf.exp(-tf.math.log(2.0) / half_life * positions[..., tf.newaxis])
  tf.TensorShape(outputs.shape).assert_is_compatible_with(
      positions.shape + [feature_size])
  return outputs


def positional_features_central_mask(positions: tf.Tensor,
                                     feature_size: int,
                                     seq_length: Optional[int] = None,
                                     bin_size: Optional[int] = None):
  """Positional features using a central mask (allow only central features)."""
  del seq_length  # Unused.
  del bin_size  # Unused.
  center_widths = tf.pow(2.0, tf.range(1, feature_size + 1, dtype=tf.float32))
  center_widths = center_widths - 1
  center_widths = _prepend_dims(center_widths, positions.shape.rank)
  outputs = tf.cast(center_widths > tf.abs(positions)[..., tf.newaxis],
                    tf.float32)
  tf.TensorShape(outputs.shape).assert_is_compatible_with(
      positions.shape + [feature_size])
  return outputs


def gamma_pdf(x, concentration, rate):
  """Gamma probability distribution function: p(x|concentration, rate)."""
  log_unnormalized_prob = tf.math.xlogy(concentration - 1., x) - rate * x
  log_normalization = (tf.math.lgamma(concentration) -
                       concentration * tf.math.log(rate))
  return tf.exp(log_unnormalized_prob - log_normalization)


def positional_features_gamma(positions: tf.Tensor,
                              feature_size: int,
                              seq_length: Optional[int] = None,
                              bin_size: Optional[int] = None,
                              stddev=None,
                              start_mean=None):
  """Positional features computed using the gamma distributions."""
  del bin_size  # Unused.
  if seq_length is None:
    seq_length = tf.reduce_max(tf.abs(positions)) + 1
  if stddev is None:
    stddev = seq_length / (2 * feature_size)
  if start_mean is None:
    start_mean = seq_length / feature_size
  mean = tf.linspace(start_mean, seq_length, num=feature_size)
  mean = _prepend_dims(mean, positions.shape.rank)
  concentration = (mean / stddev)**2
  rate = mean / stddev**2
  probabilities = gamma_pdf(
      tf.abs(tf.cast(positions, dtype=tf.float32))[..., tf.newaxis],
      concentration, rate)
  probabilities += 1e-8  # To ensure numerical stability.
  outputs = probabilities / tf.reduce_max(probabilities)
  tf.TensorShape(outputs.shape).assert_is_compatible_with(
      positions.shape + [feature_size])
  return outputs


def positional_features_cosine(positions: tf.Tensor,
                               feature_size: int,
                               seq_length: Optional[int] = None,
                               bin_size: Optional[int] = None):
  """Cosine positional features."""
  del bin_size  # Unused.
  del seq_length  # Unused.
  periodicity = 1.25 * tf.pow(2.0, tf.range(0, feature_size, dtype=tf.float32))
  periodicity = _prepend_dims(periodicity, positions.shape.rank)

  outputs = tf.math.cos(2 * np.pi * positions[..., tf.newaxis] / periodicity)
  tf.TensorShape(outputs.shape).assert_is_compatible_with(
      positions.shape + [feature_size])
  return outputs


def positional_features_linear_masks(positions: tf.Tensor,
                                     feature_size: int,
                                     seq_length: Optional[int] = None,
                                     bin_size: Optional[int] = None):
  """Exponentially increasing point focuses."""
  del bin_size  # Unused.
  del seq_length  # Unused.
  distances = tf.range(0, feature_size, dtype=tf.float32)
  distances = _prepend_dims(distances, positions.shape.rank)
  outputs = tf.cast(distances == tf.abs(positions[..., tf.newaxis]),
                    dtype=tf.float32)

  tf.TensorShape(outputs.shape).assert_is_compatible_with(
      positions.shape + [feature_size])
  return outputs


def positional_features_sin_cos(positions: tf.Tensor,
                                feature_size: int,
                                seq_length: Optional[int] = None,
                                bin_size: Optional[int] = None,
                                max_time=10000.0):
  """Sine/cosine positional encodings."""
  del bin_size  # Unused.
  del seq_length  # Unused.
  if feature_size % 2 != 0:
    raise ValueError('feature_size needs to be divisible by 2.')
  i = tf.range(0, feature_size, 2, dtype=tf.float32)
  i = _prepend_dims(i, positions.shape.rank)

  # Concat sines and cosines and return.
  outputs = tf.concat([
      tf.sin(positions[..., tf.newaxis] / max_time**(i / feature_size)),
      tf.cos(positions[..., tf.newaxis] / max_time**(i / feature_size))], -1)

  tf.TensorShape(outputs.shape).assert_is_compatible_with(
      positions.shape + [feature_size])
  return outputs

class MultiheadAttention(tf.keras.Model):
  """Multi-head attention."""

  def __init__(self,
               value_size: int,
               key_size: int,
               num_heads: int,
               scaling: bool = True,
               attention_dropout_rate: float = 0.1,
               relative_positions: bool = False,
               relative_position_symmetric: bool = False,
               relative_position_functions: Optional[List[str]] = None,
               num_relative_position_features: Optional[int] = None,
               positional_dropout_rate: float = 0.1,
               zero_initialize: bool = True,
               initializer: Optional[tf.keras.initializers.Initializer] = None,
               name: str = None):
    
    super().__init__(name=name)
    self._value_size = value_size
    self._key_size = key_size
    self._num_heads = num_heads
    self._attention_dropout_rate = attention_dropout_rate
    self._scaling = scaling
    self._relative_positions = relative_positions
    self._relative_position_symmetric = relative_position_symmetric
    self._relative_position_functions = relative_position_functions
    if num_relative_position_features is None:
      # num_relative_position_features needs to be divisible by the number of
      # relative positional functions *2 (for symmetric & asymmetric version).
      divisible_by = 2 * len(self._relative_position_functions)
      self._num_relative_position_features = (
          (self._value_size // divisible_by) * divisible_by)
    else:
      self._num_relative_position_features = num_relative_position_features
    self._positional_dropout_rate = positional_dropout_rate

    self._initializer = initializer
    if self._initializer is None:
      self._initializer = tf.keras.initializers.VarianceScaling(scale=2.0)
      

    key_proj_size = self._key_size * self._num_heads
    embedding_size = self._value_size * self._num_heads

    self._q_layer = tf.keras.layers.Dense(
        key_proj_size,
        use_bias=False,
        kernel_initializer=self._initializer
        )
    self._k_layer = tf.keras.layers.Dense(
        key_proj_size,
        use_bias=False,
        kernel_initializer=self._initializer
        )
    self._v_layer = tf.keras.layers.Dense(
        key_proj_size,
        use_bias=False,
        kernel_initializer=self._initializer
        )

    w_init = tf.keras.initializers.Zeros() if zero_initialize else self._initializer
    self._embedding_layer = tf.keras.layers.Dense(
        embedding_size,
        kernel_initializer=w_init
        )

    # Create additional layers if using relative positions.
    if self._relative_positions:
      self._r_k_layer = tf.keras.layers.Dense(
          key_proj_size,
          use_bias=False,
          kernel_initializer=self._initializer
          )
      self._r_w_bias = tf.Variable(
          self._initializer([1, self._num_heads, 1, self._key_size],
                            dtype=tf.float32),
          name='r_w_bias'
          )
      self._r_r_bias = tf.Variable(
          self._initializer([1, self._num_heads, 1, self._key_size],
                            dtype=tf.float32),
          name='r_r_bias'
          )
  '''
  def _multihead_output(self, linear, inputs):
    """Applies a standard linear to inputs and returns multihead output."""
    """
    T: seq length
    K: q/k length
    V: v length
    """
    output = snt.BatchApply(linear)(inputs)  # [B, T, H * KV]
    num_kv_channels = output.shape[-1] // self._num_heads
    # Split H * Channels into separate axes.
    output = snt.reshape(output,
                         output_shape=[-1, self._num_heads, num_kv_channels])
    # [B, T, H, KV] -> [B, H, T, KV]
    return tf.transpose(output, [0, 2, 1, 3])
  '''

  def __call__(self,
               inputs,
               mask=None,
               is_training=False):
    # Initialise the projection layers.
    embedding_size = self._value_size * self._num_heads
    B_, N, C = inputs.get_shape().as_list()
    seq_len = inputs.shape[1]

    # Compute q, k and v as multi-headed projections of the inputs.
    # T: channel
    # N: seq length
    q = self._q_layer(inputs)  # [B, H, T, K] 应该是 [B, N, H * K]
    k = self._k_layer(inputs)  # [B, H, T, K]
    v = self._v_layer(inputs)  # [B, H, T, V]
    # print(q.shape)

    q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self._num_heads), (q, k, v))
    # print(q.shape)

    # Scale the query by the square-root of key size.
    if self._scaling:
      q *= self._key_size**-0.5

    if self._relative_positions:
      # For relative positions, we project positions to form relative keys.
      distances = tf.range(-seq_len + 1, seq_len, dtype=tf.float32)[tf.newaxis]
      positional_encodings = positional_features_all(
          positions=distances,
          feature_size=self._num_relative_position_features,
          seq_length=seq_len,
          feature_functions=self._relative_position_functions,
          symmetric=self._relative_position_symmetric)
      # [1, 2T-1, Cr]

      if is_training:
        positional_encodings = tf.nn.dropout(
            positional_encodings, rate=self._positional_dropout_rate)

      # [1, H, 2T-1, K]
      r_k = self._r_k_layer(positional_encodings)
      r_k = rearrange(r_k, 'b n (h d) -> b h n d', h = self._num_heads)

      # print(r_k.shape)
      # Add shifted relative logits to content logits.
      # [B, H, T', T]
      content_logits = tf.matmul(q + self._r_w_bias, k, transpose_b=True)
      # [B, H, T', 2T-1]
      relative_logits = tf.matmul(
          q + self._r_r_bias, r_k, transpose_b=True)
      #  [B, H, T', T]
      relative_logits = relative_shift(relative_logits)
      logits = content_logits + relative_logits
    else:
      # [B, H, T', T]
      logits = tf.matmul(q, k, transpose_b=True)

    if mask is not None:
        nW = mask.get_shape()[0]
        # [B_, H, N, N] -> [B, nW, H, N, N]
        logits = tf.reshape(logits, shape=[-1, nW, self._num_heads, N, N]) + tf.cast(
            tf.expand_dims(tf.expand_dims(mask, axis=1), axis=0), logits.dtype)
        # [B, nW, H, N, N] -> [B_, H, N, N]
        logits = tf.reshape(logits, shape=[-1, self._num_heads, N, N])
        weights = tf.nn.softmax(logits, axis=-1)
    else:
        weights = tf.nn.softmax(logits)
    # weights = tf.nn.softmax(logits)

    # Dropout on the attention weights.
    if is_training:
      weights = tf.nn.dropout(weights, rate=self._attention_dropout_rate)

    # Transpose and reshape the output.
    output = tf.matmul(weights, v)  # [B, H, T', V]
    output_transpose = tf.transpose(output, [0, 2, 1, 3])  # [B, T', H, V]

    # Final linear layer.
    # attended_inputs = snt.reshape(
    #     output_transpose, output_shape=[embedding_size], preserve_dims=2)
    attended_inputs = rearrange(output_transpose, 'b t h v -> b t (h v)')
    output = self._embedding_layer(attended_inputs)

    return output

class SwinTransformerBlock1D(tf.keras.layers.Layer):
    """ Swin Transformer Block.

    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0.4, attn_drop=0., drop_path_prob=0.,
                 act_layer=tf.keras.layers.ReLU, norm_layer=LayerNormalization, use_checkpoint=False, prefix=''):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.use_checkpoint = use_checkpoint

        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"
        self.prefix = prefix

        self.norm1 = norm_layer(axis=-1, scale=True, center=True, gamma_initializer=tf.keras.initializers.Ones(), name=f'{self.prefix}/norm1')
        self.attn = MultiheadAttention(value_size=self.dim // self.num_heads,
                                    initializer=None,
                                    key_size=64,
                                    num_heads=self.num_heads,
                                    num_relative_position_features=self.dim // self.num_heads,
                                    positional_dropout_rate=0.01,
                                    relative_position_functions=[
                                    'positional_features_exponential',
                                    'positional_features_central_mask',
                                    'positional_features_gamma'],
                                    relative_positions=True,
                                    scaling=True,
                                    zero_initialize=True,
                                    attention_dropout_rate=0.05)
        self.drop_path = DropPath(
            drop_path_prob if drop_path_prob > 0. else 0.)

        self.drop_path_2 = DropPath(
            drop_path_prob if drop_path_prob > 0. else 0.)
        self.norm2 = norm_layer(axis=-1, scale=True, center=True, gamma_initializer=tf.keras.initializers.Ones(), name=f'{self.prefix}/norm2')
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.drop = Dropout(drop)
        # out_features(out dim) = in_features，维持transformer输出维度不变的特性 
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                       act_layer=act_layer, drop=drop, prefix=self.prefix)


    def compute_attn_mask(self, L, window_size, shift_size):
        Lp = int(np.ceil(L / window_size)) * window_size
        img_mask = np.zeros((1, Lp, 1))  # 1 Lp 1
        pad_size = int(Lp - L)
        if (pad_size == 0) or (pad_size + shift_size == window_size):
            segs = (slice(-window_size), slice(-window_size, -
                    shift_size), slice(-shift_size, None))
        elif pad_size + shift_size > window_size:
            seg1 = int(window_size * 2 - L + shift_size)
            segs = (slice(-seg1), slice(-seg1, -window_size),
                    slice(-window_size, -shift_size), slice(-shift_size, None))
        elif pad_size + shift_size < window_size:
            seg1 = int(window_size * 2 - L + shift_size)
            segs = (slice(-window_size), slice(-window_size, -seg1),
                    slice(-seg1, -shift_size), slice(-shift_size, None))
        cnt = 0
        for d in segs:
            img_mask[:, d, :] = cnt
            cnt += 1
        img_mask = tf.convert_to_tensor(img_mask)
        mask_windows = window_partition(img_mask, window_size)  # nW, ws, 1
        mask_windows = tf.reshape(
                    mask_windows, shape=[-1, window_size]) # nW, ws
        attn_mask = tf.expand_dims(
                    mask_windows, axis=1) - tf.expand_dims(mask_windows, axis=2)
        attn_mask = tf.cast(attn_mask, tf.float32)
        attn_mask = tf.where(attn_mask != 0, -100.0, attn_mask)
        attn_mask = tf.where(attn_mask == 0, 0.0, attn_mask)
        
        # attn_mask = tf.Variable(
        #             initial_value=attn_mask, trainable=False, name=f'{self.prefix}/attn_mask')
                
        return attn_mask


    def forward_part1(self, x):
        B, L, C = x.get_shape().as_list()
        if self.shift_size > 0:
            mask_matrix = self.compute_attn_mask(L, self.window_size, self.shift_size)
        else:
            mask_matrix = None
        window_size, shift_size = self.window_size, self.shift_size
        x = self.norm1(x)

        # pad feature maps to multiples of window size
        pad_l = 0
        pad_r = (window_size - L % window_size) % window_size
        x = tf.pad(x, [[0, 0], [pad_l, pad_r], [0, 0]])
        _, Lp, _ = x.get_shape().as_list()
        
        # cyclic shift
        if shift_size > 0:
            shifted_x = tf.roll(x, shift=-shift_size, axis=(1))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None
        
        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # B*nW, Wl, C

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask)  # B*nW, Wl, C
        
        # merge windows
        attn_windows = tf.reshape(
            attn_windows, shape=[-1, self.window_size, C])
        # attn_windows = attn_windows.view(-1, *(window_size, C))
        shifted_x = window_reverse(
            attn_windows, window_size, Lp, C)  # B D' H' W' C
        
        # reverse cyclic shift
        if shift_size > 0:
            x = tf.roll(shifted_x, shift=shift_size, axis=(1))
        else:
            x = shifted_x

        if pad_r > 0:
            x = x[:, :L, :]
        return x

    def forward_part2(self, x):
        return self.drop_path_2(self.mlp(self.norm2(x)))

    def call(self, x):
        """ Forward function.

        Args:
            x: Input feature, tensor size (B, D, H, W, C).
            mask_matrix: Attention mask for cyclic shift.
        """

        shortcut = x

        x = self.forward_part1(x)

        x = shortcut + self.drop_path(x)
        x = self.drop(x)
        x = x + self.forward_part2(x)


        return x


class PatchMerging(tf.keras.layers.Layer):
    """ Patch Merging Layer

    Args:
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, norm_layer=LayerNormalization, prefix=''):
        super().__init__()
        self.dim = dim
        self.reduction = Dense(2 * dim, use_bias=False, name=f'{prefix}/downsample/reduction')
        self.norm = norm_layer(axis=-1, scale=True, center=True, name=f'{prefix}/downsample/norm')

    def call(self, x):
        """ Forward function.

        Args:
            x: Input feature, tensor size (B, L, C).
        """
        B, L, C = x.shape

        # padding
        pad_input = (L % 2 == 1)
        if pad_input:
            # x = F.pad(x, (0, 0, 0, L % 2))
            x = tf.pad(x, [[0, 0], [0, L % 2], [0, 0]])

        # 合并两个patch啊, 是不是合并4个更好;
        x0 = x[:, 0::2, :]  # B L/2 C
        x1 = x[:, 1::2, :]  # B L/2 C
        x = tf.concat([x0, x1], axis=-1)  # B L/2 2*C
        x = self.norm(x)
        x = self.reduction(x)

        return x

class BasicLayer(tf.keras.layers.Layer):
    """ A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of feature channels
        depth (int): Depths of this stage.
        num_heads (int): Number of attention head.
        window_size (int): Local window size. Default: 7.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        dim: channel
        input_resolution: 输入数据的维度
        depth: 每个block中swin-transformer的个数。
        num_heads: number heads
        window_size: window size
        mlp_ratio: 决定隐含层神经元个数
        qkb_bias:计算qkv时,mlp是否使用bias
        qkv_scale:qkv之间的计算中,是否缩放或者增大(乘以常数qkv_scale)
        drop: drop的rate
        attn_drop: attn drop rate
        drop_path_prob: drop path(结构随机失效) rate
        norm_layer:提前定义好的对象,batchnorm或者layernorm
        downsample:在最后一层之前都要进行PatchMerging
        use_checkpoint:是否使用训练好的参数吧
        prefix:
    """

    def __init__(self,
                 dim,
                 depth,
                 num_heads,
                 window_size=7,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path_prob=0.,
                 norm_layer=LayerNormalization,
                 downsample=None,
                 use_checkpoint=False,
                 prefix=''):
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 8
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = tf.keras.Sequential([
            SwinTransformerBlock1D(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if ((i % 2 == 0) or window_size==1536) else self.shift_size, # 双数shift，单数不shift
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path_prob=drop_path_prob[i] if isinstance(
                    drop_path_prob, list) else drop_path_prob,
                norm_layer=norm_layer,
                use_checkpoint=use_checkpoint,
                prefix=prefix
            )
            for i in range(depth)])

        self.downsample = downsample
        if self.downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)

    def call(self, x):
        """ Forward function.

        Args:
            x: Input feature, tensor size (B, L, C).
        """
        # calculate attention mask for SW-MSA

        B, L, C = x.get_shape().as_list()
        x = self.blocks(x)
        
        if self.downsample is not None:
            x = self.downsample(x)
        
        return x

def main():
    depths=[2, 2, 4, 4]
    num_heads=[8, 8, 8, 8]
    num_layers = len(depths)

    model = tf.keras.Sequential([BasicLayer(dim=int(768 * 2 ** i_layer),
        depth=depths[i_layer],
        num_heads=num_heads[i_layer],
        window_size=24,
        mlp_ratio=2.,
        qkv_bias=False, qk_scale=None,
        drop=0., attn_drop=0.,
        drop_path_prob=0.1,
        norm_layer=LayerNormalization,
        downsample=PatchMerging if (
            i_layer < num_layers - 1) else None,
        use_checkpoint=None,
        prefix=f'layers{i_layer}') for i_layer in range(num_layers)])

    inputs = tf.random.normal([1, 1536, 768])
    outputs = model(inputs)
    print(outputs)
    model.summary()


if __name__ == '__main__':
    main()