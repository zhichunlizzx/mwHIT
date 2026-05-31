import random
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tqdm import tqdm
import numpy as np

import json
import functools
from model_SW2 import Enformer
import time
from einops import rearrange
from scipy.stats import pearsonr, spearmanr
os.environ["CUDA_VISIBLE_DEVICES"] = '0'
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
'''
load_data
'''


def get_metadata(organism):
    # Keys:
    # num_targets, train_seqs, valid_seqs, test_seqs, seq_length,
    # pool_width, crop_bp, target_length
    path = os.path.join(organism_path(organism), 'statistics.json')
    with tf.io.gfile.GFile(path, 'r') as f:
        return json.load(f)


def tfrecord_files(organism, subset):
    # Sort the values by int(*).
    return sorted(tf.io.gfile.glob(os.path.join(
        organism_path(organism), 'tfrecords', f'{subset}-*.tfr'
    )), key=lambda x: int(x.split('-')[-1].split('.')[0]))


def deserialize(serialized_example, metadata):
    feature_map = {
        'sequence': tf.io.FixedLenFeature([], tf.string),
        'pro-seq-minus': tf.io.FixedLenFeature([], tf.string),
        'pro-seq-plus': tf.io.FixedLenFeature([], tf.string),
        'pro-seq-minus-plus': tf.io.FixedLenFeature([], tf.string),
        'target': tf.io.FixedLenFeature([], tf.string)
    }
    example = tf.io.parse_example(serialized_example, feature_map)
    # print(example)
    # 将字符串解析为数值变量
    sequence = tf.io.decode_raw(example['sequence'], tf.bool)
    # [] --> [seq_length, 4]
    # 所以这里的4指的是ATCG?
    sequence = tf.reshape(sequence, (metadata['seq_length'], 4))
    sequence = tf.cast(sequence, tf.float32)

    proseq_minus = tf.io.decode_raw(example['pro-seq-minus'], tf.float16)
    proseq_minus = tf.reshape(proseq_minus, (metadata['proseq_length'], metadata['num_proseq']))
    proseq_minus = tf.cast(proseq_minus, tf.float32)

    proseq_plus = tf.io.decode_raw(example['pro-seq-plus'], tf.float16)
    proseq_plus = tf.reshape(proseq_plus, (metadata['proseq_length'], metadata['num_proseq']))
    proseq_plus = tf.cast(proseq_plus, tf.float32)

    proseq_minus_plus = tf.io.decode_raw(example['pro-seq-minus-plus'], tf.float16)
    proseq_minus_plus = tf.reshape(proseq_minus_plus, (metadata['proseq_length'], metadata['num_proseq']))
    proseq_minus_plus = tf.cast(proseq_minus_plus, tf.float32)

    target = tf.io.decode_raw(example['target'], tf.float16)
    target = tf.reshape(target, (metadata['target_length'], metadata['num_targets']))
    target = tf.cast(target, tf.float32)

    return {
        'sequence': sequence,
        'pro-seq-minus': proseq_minus,
        'pro-seq-plus': proseq_plus,
        'pro-seq-minus-plus': proseq_minus_plus,
        'target': target
    }


def organism_path(organism):
    return os.path.join('/local/zzx/data/test_proseq/data', organism)
    # return os.path.join('D:\data\my_enformer', organism)


def get_dataset(organism, subset, num_threads=8):
    metadata = get_metadata(organism)
    dataset = tf.data.TFRecordDataset(tfrecord_files(organism, subset),
                                      compression_type='ZLIB',
                                      num_parallel_reads=num_threads)
    # print(tfrecord_files(organism, subset))
    dataset = dataset.map(functools.partial(deserialize, metadata=metadata),
                          num_parallel_calls=num_threads)
    return dataset


'''
evaluation
'''


def _reduced_shape(shape, axis):
    if axis is None:
        return tf.TensorShape([])
    return tf.TensorShape([d for i, d in enumerate(shape) if i not in axis])


class CorrelationStats(tf.keras.metrics.Metric):
    """Contains shared code for PearsonR and R2."""

    def __init__(self, reduce_axis=None, name='pearsonr'):
        """Pearson correlation coefficient.

        Args:
          reduce_axis: Specifies over which axis to compute the correlation (say
            (0, 1). If not specified, it will compute the correlation across the
            whole tensor.
          name: Metric name.
        """
        super(CorrelationStats, self).__init__(name=name)
        self._reduce_axis = reduce_axis
        self._shape = None  # Specified in _initialize.

    def _initialize(self, input_shape):
        # Remaining dimensions after reducing over self._reduce_axis.
        self._shape = _reduced_shape(input_shape, self._reduce_axis)

        weight_kwargs = dict(shape=self._shape, initializer='zeros')
        self._count = self.add_weight(name='count', **weight_kwargs)
        self._product_sum = self.add_weight(name='product_sum', **weight_kwargs)
        self._true_sum = self.add_weight(name='true_sum', **weight_kwargs)
        self._true_squared_sum = self.add_weight(name='true_squared_sum',
                                                 **weight_kwargs)
        self._pred_sum = self.add_weight(name='pred_sum', **weight_kwargs)
        self._pred_squared_sum = self.add_weight(name='pred_squared_sum',
                                                 **weight_kwargs)

    def update_state(self, y_true, y_pred, sample_weight=None):
        """Update the metric state.

        Args:
          y_true: Multi-dimensional float tensor [batch, ...] containing the ground
            truth values.
          y_pred: float tensor with the same shape as y_true containing predicted
            values.
          sample_weight: 1D tensor aligned with y_true batch dimension specifying
            the weight of individual observations.
        """
        if self._shape is None:
            # Explicit initialization check.
            self._initialize(y_true.shape)
        y_true.shape.assert_is_compatible_with(y_pred.shape)
        y_true = tf.cast(y_true, 'float32')
        y_pred = tf.cast(y_pred, 'float32')

        self._product_sum.assign_add(
            tf.reduce_sum(y_true * y_pred, axis=self._reduce_axis))

        self._true_sum.assign_add(
            tf.reduce_sum(y_true, axis=self._reduce_axis))

        self._true_squared_sum.assign_add(
            tf.reduce_sum(tf.math.square(y_true), axis=self._reduce_axis))

        self._pred_sum.assign_add(
            tf.reduce_sum(y_pred, axis=self._reduce_axis))

        self._pred_squared_sum.assign_add(
            tf.reduce_sum(tf.math.square(y_pred), axis=self._reduce_axis))

        self._count.assign_add(
            tf.reduce_sum(tf.ones_like(y_true), axis=self._reduce_axis))

    def result(self):
        raise NotImplementedError('Must be implemented in subclasses.')

    def reset_states(self):
        if self._shape is not None:
            tf.keras.backend.batch_set_value([(v, np.zeros(self._shape))
                                              for v in self.variables])


class PearsonR(CorrelationStats):
    """Pearson correlation coefficient.

    Computed as:
    ((x - x_avg) * (y - y_avg) / sqrt(Var[x] * Var[y])
    """

    def __init__(self, reduce_axis=(0,), name='pearsonr'):
        """Pearson correlation coefficient.

        Args:
          reduce_axis: Specifies over which axis to compute the correlation.
          name: Metric name.
        """
        super(PearsonR, self).__init__(reduce_axis=reduce_axis,
                                       name=name)

    def result(self):
        true_mean = self._true_sum / self._count
        pred_mean = self._pred_sum / self._count

        covariance = (self._product_sum
                      - true_mean * self._pred_sum
                      - pred_mean * self._true_sum
                      + self._count * true_mean * pred_mean)

        true_var = self._true_squared_sum - self._count * tf.math.square(true_mean)
        pred_var = self._pred_squared_sum - self._count * tf.math.square(pred_mean)
        tp_var = tf.math.sqrt(true_var) * tf.math.sqrt(pred_var)
        correlation = covariance / tp_var

        return correlation

class MSE_E(CorrelationStats):
    """Pearson correlation coefficient.

    Computed as:
    ((x - x_avg) * (y - y_avg) / sqrt(Var[x] * Var[y])
    """

    def __init__(self, reduce_axis=(0,), name='MSE_E'):
        """Pearson correlation coefficient.

        Args:
          reduce_axis: Specifies over which axis to compute the correlation.
          name: Metric name.
        """
        super(MSE_E, self).__init__(reduce_axis=reduce_axis, name=name)

    def result(self):
        true_mean = self._true_sum / self._count
        pred_mean = self._pred_sum / self._count

        covariance = (self._product_sum
                      - true_mean * self._pred_sum
                      - pred_mean * self._true_sum
                      + self._count * true_mean * pred_mean)

        true_var = self._true_squared_sum - self._count * tf.math.square(true_mean)
        pred_var = self._pred_squared_sum - self._count * tf.math.square(pred_mean)
        tp_var = tf.math.sqrt(true_var) * tf.math.sqrt(pred_var)
        correlation = covariance / tp_var

        tf.reduce_sum()

        return correlation

class Spearman(CorrelationStats):
    """Pearson correlation coefficient.

    Computed as:
    ((x - x_avg) * (y - y_avg) / sqrt(Var[x] * Var[y])
    """

    def __init__(self, reduce_axis=(0,), name='pearsonr'):
        """Pearson correlation coefficient.

        Args:
          reduce_axis: Specifies over which axis to compute the correlation.
          name: Metric name.
        """
        super(Spearman, self).__init__(reduce_axis=reduce_axis,
                                       name=name)

    def result(self):
        sort_idx = tf.argsort(self._true_sum)

        true_sum_s = tf.gather(self._true_sum, sort_idx)
        pred_sum_s = tf.gather(self._pred_sum, sort_idx)
        count_s = tf.gather(self._count, sort_idx)
        product_sum_s = tf.gather(self._product_sum, sort_idx)
        true_squared_sum = tf.gather(self._true_squared_sum, sort_idx)
        pred_squared_sum = tf.gather(self._pred_squared_sum, sort_idx)


        true_mean = true_sum_s / count_s
        pred_mean = pred_sum_s / count_s

        covariance = (product_sum_s
                      - true_mean * pred_sum_s
                      - pred_mean * true_sum_s
                      + count_s * true_mean * pred_mean)

        true_var = true_squared_sum - count_s * tf.math.square(true_mean)
        pred_var = pred_squared_sum - count_s * tf.math.square(pred_mean)
        tp_var = tf.math.sqrt(true_var) * tf.math.sqrt(pred_var)
        correlation = covariance / tp_var

        return correlation



class R2(CorrelationStats):
    """R-squared  (fraction of explained variance)."""

    def __init__(self, reduce_axis=None, name='R2'):
        """R-squared metric.

        Args:
          reduce_axis: Specifies over which axis to compute the correlation.
          name: Metric name.
        """
        super(R2, self).__init__(reduce_axis=reduce_axis,
                                 name=name)

    def result(self):
        true_mean = self._true_sum / self._count
        total = self._true_squared_sum - self._count * tf.math.square(true_mean)
        residuals = (self._pred_squared_sum - 2 * self._product_sum
                     + self._true_squared_sum)

        return tf.ones_like(residuals) - residuals / total


class MetricDict:
    def __init__(self, metrics):
        self._metrics = metrics

    def update_state(self, y_true, y_pred):
        for k, metric in self._metrics.items():
            metric.update_state(y_true, y_pred)

    def result(self):
        return {k: metric.result() for k, metric in self._metrics.items()}





'''
train
'''


def create_step_function(model, optimizer):
    @tf.function
    def train_step(batch, head, optimizer_clip_norm_global=0.2):
        with tf.GradientTape() as tape:
            outputs = \
            model(batch['sequence'], batch['pro-seq-minus'], batch['pro-seq-plus'], batch['pro-seq-minus-plus'],
                  is_training=True)[head]
            # print(outputs)
            # print(outputs.shape)
            # print(batch['target'])
            loss = tf.reduce_mean(
                # tf.keras.losses.poisson(batch['target'], outputs))
                tf.keras.losses.MSE(batch['target'], outputs))
            # tf.keras.losses.huber(batch['target'], outputs))

        gradients = tape.gradient(loss, model.trainable_variables)

        # grads, variables = zip(gradients)
        gradients, global_norm = tf.clip_by_global_norm(gradients, 5)

        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        return loss

    return train_step


def resolution_128_to(target, n = 8):
    target = rearrange(target, 'b (r n) d -> b r n d', n=n)
    target = tf.reduce_mean(target, axis=2)
    return target


def evaluate_model(model, dataset, head, max_steps=None):
    metric = MetricDict({'PearsonR': PearsonR(reduce_axis=(0, 1))})
    metric_1k = MetricDict({'PearsonR': PearsonR(reduce_axis=(0, 1))})
    metric_10k = MetricDict({'PearsonR': PearsonR(reduce_axis=(0, 1))})

    @tf.function
    def predict(x, proseq_minus, proseq_plus, proseq_minus_plus):
        return model(x, proseq_minus, proseq_plus, proseq_minus_plus, is_training=False)[head]
    signal_128 = {'0': [], '1': [], '2': [], '3': [], '4': [], '5': [], '6': [], '7': [], '8': [], '9': []}
    predicted_128 = {'0': [], '1': [], '2': [], '3': [], '4': [], '5': [], '6': [], '7': [], '8': [], '9': []}

    signal_1000 = {'0': [], '1': [], '2': [], '3': [], '4': [], '5': [], '6': [], '7': [], '8': [], '9': []}
    predicted_1000 = {'0': [], '1': [], '2': [], '3': [], '4': [], '5': [], '6': [], '7': [], '8': [], '9': []}

    signal_10000 = {'0': [], '1': [], '2': [], '3': [], '4': [], '5': [], '6': [], '7': [], '8': [], '9': []}
    predicted_10000 = {'0': [], '1': [], '2': [], '3': [], '4': [], '5': [], '6': [], '7': [], '8': [], '9': []}

    for i, batch in tqdm(enumerate(dataset)):
        if max_steps is not None and i > max_steps:
            break
        predicted = predict(batch['sequence'], batch['pro-seq-minus'], batch['pro-seq-plus'], batch['pro-seq-minus-plus'])


        target_1k = resolution_128_to(batch['target'])
        predicted_1k = resolution_128_to(predicted)
        target_10k = resolution_128_to(batch['target'], n=64)
        predicted_10k = resolution_128_to(predicted, n=64)

        metric.update_state(batch['target'], predicted)
        metric_1k.update_state(target_1k, predicted_1k)
        metric_10k.update_state(target_10k, predicted_10k)
        # metric.update_state(batch['target'], predicted)

        for i in range(10):
            signal_128[str(i)] = np.hstack((signal_128[str(i)], batch['target'][0, :, i]))
            predicted_128[str(i)] = np.hstack((predicted_128[str(i)], predicted[0, :, i]))

            signal_1000[str(i)] = np.hstack((signal_1000[str(i)], target_1k[0, :, i]))
            predicted_1000[str(i)] = np.hstack((predicted_1000[str(i)], predicted_1k[0, :, i]))

            signal_10000[str(i)] = np.hstack((signal_10000[str(i)], target_10k[0, :, i]))
            predicted_10000[str(i)] = np.hstack((predicted_10000[str(i)], predicted_10k[0, :, i]))



        

    return metric.result(), metric_1k.result(), metric_10k.result(), signal_128, predicted_128, signal_1000, predicted_1000, signal_10000, predicted_10000


def main():
    model = Enformer(channels=1536 // 2,  # // 4 Use 4x fewer channels to train faster.
                     num_heads=8,
                     num_transformer_layers=11,
                     pooling_type='max')
    data_set = 'hct116_blacklist_1000k'
    print(data_set)
    model.load_weights('/local/zzx/code/pro-seq/model_sw2/model/train_2/model.ckpt')
    dataset = get_dataset(data_set, 'train').batch(1).prefetch(2)

    metrics_human, metrics_human_1k, metrics_human_10k, signal_128, predicted_128, signal_1000, predicted_1000, signal_10000, predicted_10000 = evaluate_model(model,
                                   dataset,
                                   head='human',
                                   max_steps=100000)
    print('PearsonR 128 bp')
    print(round(metrics_human['PearsonR'].numpy()[0], 4))
    print(round(metrics_human['PearsonR'].numpy()[1], 4))
    print(round(metrics_human['PearsonR'].numpy()[2], 4))
    print(round(metrics_human['PearsonR'].numpy()[3], 4))
    print(round(metrics_human['PearsonR'].numpy()[4], 4))
    print(round(metrics_human['PearsonR'].numpy()[5], 4))
    print(round(metrics_human['PearsonR'].numpy()[6], 4))
    print(round(metrics_human['PearsonR'].numpy()[7], 4))
    print(round(metrics_human['PearsonR'].numpy()[8], 4))
    print(round(metrics_human['PearsonR'].numpy()[9], 4))
    print(round(metrics_human['PearsonR'].numpy().mean(), 4))
    print('-' * 100)

    print('PearsonR 1k bp')
    print(round(metrics_human_1k['PearsonR'].numpy()[0], 4))
    print(round(metrics_human_1k['PearsonR'].numpy()[1], 4))
    print(round(metrics_human_1k['PearsonR'].numpy()[2], 4))
    print(round(metrics_human_1k['PearsonR'].numpy()[3], 4))
    print(round(metrics_human_1k['PearsonR'].numpy()[4], 4))
    print(round(metrics_human_1k['PearsonR'].numpy()[5], 4))
    print(round(metrics_human_1k['PearsonR'].numpy()[6], 4))
    print(round(metrics_human_1k['PearsonR'].numpy()[7], 4))
    print(round(metrics_human_1k['PearsonR'].numpy()[8], 4))
    print(round(metrics_human_1k['PearsonR'].numpy()[9], 4))
    print(round(metrics_human_1k['PearsonR'].numpy().mean(), 4))
    print('-' * 100)

    print('PearsonR 10k bp')
    print(round(metrics_human_10k['PearsonR'].numpy()[0], 4))
    print(round(metrics_human_10k['PearsonR'].numpy()[1], 4))
    print(round(metrics_human_10k['PearsonR'].numpy()[2], 4))
    print(round(metrics_human_10k['PearsonR'].numpy()[3], 4))
    print(round(metrics_human_10k['PearsonR'].numpy()[4], 4))
    print(round(metrics_human_10k['PearsonR'].numpy()[5], 4))
    print(round(metrics_human_10k['PearsonR'].numpy()[6], 4))
    print(round(metrics_human_10k['PearsonR'].numpy()[7], 4))
    print(round(metrics_human_10k['PearsonR'].numpy()[8], 4))
    print(round(metrics_human_10k['PearsonR'].numpy()[9], 4))
    print(round(metrics_human_10k['PearsonR'].numpy().mean(), 4))
    print('-' * 100)

    
    histone_correlation_128 = []
    histone_correlation_1k = []
    histone_correlation_10k = []
    pearson_128 = []
    pearson_1k = []
    pearson_10k = []

    for i in range(10):
        histone_correlation_128.append(spearmanr(signal_128[str(i)], predicted_128[str(i)])[0])
        histone_correlation_1k.append(spearmanr(signal_1000[str(i)], predicted_1000[str(i)])[0])
        histone_correlation_10k.append(spearmanr(signal_10000[str(i)], predicted_10000[str(i)])[0])
        pearson_128.append(pearsonr(signal_128[str(i)], predicted_128[str(i)])[0])
        pearson_1k.append(pearsonr(signal_1000[str(i)], predicted_1000[str(i)])[0])
        pearson_10k.append(pearsonr(signal_10000[str(i)], predicted_10000[str(i)])[0])

    print('Spearmanr 128 bp')
    for aa in histone_correlation_128:
        print(round(aa, 4))
    print('-' * 100)

    print('Spearmanr 1k bp')
    for aa in histone_correlation_1k:
        print(round(aa, 4))
    print('-' * 100)

    print('Spearmanr 10k bp')
    for aa in histone_correlation_10k:
        print(round(aa, 4))
    print('-' * 100)

    print('Pearson 128 bp')
    for aa in pearson_128:
        print(round(aa, 4))
    print('-' * 100)

    print('Pearson 1k bp')
    for aa in pearson_1k:
        print(round(aa, 4))
    print('-' * 100)

    print('Pearson 10k bp')
    for aa in pearson_10k:
        print(round(aa, 4))
    print('-' * 100)
    '''
    print(metrics_human['PearsonR'].numpy().mean())
    print('H3K122ac', metrics_human['PearsonR'].numpy()[0])
    print('H3k4me1', metrics_human['PearsonR'].numpy()[1])
    print('H3k4me2', metrics_human['PearsonR'].numpy()[2])
    print('H3k4me3', metrics_human['PearsonR'].numpy()[3])
    print('H3k27ac', metrics_human['PearsonR'].numpy()[4])
    print('H3k27me3', metrics_human['PearsonR'].numpy()[5])
    print('H3k36me3', metrics_human['PearsonR'].numpy()[6])
    print('H3k9ac', metrics_human['PearsonR'].numpy()[7])
    print('H3k9me3', metrics_human['PearsonR'].numpy()[8])
    print('H4k20me1', metrics_human['PearsonR'].numpy()[9])
    '''
    '''
    print(metrics_human['PearsonR'].numpy().mean())
    print('H3k4me1', metrics_human['PearsonR'].numpy()[0])
    print('H3k4me2', metrics_human['PearsonR'].numpy()[1])
    print('H3k4me3', metrics_human['PearsonR'].numpy()[2])
    print('H3k9ac', metrics_human['PearsonR'].numpy()[3])
    print('H3k9me3', metrics_human['PearsonR'].numpy()[4])
    print('H3k27ac', metrics_human['PearsonR'].numpy()[5])
    print('H3k27me3', metrics_human['PearsonR'].numpy()[6])
    print('H3k36me3', metrics_human['PearsonR'].numpy()[7])
    print('H3k79me2', metrics_human['PearsonR'].numpy()[8])
    print('H4k20me1', metrics_human['PearsonR'].numpy()[9])
    '''

    # with open('./aaa.txt', 'w') as w_obj:
    #     w_obj.write('ppLiu')


if __name__ == '__main__':
    main()
