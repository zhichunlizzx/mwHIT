# mwHIT

mwHIT is a multi-level window attention-based Histone Imputation Transformer for predicting histone modification signals from RO-seq and DNA sequence features.

## Files

- `train_14k.py`: model training script.
- `predict_1.py`: Pearson correlation evaluation script.
- `predict_with_spearman.py`: Pearson and Spearman correlation evaluation script.
- `one_predict.py`: genome-wide prediction script for generating signal tracks.
- `model_SW2.py`: mwHIT model definition.
- `SW_attention_gai.py`: window attention layers.
- `SEmodule.py`: squeeze-and-excitation module.
- `lion.py`: Lion optimizer implementation.

## Model weights

Pretrained weights are not included in this repository because checkpoint files are large.
After downloading or training weights, place them under:

```text
model/train_2/model.ckpt
```

## Requirements

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

For `one_predict.py`, external command-line tools such as `sort-bed` and `bedGraphToBigWig` are also required.

## Usage

Train mwHIT:

```bash
python train_14k.py
```

Evaluate with Pearson correlation:

```bash
python predict_1.py
```

Evaluate with Pearson and Spearman correlation:

```bash
python predict_with_spearman.py
```

Run genome-wide prediction:

```bash
python one_predict.py -d <dataset_dir> --idx <genome_fai> --idx_chr <chrom_sizes_bed> -o <output_dir>
```

