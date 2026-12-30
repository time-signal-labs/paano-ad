# PaAno Time Series Anomaly Detection

The [PaAno Time Series Anomaly Detection algorithm from AWS Marketplace](https://aws.amazon.com/marketplace/pp/prodview-krkvp7lkcxcya) performs 
time series anomaly detection with patch-based representation learning (PaAno, ICLR 2026).
It runs training and inference from CSV data on CPU and GPU instances, 
and can be used for univariate and multivariate time series.
The model is trained on normal data only and does not require anomaly labels.

## Description

PaAno detects anomalies by comparing short windows of the time series, called *patches*. 
Each patch is mapped to an embedding vector by a convolutional encoder.

The encoder is trained on normal data (i.e. without anomalies). 
After the encoder has been trained, a representative set of the embeddings of the training data is stored in a *memory bank*.

At inference time, the encoder maps each patch of the new data (which can now include anomalies) to its embedding. 
The cosine distance between each of these embeddings and its nearest embeddings in the memory bank is then used as an anomaly score: 
the higher the score at a given time step, the more it deviates from the normal pattern learned during training.

![PaAno training and inference.](https://timesignallabs.s3.eu-west-1.amazonaws.com/paano-ad/paano-diagram.png)

PaAno achieved state-of-the-art performance on the TSB-AD benchmark (NeurIPS 2024) for both univariate and multivariate time series anomaly detection.

The authors' original implementation is available on [GitHub](https://github.com/jinnnju/PaAno).

## Implementation

The algorithm implements PaAno in PyTorch. 
Its training and inference images extend the AWS Deep Learning Containers for PyTorch 2.6 (Python 3.12, CUDA 12).
Training jobs, batch transform jobs and real-time endpoints can use the following instance types:

| Device | Instance types |
|---|---|
| CPU | `ml.m5.xlarge`, `ml.m5.2xlarge`, `ml.m5.4xlarge` |
| GPU | `ml.g4dn.xlarge`, `ml.g4dn.2xlarge`, `ml.g5.xlarge`, `ml.g5.2xlarge` |

## Intended use

PaAno is designed for measurements that are recorded at regular intervals and repeat over time.
Typical examples are sensor readings from industrial equipment and connected devices, and metrics collected from IT infrastructure, services and networks.
It is not intended for event-level data, or for data recorded at irregular intervals.

## Hyperparameters

The training algorithm takes as input the following hyperparameters:

| Name | Type | Min | Max | Default | Description |
|---|---|---|---|---|---|
| `patch_size` | `int` | 8 | 1024 | 96 | Length of a patch, in time steps. It should span the shortest pattern that describes normal behavior, for example one full cycle of a periodic series. |
| `batch_size` | `int` | 16 | 4096 | 512 | Number of patches processed in each training iteration. |
| `learning_rate` | `float` | 0.000001 | 0.1 | 0.0001 | Learning rate at the start of training. |
| `iterations` | `int` | 1 | 10000 | 100 | Number of training iterations. |

All the other settings are fixed at the values used in the paper.
Hyperparameter tuning jobs are not supported: the model is relatively stable under different hyperparameter configurations, and a tuning objective would require anomaly labels, which are rarely available in practice.
To compare different hyperparameter configurations, score a period of normal data that was not used for training, where the scores are expected to be low and stable, and a period containing known anomalies when this is available, where the scores are expected to peak at the anomalies.

## Training

**Input.** The training algorithm has one input data channel: `training`. The channel is read in `File` mode and contains one or more CSV files (`text/csv`) with the time series. The training data should only contain normal data (i.e. without anomalies). 

**Output.** The training algorithm outputs the model artifacts, which contain the trained encoder and the memory bank.

**Resources.** A training job runs on one instance, and uses a single GPU when available. Distributed training and multi-GPU training are not supported.

The CSV format and the validation rules are described in [Data format](#data-format).

## Inference

**Input.** The inference algorithm takes as input a CSV file (`text/csv`) in the same format as the training data. The file should contain new observations of the same time series used for training, with the same `id` values. Both batch transform jobs and real-time endpoints are supported.

**Output.** The inference algorithm returns a CSV file (`text/csv`) with four columns, in this order: `time`, `id`, `value` and `score`. The first three come from the input, while `score` is the output anomaly score. The rows are ordered by `id` and then by `time`, the timestamps are expressed in UTC, and any other column of the input is dropped.

In the univariate case, each score refers to the single time series in the dataset.

![Anomaly scores of the univariate sample.](https://timesignallabs.s3.eu-west-1.amazonaws.com/paano-ad/paano-univariate-sample.png)
*Anomaly scores of the univariate time series in [`sample_data/univariate/test.csv`](sample_data/univariate/test.csv).*

In the multivariate case, each score refers to all the time series in the dataset. A separate model should be trained on each individual time series, treated as a univariate time series, when the time series are not related, or when the anomalies need to be identified separately in each of them.

![Anomaly scores of the multivariate sample.](https://timesignallabs.s3.eu-west-1.amazonaws.com/paano-ad/paano-multivariate-sample.png)
*Anomaly scores of the multivariate time series in [`sample_data/multivariate/test.csv`](sample_data/multivariate/test.csv).*

The scores are returned as they are, without any thresholding.
The sample notebooks show how to calibrate a threshold using a multiple of the highest score of the training data, and how to flag the anomalies using this threshold.
This is only an example, and other methods can be used, such as a threshold based on the scores of a period of normal data that was not used for training, or a threshold tuned on labeled anomalies when these are available.

**Resources.** Inference runs on one instance, and uses a single GPU when available. Multi-GPU inference is not supported.

## Data format

Training, batch transform and real-time inference use the same CSV format and validation rules.

### CSV structure

Data must be in long format, with one row per observation and a header containing the following columns:

| Column | Description |
|---|---|
| `time` | Timestamp of the observation |
| `id` | Series identifier |
| `value` | Observed numeric value |

```csv
time,id,value
2026-01-01T00:00:00Z,ts1,0.006287
2026-01-01T00:01:00Z,ts1,0.172147
2026-01-01T00:00:00Z,ts2,0.783459
2026-01-01T00:01:00Z,ts2,0.776794
```

The files are expected to be UTF-8 encoded and comma-separated.
The rows and the columns can appear in any order, as the columns are read by name and the data is sorted by `id` and `time` internally.
Any additional column is ignored, and leading and trailing whitespace is removed from the column names and from the field values.

### Identifiers

A single distinct `id` represents a univariate time series, while several distinct `id` values represent the variables of a single multivariate time series.
The `id`s cannot be empty. 

### Timestamps

Timestamps can be given in ISO 8601 format or as Unix epoch:

| Format | Example |
|---|---|
| ISO 8601 with UTC offset | `2026-01-01T00:00:00Z` |
| ISO 8601 without UTC offset | `2026-01-01 00:00:00` |
| ISO 8601 with fractional seconds | `2026-01-01T00:00:00.123+01:00` |
| Unix epoch (seconds) | `1767225600` |
| Unix epoch (milliseconds) | `1767225600000` |
| Unix epoch (microseconds) | `1767225600000000` |
| Unix epoch (nanoseconds) | `1767225600000000000` |

All timestamps are converted to UTC, and timestamps without an explicit offset are assumed to be in UTC already.
For Unix epoch timestamps, the unit is inferred from the magnitude of the integer, so each CSV must use a single unit throughout.
Each CSV must also use a single format, either ISO 8601 or Unix epoch, as the two cannot be mixed.
Other date formats, such as `01/02/2026` and `Jan 1 2026`, are not supported.

Each timestamp must appear exactly once per series, and the interval between consecutive timestamps must be constant. 
Gaps and timestamp deviations that result in unequal intervals are rejected.
For multivariate data, all series must share the same sampling interval, the same first timestamp and the same last timestamp.
Together, these requirements ensure that all variables are observed on the same time grid.

### Values

Values must be finite numbers. The decimal separator is a dot (`.`), and thousands separators are not allowed. Scientific notation is supported.

| Input | Valid | Reason |
|---|:---:|---|
| `12.5` | Yes | Decimal number |
| `-0.03` | Yes | Negative number |
| `1.2e3` | Yes | Scientific notation |
| `1.234` | Yes | Interpreted as 1.234 |
| Empty cell | No | Missing value |
| `NaN`, `null`, `N/A` | No | Missing or non-numeric value |
| `inf`, `-inf` | No | Infinite value |
| `1,234.5` | No | Thousands separator |
| `1.234,5` | No | Decimal comma |
| `50%`, `$5.20`, `5.2 kW` | No | Symbols or units |

### Input by execution mode

| Mode | Input | Processing |
|---|---|---|
| Training | Directory of CSV files | All files are combined and validated as a single dataset. |
| Batch transform | One CSV per request | Each file is validated independently and must contain complete series. |
| Real-time inference | CSV request body | Each request is validated independently and must contain complete series. |

#### Training

Only files ending in `.csv` directly inside the input directory are read. Subdirectories are ignored.
A series can span multiple files, for example one file per month. 
Duplicate timestamps, sampling regularity and alignment are checked across the combined dataset. 
Training requires at least 100 patches, which correspond to `patch_size + 99` time steps, and shorter training datasets are rejected with an error.

#### Batch transform and real-time inference

Each request must include a CSV header and all observations required for inference. Data is not combined across requests.
For batch transform, each input file must be sent as a single request, without being split into individual records, so `SplitType` should not be set.
Inference requires at least one patch, which corresponds to `patch_size` time steps, and shorter inputs are rejected with an error.

### Validation errors

Invalid input is rejected with a descriptive error message identifying the affected file, request or series.

## Sample code

The snippets below use version 2 of the SageMaker Python SDK.

Training a model on the CSV files in an S3 folder:

```python
from sagemaker.algorithm import AlgorithmEstimator

estimator = AlgorithmEstimator(
    algorithm_arn="<algorithm-arn>",
    role="<sagemaker-execution-role>",
    instance_count=1,
    instance_type="ml.m5.2xlarge",
    hyperparameters={
        "patch_size": 96,
        "batch_size": 512,
        "learning_rate": 0.0001,
        "iterations": 100,
    },
)

estimator.fit({"training": "s3://<bucket>/train/"})
```

Scoring the CSV files in an S3 folder with a batch transform job:

```python
transformer = estimator.transformer(
    instance_count=1,
    instance_type="ml.m5.2xlarge",
    accept="text/csv",
    max_payload=100,
)

transformer.transform("s3://<bucket>/test/", content_type="text/csv")
```

Deploying the model to a real-time endpoint:

```python
predictor = estimator.deploy(
    initial_instance_count=1,
    instance_type="ml.m5.2xlarge",
)
```

Complete examples with version 3 of the SageMaker Python SDK, covering training, batch transform and real-time inference, are available in the sample notebooks:

| Resource | Univariate | Multivariate |
|---|---|---|
| Sample notebook | [sample_notebook_univariate.ipynb](https://github.com/time-signal-labs/paano-ad/blob/main/sample_notebook_univariate.ipynb) | [sample_notebook_multivariate.ipynb](https://github.com/time-signal-labs/paano-ad/blob/main/sample_notebook_multivariate.ipynb) |
| Sample data | [sample_data/univariate](https://github.com/time-signal-labs/paano-ad/tree/main/sample_data/univariate) | [sample_data/multivariate](https://github.com/time-signal-labs/paano-ad/tree/main/sample_data/multivariate) |
| Sample output | [sample_output/univariate](https://github.com/time-signal-labs/paano-ad/tree/main/sample_output/univariate) | [sample_output/multivariate](https://github.com/time-signal-labs/paano-ad/tree/main/sample_output/multivariate) |

## References

- J. Park and S. Kang, "PaAno: Patch-based representation learning for time-series anomaly detection," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2026. [arXiv:2602.01359](https://doi.org/10.48550/arXiv.2602.01359).
- Q. Liu and J. Paparrizos, "The elephant in the room: Towards a reliable time-series anomaly detection benchmark," in *Adv. Neural Inf. Process. Syst.*, vol. 37, 2024, pp. 108231–108261. [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf).
