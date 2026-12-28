# PaAno Time Series Anomaly Detection

The [PaAno Time Series Anomaly Detection algorithm from AWS Marketplace](MARKETPLACE_LINK) performs 
time series anomaly detection with patch-based representation learning (PaAno, ICLR 2026). 
It runs training and inference from CSV data on CPU and GPU instances, 
and can be used for univariate and multivariate time series.
The model is trained on normal data only and does not require anomaly labels.

## Model description

PaAno detects anomalies by comparing short windows of the time series, called *patches*, which are each mapped to an embedding vector by a convolutional encoder.

The encoder is trained on a training set containing only normal data (i.e. without anomalies), 
such that patches with similar temporal patterns have embeddings that are close to each other. 
After the encoder has been trained, a representative set of the embeddings of the training patches is stored in a *memory bank*.

At inference time, the new data (which can now include anomalies) is split into patches in the same way, and the encoder maps each of them to its embedding. 
The cosine distance between each of these embeddings and its nearest embeddings in the memory bank is then used as an anomaly score: 
the higher the score at a given time step, the more it deviates from the normal pattern learned during training.

## Model details

The algorithm follows the model described in the paper and is implemented in PyTorch 2.6.
The encoder is a small 1D convolutional network, which keeps training and inference fast compared with anomaly detection methods built on large neural networks.

## Intended use

PaAno is designed for measurements that are recorded at regular intervals and repeat over time.
Typical examples are sensor readings from industrial equipment and connected devices, and metrics collected from IT infrastructure, services and networks.

## Hyperparameters

The training algorithm takes as input the following hyperparameters:

| Name | Type | Range | Default | Description |
|---|---|---|---|---|
| `patch_size` | `int` | 8 to 1024 | 96 | Length of a patch, in time steps. Choose a length that spans the shortest pattern describing normal behavior, for example one full cycle of a periodic series. Longer patches pick up longer patterns, but need more training data and more compute. |
| `batch_size` | `int` | 16 to 4096 | 512 | Number of patches processed in each training iteration. |
| `learning_rate` | `float` | 0.000001 to 0.1 | 0.0001 | Learning rate at the start of training. |
| `iterations` | `int` | 1 to 10000 | 100 | Number of training iterations. |

All the other settings are fixed at the values used in the paper.
Hyperparameter tuning jobs are not supported: according to the paper the model is highly robust to its hyperparameter configuration, and a tuning objective would need anomaly labels, which are rarely available in practice.

## Training

**Input.** The training algorithm has one input data channel: `training`. The channel is read in `File` mode and contains one or more CSV files (`text/csv`) with the time series. The training data should only contain normal data (i.e. without anomalies). No anomaly labels are required.

**Output.** The training algorithm outputs the model artifacts, which contain the trained encoder and the memory bank.

**Resources.** A training job runs on one instance, on its GPU if it has one and on its CPU otherwise. Training across several instances or several GPUs is not available.

See [Data format](#data-format) for the CSV format and the validation rules.

## Inference

**Input.** The inference algorithm takes as input a CSV file (`text/csv`) in the same format as the training data. The file should contain new observations of the same time series used for training, with the same `id` values. The data can include anomalies. Both batch transform jobs and real-time endpoints are supported.

**Output.** The inference algorithm returns a CSV file (`text/csv`) with four columns, in this order: `time`, `id`, `value` and `score`. The first three come from the input, and `score` holds the anomaly score of the time step of the row. The rows are ordered by `id` and then by `time`, the timestamps are expressed in UTC, and any other column of the input is dropped.

- **Univariate time series.** Each score refers to the single time series in the dataset.
- **Multivariate time series.** Each score refers to all the time series at that time step, so it is repeated on every row that has that timestamp. The score does not identify the time series that caused it.

Consider training a separate model on each individual time series, treating each of them as a univariate time series, if the time series are not related, or if you need to identify the anomalies separately in each time series.

The scores are returned as they are, without any thresholding. The sample notebooks show how to calibrate the threshold from the scores of the training data.

## Instance types

Training jobs, batch transform jobs and real-time endpoints can use the following instance types:

| Device | Instance types |
|---|---|
| CPU | `ml.m5.xlarge`, `ml.m5.2xlarge`, `ml.m5.4xlarge` |
| GPU | `ml.g4dn.xlarge`, `ml.g4dn.2xlarge`, `ml.g5.xlarge`, `ml.g5.2xlarge` |

## Usage

The snippets below use version 2 of the SageMaker Python SDK.

Train a model on the CSV files in an S3 folder:

```python
from sagemaker.algorithm import AlgorithmEstimator

estimator = AlgorithmEstimator(
    algorithm_arn="<algorithm-arn>",
    role="<sagemaker-execution-role>",
    instance_count=1,
    instance_type="ml.m5.2xlarge",
    hyperparameters={"patch_size": 96},
)

estimator.fit({"training": "s3://<bucket>/train/"})
```

Score the CSV files in an S3 folder with a batch transform job:

```python
transformer = estimator.transformer(
    instance_count=1,
    instance_type="ml.m5.2xlarge",
    accept="text/csv",
    max_payload=100,
)

transformer.transform("s3://<bucket>/test/", content_type="text/csv")
```

Deploy the model to a real-time endpoint:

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

- Files must be UTF-8 encoded and comma-separated.
- Rows and columns can appear in any order. The data is sorted by "id" and "time" internally.
- Additional columns are ignored.
- Leading and trailing whitespace is removed from column names and field values.
- Series identifiers cannot be empty.

A single distinct `id` represents a **univariate** time series. Multiple distinct IDs represent the variables of a single **multivariate** time series.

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

- **Time zones:** All timestamps are converted to UTC. Timestamps without an explicit offset are assumed to be UTC.
- **Epoch units:** Units are inferred from the magnitude of the integer. Each CSV must use a single epoch unit throughout.
- **Consistency:** Use either ISO 8601 or Unix epoch timestamps throughout each CSV. Do not mix formats.

Other date formats, such as `01/02/2026` and `Jan 1 2026`, are not supported.

### Values

Values must be finite numbers. Use a dot (`.`) as the decimal separator and omit thousands separators. Scientific notation is supported.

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

### Time series requirements

Each series must satisfy the following requirements:

- **Unique timestamps:** Each timestamp must appear exactly once per series.
- **Regular sampling:** The interval between consecutive timestamps must be constant. Gaps and timestamp deviations that result in unequal intervals are rejected.

For multivariate data, all series must share the same:

- Sampling interval
- First timestamp
- Last timestamp

Together, these requirements ensure that all variables are observed on the same time grid.

### Minimum length

The model reads the data in overlapping windows of `patch_size` consecutive time steps, called patches. A dataset with `n` time steps produces `n - patch_size + 1` patches.

Training:

| Length | Result |
|---|---|
| Fewer than 100 patches (`patch_size + 99` time steps) | Rejected with an error. |
| 100 patches or more | Accepted. |

Inference:

| Length | Result |
|---|---|
| Fewer than `patch_size` time steps | Rejected with an error: not even one patch can be formed. |
| `patch_size` time steps or more | Accepted. |

For example, with a patch size of 96, training requires at least 195 time steps, while inference requires at least 96.

The length is counted in time steps, not rows: a multivariate dataset with 3 series and 2,000 timestamps has 2,000 time steps.

### Input by execution mode

| Mode | Input | Processing |
|---|---|---|
| Training | Directory of CSV files | All files are combined and validated as a single dataset. |
| Batch transform | One CSV per request | Each file is validated independently and must contain complete series. |
| Real-time inference | CSV request body | Each request is validated independently and must contain complete series. |

#### Training

Only files ending in `.csv` directly inside the input directory are read. Subdirectories are ignored.

A series can span multiple files, for example one file per month. Duplicate timestamps, sampling regularity and alignment are checked across the combined dataset.

#### Batch transform and real-time inference

Each request must include a CSV header and all observations required for inference. Data is not combined across requests.

For batch transform, configure SageMaker to send each input file as a single request without splitting it into individual records, which is what happens when `SplitType` is left unset.

### Validation errors

Invalid input is rejected with a descriptive error message identifying the affected file, request or series. Where applicable, the message includes the first offending row and examples of invalid values or timestamps.

Series-level errors, including duplicate timestamps, irregular sampling and misalignment, are reported together.

Example:

```text
Invalid input data:
  - Series ts1: 1 duplicate timestamps in january.csv, examples: 2026-01-01 00:01:00+00:00
  - Series ts2: irregular sampling or missing timestamps. All intervals must be equal, found: 0 days 00:01:00 (count: 58), 0 days 00:02:00 (count: 1)
```

## References

- J. Park and S. Kang, "PaAno: Patch-Based Representation Learning for Time-Series Anomaly Detection," ICLR 2026, [arXiv:2602.01359](https://arxiv.org/abs/2602.01359).