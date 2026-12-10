# Five-minute vessel position forecasting

Can recent AIS motion improve on extrapolating the last reported speed and course for five minutes? This DATASCI 507 project compares three forecasts on Los Angeles and Long Beach port-area AIS recordings and displays their endpoints on a Streamlit replay clock. The [two-page IEEE paper](report/final_report.pdf) reports the experiment. The [repository link](repository.txt) is the plain-text submission artifact.

## Run the dashboard

Run from the repository root with Python 3.13.

```sh
python3 -m venv .venv-forecast
source .venv-forecast/bin/activate
python -m pip install -r downstream_analysis/requirements.txt
python -m streamlit run downstream_analysis/dashboard.py
```

Open the local address printed by Streamlit. Choose a vessel, scrub the UTC replay clock or play forward, and switch between the validation winner and the other models. The plot shows the issue position, recent forecast origins, the five-minute prediction, and the reference position when available. The error stays pending until the exact report or the later bracketing report arrives.

In a fresh clone the dashboard opens the **synthetic demonstration**, with two fictional vessels. If you rebuild from the local AIS recordings, it opens the scored December archive. Archive mode displays forecast origins with a known reference. The raw-observation replay below also issues predictions whose target can never be verified within the recording.

## Reproduce the reported experiment

```sh
python -m downstream_analysis.forecast \
  --prepared downstream_analysis/results/prepared.parquet \
  --output-dir /tmp/ais-forecast-reproduction
diff downstream_analysis/results/metrics.json /tmp/ais-forecast-reproduction/metrics.json
python -m unittest downstream_analysis.test_forecast -v
```

`prepared.parquet` contains every scored example used for the paper. Its columns retain split, session and pseudonymous vessel group, six numerical input features, east/north target displacement in meters, and label method. The Parquet metadata records candidate and recording counts. It omits absolute positions, vessel names, MMSIs and timestamps. Hugging Face Datasets loads the examples into a `DatasetDict` of chronological splits. Scikit-learn fits a 100-tree random forest to the error remaining after constant-velocity extrapolation. The prepared examples reproduce training, model selection and test scoring offline. Recreating the examples themselves requires the original recordings.

With the project's original `data/raw/ais_*.jsonl` files present, run:

```sh
python -m downstream_analysis.forecast --raw-dir data/raw --output-dir downstream_analysis/results
```

The raw command also writes `results/predictions.jsonl` with the local test coordinates for the dashboard. Git ignores this file and the raw captures. All quantitative findings below use the original recordings.

### Experiment and findings

- **Input and target.** Within a recording and connection, sort each vessel's reports by provider event time and keep the first valid report per millisecond. Require a previous observation within 120 seconds and usable speed and course at the forecast origin. Use the five-minute position if reported exactly, or interpolate when each bracketing report is within 60 seconds of the target. Evaluate the local east/north endpoint distance in meters.
- **Time split.** September–October supplied 1,399 labeled training examples, November supplied 146 validation examples, and December 1 supplied 79 test examples. Select the model with the lowest median validation error among origins moving at least 1 knot. This selected constant velocity before scoring December.
- **Moving cases.** For the 15 moving test origins, median error was **989.9 m** for last position, **324.7 m** for constant velocity, and **386.1 m** for the forest correction. Their 90th-percentile errors were 1,259.5 m, 987.9 m, and 953.7 m respectively.
- **Coverage and interpretation.** Among 64 slower test origins, last position had a median error of 1.5 m. Only 79 of 1,430 eligible December forecasts had enough later coverage for scoring. All scored examples came from one recording, 77 references required interpolation, and overlapping forecasts can share observations. Results describe that sample. See [machine-readable validation and test metrics](results/metrics.json).

## Replay predictions through DynamoDB

To watch forecasts get issued from raw observations, start DynamoDB Local on your machine in a separate terminal. Keep it running while viewing the dashboard.

```sh
docker run --rm -p 127.0.0.1:8000:8000 amazon/dynamodb-local -jar DynamoDBLocal.jar -inMemory -sharedDb
```

From the repository root in the activated environment, run:

```sh
python -m downstream_analysis.stream \
  --raw downstream_analysis/demo/synthetic-ais.ndjson \
  --dynamodb --endpoint-url http://127.0.0.1:8000 --create-table --speed 60
```

In Streamlit choose **DynamoDB**, enter the same endpoint and the writer's printed **Replay run ID**. The local endpoint uses dummy credentials. At 60× speed, five minutes of event time elapse in five seconds. The demo has 64 position reports, issues 62 forecasts, and verifies 52 before the recording ends. Substitute a single raw AIS recording for the synthetic file to run on collected data. Omit `--dynamodb` for an in-process dry run. The worker reads one archived recording into memory for ordering, then consumes observations sequentially using the available history. The time axis measures archived event time.

The DynamoDB partition key `track_id` identifies the run and vessel, and the sort key `observed_at` identifies the issue. Each run also has a manifest and a vessel catalog. Issue and verification update distinct attributes. Fresh run IDs isolate playbacks. To replay precomputed historical test records through the same writer, use:

```sh
python -m downstream_analysis.replay \
  --input downstream_analysis/results/predictions.jsonl \
  --endpoint-url http://127.0.0.1:8000 --create-table --speed 120
```

For a fresh clone the equivalent input is `downstream_analysis/demo/predictions.ndjson`. An existing AWS DynamoDB table can be selected by omitting the local endpoint and passing `--region` and `--table-name` with the appropriate AWS credentials. [AWS DynamoDB Local documentation](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/DynamoDBLocal.DownloadingAndRunning.html).

## Rebuild the paper

With Matplotlib and a TeX installation providing `pdflatex` and the `IEEEtran` class:

```sh
python downstream_analysis/report/build_report.py
```

The script regenerates the figure from the reported test metrics and compiles the [LaTeX manuscript](report/final_report.tex). The manuscript acknowledges AI assistance.
