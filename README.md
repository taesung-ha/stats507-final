# Five-minute vessel position forecasting

DATASCI 507 final project · Taesung Ha

Can recent AIS motion improve a five-minute position forecast in the ports of Los Angeles and Long Beach? This Python project compares last-position persistence, constant velocity, and a random forest that learns a correction to constant velocity.

**[Read the two-page IEEE report (PDF)](downstream_analysis/report/final_report.pdf)** · [Setup and reproduction guide](downstream_analysis/README.md) · [Repository link for submission (TXT)](downstream_analysis/repository.txt)

## Main result

On 15 moving forecast origins in the December 1 test set, median endpoint error was **325 m** for constant velocity, **386 m** for the forest correction, and **990 m** for last-position persistence. Among the 64 lower-speed origins, persistence achieved a median error of **1.5 m**. Only 79 of 1,430 eligible origins had enough subsequent observations for scoring. The [results file](downstream_analysis/results/metrics.json) includes the sample sizes and error distributions by speed group.

## Run the project

From the repository root, using Python 3.13:

```sh
python3 -m venv .venv-forecast
source .venv-forecast/bin/activate
python -m pip install -r downstream_analysis/requirements.txt
python -m streamlit run downstream_analysis/dashboard.py
```

The dashboard opens a synthetic replay with two fictional vessels. To reproduce the paper's metrics from the included historical AIS features, run:

```sh
python -m downstream_analysis.forecast --prepared downstream_analysis/results/prepared.parquet --output-dir /tmp/ais-forecast-reproduction
diff downstream_analysis/results/metrics.json /tmp/ais-forecast-reproduction/metrics.json
python -m unittest downstream_analysis.test_forecast -v
```

The [project guide](downstream_analysis/README.md) also describes the DynamoDB Local workflow, evaluation splits, and report build.
