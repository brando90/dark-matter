# Experiment 43 • Does fresh-token gain vary with width? • 01-01-2027

**As of 01-01-2027.** The [retrospective plan](PREREG.md) compares a constant gain with a log-body-size trend on the four matched widths from Experiment 41. This diagnostic tests whether scaling-law forecasts of pre-training interventions benefit from accounting for model size.

The log-size model reduced leave-one-width-out root mean square error on the four width means from 0.00299 to 0.00175 reference nats. The constant predicts better in 3 of 4 seed-index deletions and 6 of 16 individual-start deletions. The paired slope interval includes zero. [Results and limitations](results.md) · [Machine-readable summary](out/summary.json)

## Reproduce offline

From the repository root, use Python 3.11 and the local Git object database.

```bash
E=experiments/43_fresh_token_gain_by_width_start_01Jan2027
python3 -B -m unittest discover -s "$E" -p test_analyze43.py
python3 -B "$E/analyze43.py" --check "$E/out/summary.json"
```

Run the analyzer without `--check` to print a new JSON summary. For a source archive without Git history, pass `--receipt /path/to/summary.json` with the byte-identical Experiment 41 summary named in the plan. The runner verifies its checksum and the four-by-four pairing. It uses the Python standard library and reads the existing aggregate differences.
