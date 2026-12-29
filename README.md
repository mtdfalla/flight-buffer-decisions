# flight-buffer-decisions

Code and audit data for the paper:

> M. Abdelmagid. *Decision-Calibrated Graph Learning for Airline Schedule Buffering*. Proceedings of the 9th European International Conference on Industrial Engineering and Operations Management (IEOM), Barcelona, July 2026. https://doi.org/10.46254/EU09.20260214

Best Track Paper Award, Artificial Intelligence and Data Science track.

The study turns airport delay forecasts into a schedule buffer for each flight, and measures what the buffers would have cost on 650,091 US flights of November and December 2024. The buffer of a flight grows with the delay forecast at its destination and with the number of later flights its aircraft still has to make.

## Check the results in seconds

    pip install numpy pandas pyarrow scipy
    python code/check_results.py

This recomputes the results of the three forecast policies from `results/flight_audit.parquet` and compares them with the expected values.

| Policy | Median buffer (min) | Saving, idle cost on every buffer minute | Saving, idle cost on unused minutes only |
| --- | --- | --- | --- |
| Published schedule | 9.0 | 0 | 0 |
| STPN forecast | 22.9 | **16.0%** | 21.8% |
| LSTM forecast | 22.4 | 16.5% | 22.3% |
| GCN forecast | 26.0 | 16.4% | 22.6% |

The first saving column holds the results reported in the paper, with the median buffers of that accounting. The STPN policy saves in 33 of the 36 cost settings under the first accounting and in all 36 under the second. A buffer built from past delays alone gives 12.9% with a median of 34.6 minutes. That policy needs the full run, and its result is in `results/paper_results.json`.

## Two ways to charge for slack

The code reports both.

* **Every buffer minute.** Idle cost applies to the whole buffer. The cheapest service level is 1 - c_idle / c_late. The savings in the paper use this accounting, which is the more conservative of the two.
* **Unused minutes only.** Idle cost applies to the part of the buffer the delay does not use, as in the expected-cost equation of Section 3.3. The cheapest service level is c_late / (c_idle + c_late), and the median STPN buffer is 23.6 minutes.

Here c_late is the primary delay cost plus the propagation cost of each later flight. `code/policy.py` holds both, and the tests confirm that each rule minimises its own cost.

## Full run

Python 3.11 or later. Tested with Python 3.13. The models train on a CPU or a GPU.

    pip install -r requirements.txt
    python code/01_download_flights.py       # BTS on-time records, 12 monthly files
    python code/02_download_weather.py       # hourly airport weather, 49 airports
    python code/03_clean_flights.py
    python code/04_merge_weather.py
    python code/05_build_features.py
    python code/06_build_graphs.py
    python code/07_prepare_modeling.py
    python code/08_train_xgboost.py          # models of Table 2
    python code/09_train_lightgbm.py         # models of Table 2
    python code/10_train_lstm.py             # models of Table 3
    python code/11_train_gcn.py              # models of Table 3
    python code/12_train_stpn.py             # models of Table 3
    python code/13_evaluate_models.py        # Tables 2 and 3
    python code/14_calibrate_intervals.py    # Table 4
    python code/15_map_to_flights.py
    python code/16_buffer_audit.py           # Tables 5 and 6
    python code/17_figures.py                # Figures 2, 3 and 4

Tables 2 to 4 need this run. The dataset counts of Table 1 appear in the logs of steps 03 to 07 and are not printed as a table.

To try the scripts without the downloads, run `python tests/make_synthetic.py` first and start at step 03. It writes an artificial year of flights whose numbers have no meaning. `python -m pytest tests` runs the tests.

## Results

| File | Content |
| --- | --- |
| `flight_audit.parquet` | One row per test flight: scheduled buffer, signed arrival delay, later flights of the aircraft, and the three forecasts for its destination hour (minutes). 2,489 flights have no LSTM forecast and keep their scheduled buffer under that policy |
| `forecast_sigma.json` | Standard deviation of each forecast, from the 80% conformal interval |
| `policies.csv` | Median buffer and saving of each policy, both accountings |
| `sensitivity_*.csv` | The 36 cost settings, both accountings |
| `propagation_cost.csv` | Saving at propagation costs from 0 to 120 EUR per minute |
| `flat_addition.csv` | Saving when every schedule gets the same extra minutes |
| `paper_results.json` | Results behind the paper, with the forecast comparison and interval coverage |

## Scope and limits

* **What the test measures.** The forecasts use the delays of earlier scheduled arrival hours and the weather observed on the day. The final delay of a flight is assigned to its scheduled hour, so some inputs would not yet be known in live use. The GCN also uses the weather of the target hour. The saving is a retrospective estimate, and not what a schedule fixed months ahead would achieve.
* **Propagation cost.** Costs per minute are values from the literature (50, 100 and 80 EUR), not the accounts of an airline. Each late minute is charged for every later flight of the aircraft within 24 hours, and those flights are also charged for their own delays. The saving depends on this cost. Under the paper's accounting it is 16.0% at 80 EUR per minute, 9.7% at 50 EUR, close to zero at 20 EUR and -7.5% without it.
* **Where the saving comes from.** The three forecasting models give similar savings. A buffer from past delays gives 12.9%, and adding 20 minutes to every flight, the best flat addition on the test months, gives 11.3%. The forecasts add about 3 to 5 percentage points.
* **Forecast scale.** The standard deviation describes the hourly mean of an airport, about 6 minutes. Single flights vary far more, about 47 minutes. The buffer is a decision rule, and not a calibrated quantile for each flight.

## Implementation notes

* **STPN.** The two graph outputs are combined first, and a linear projection of each airport's own features is added before the temporal attention. Both graphs receive self-loops and a symmetric normalisation.
* **Full-year statistics.** The flight graph, the airport centrality and the median taxi times use the whole of 2024. The last two enter only the flight-level models of Table 2.
* **Validation months.** September and October select the training epoch and also calibrate the intervals.
* **Late-hour classification.** Table 3 calls an airport-hour late when the predicted mean delay is at least 15 minutes. Table 2 uses the probability threshold with the best F1 on the validation months.
* **Historical policy.** It averages past delays by destination and hour of day, and uses the scale of the STPN forecast.
* **Empirical quantile.** The 17.1% result uses the service level c_late / (c_idle + c_late) with idle cost on every minute, and its median buffer is 32.4 minutes. With the matching service level it is 17.6% and 28.3 minutes.
* **Shared flight numbers.** 854 test flights share date, flight number and route with a flight of another airline. Each such pair carries one delay value.
* **Seeds.** Fixed at 42. Retrained networks can differ slightly across library versions and hardware. The results above use the saved forecasts.

## Licence and citation

MIT for the code. The flight and weather records come from public sources described in `data/README.md`. The code is archived at https://doi.org/10.5281/zenodo.25758143, which always leads to the latest version. To cite the paper, see `CITATION.cff`.
