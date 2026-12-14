# CMPE 401 — Instructor-defined Project 2: Time Series

**Koichi Saw and Arthur Shen**

## Objective
Compare a Transformer for FordA binary time-series classification with an LSTM for Jena Climate temperature forecasting, and investigate three controlled Transformer architecture changes.

## Methods
FordA contains 3,601 training and 1,320 test sequences, each with 500 time points and one feature. Labels were mapped to 0 and 1. The modified pooling uses `channels_first` on a (batch, 500, 1) tensor, effectively retaining the 500 time points rather than averaging them. The four controlled runs used the same shuffled data within the session, 20% validation split, Adam (0.0001), batch size 64, maximum 20 epochs, early stopping (patience 5), four attention heads, feed-forward dimension 4, and a 128-unit MLP with dropout 0.4. Each model was initialized separately with seed 42. The initial data permutation was not seeded, so exact reproduction across sessions is not guaranteed.

## Individual Contributions

- **Koichi Saw:** Completed the Transformer-based time-series classification component, including model implementation, architecture modifications, training, and performance evaluation.
- **Arthur Shen:** Completed the LSTM-based temperature forecasting component, including data preparation, model training, evaluation, and interpretation of forecasting results.

## Transformer results
| Model | Blocks | Head size | Encoder dropout | Parameters | Test accuracy | Macro F1 | Best validation loss | Training seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference | 4 | 256 | 0.25 | 93,130 | 75.68% | 0.7568 | 0.4866 | 328.8 |
| Fewer blocks | 2 | 256 | 0.25 | 78,758 | 77.73% | 0.7771 | 0.4715 | 167.1 |
| Smaller head | 4 | 64 | 0.25 | 71,626 | 75.68% | 0.7568 | 0.4866 | 153.1 |
| Higher dropout | 4 | 256 | 0.40 | 93,130 | 75.68% | 0.7568 | 0.4865 | 320.8 |

![Benchmark](results/transformer/model_comparison.png)
![Validation loss](results/transformer/validation_loss.png)

Reducing depth yielded the lowest validation loss and improved observed test accuracy by 2.05 percentage points while reducing training time by 49.2%. Reducing head size preserved observed accuracy while reducing training time by 53.4% and parameters by 23.1%. Increasing encoder dropout did not improve observed accuracy. These are single-run comparisons, not statistically established effects.

An earlier exploratory run recorded 51.59% accuracy (majority-class behavior), and a modified-pooling run recorded 79.77%. These values are recorded in the notebook, but the original architecture was overwritten and the initial evaluation cell does not contain a fit call. Therefore these are historical observations, not a verified controlled baseline comparison; the pooling change alone cannot be credited with the improvement. The four-run table above is the primary controlled comparison.

## LSTM results
The official Jena Climate example uses a 32-unit LSTM and a dense scalar output to forecast standardized temperature. The model was trained for 10 epochs; the best validation checkpoint was restored for evaluation.

| Metric | Value |
|---|---:|
| Parameters | 5,153 |
| Validation MSE | 0.126709 |
| Validation MAE | 0.280279 |
| Validation RMSE | 0.355962 |

![LSTM loss](results/lstm/lstm_loss.png)

These errors are in standardized temperature units (MSE in squared units), not degrees Celsius. No independent test metric is reported. Classification accuracy and forecasting MSE cannot be compared directly.

## Reflection
The LSTM was easier for me to interpret because it processes sequential observations through a recurrent hidden state and produces a single forecast. The Transformer required more attention to tensor dimensions, attention heads, residual connections and pooling. The experiments taught me that increasing model complexity does not necessarily improve performance: fewer blocks gave the best validation loss, while smaller heads reduced computational cost without an observed accuracy penalty.

## Limitations
The Transformer encoder normalizes a singleton feature axis, which can suppress input-dependent branch information; the experiments do not establish that attention itself drives classification. A future experiment could project inputs to a multi-feature embedding and introduce positional information. The test set was evaluated repeatedly during exploration, so results should not be described as an untouched final test. All four benchmark runs reached 20 epochs; longer training and repeated seeds could change conclusions. Timing is hardware-dependent. Saved models and CSV files were packaged from the original runs, not independently retrained.

## Reproduction
Open the notebooks in Google Colab with a GPU runtime. Run Transformer data loading and model definition cells, then the controlled benchmark cell and plotting cells. The earlier exploratory cells and hard-coded historical metrics are retained for provenance, not as a clean baseline reproduction. Run the LSTM notebook in order, including the final evaluation/export cell. Internet access is required for dataset downloads. The notebooks use Keras, TensorFlow, NumPy, pandas, matplotlib and scikit-learn. Exact package versions were not captured.

## Sources
- [Keras Transformer time-series classification example](https://keras.io/examples/timeseries/timeseries_classification_transformer/)
- [Keras weather forecasting example](https://keras.io/examples/timeseries/timeseries_weather_forecasting/)
- FordA dataset via the repository linked in the Transformer notebook; Jena Climate dataset via the official Keras example.
