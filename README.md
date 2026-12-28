# Transient-based leak localization in pipelines with unknown features using a pipeline-specific neural network

Code of a pipeline-specific neural network that locates leaks from the pressure signal of one transient test. The valve
at the end of a pipeline is closed, and the reflections of the pressure wave depend on the leak locations. The actual
pipeline may also contain impedance changes and dead-end side branches that its drawing does not show, and they reflect
the wave as well. The network is therefore trained on simulated transient tests of one pipeline with a fixed drawing and
random leaks, unknown pipe features, wall properties and sensor errors. It returns the probability of a leak along the
pipeline, three candidate locations and the detected leaks.

![Output for a measured signal](docs/branched.png)

Measured signal of the branched Perugia pipeline (above) and output of the network (below). The filled circle is the
detected leak. The leak lies at 234.0 m and the side branch, which is not given to the network, at 197.8 m.

## Layout

```
leaknet/
  transient.py          method of characteristics for many pipelines at once
  samples.py            random states of a pipeline, their simulated tests and signals, training targets
  network.py            inputs, transformer encoder, loss function and candidate locations
  training.py           simulation and training on one GPU
  evaluation.py         recall, precision and the threshold of the detected leaks
  signals.py            measured signals in the form of the simulated ones
configs/
  leaknet.py            settings of the paper
  branched.py           side branches of up to half the pipeline length, for the branched pipeline
  no_features.py        training without unknown pipe features
train.py                trains the network of one pipeline
build_sets.py           validation set and test sets
evaluate.py             threshold from the validation set, performance on the test sets
localize.py             leaks in a measured signal
```

## Requirements

Python 3.11 and one CUDA GPU. `requirements.txt` pins the versions this code was run with:

```bash
pip install -r requirements.txt
```

## Running

Training simulates 8,000,000 transient tests and takes about 1.1 h on an idle NVIDIA L40. The validation set then gives the
thresholds of the network, and everything goes to `results/`:

```bash
python train.py --config.pipeline=chamran
python build_sets.py --config.pipeline=chamran
python evaluate.py --config.pipeline=chamran
```

The pipelines are `chamran`, `perugia` and `perugia_branched`, and the last one uses `--config=configs/branched.py`.
Other runs have another `--config.seed`. For another pipeline, its length, diameter, wave speed and reservoir head are
added to `PIPELINES` in `leaknet/samples.py`.

The trained network reads a measured signal with the steady-state flow rate in l/s and optionally a baseline signal of
the intact pipeline (`--base_signal`):

```bash
python localize.py --config=configs/branched.py --signal=initialP2H.txt --flow=1.26 --plot=branched.png
```

```
 234.2 m  score 0.984  detected leak
 244.4 m  score 0.071  candidate location
  13.2 m  score 0.063  candidate location
```

## Measured signals

The signals are not part of this repository and can be downloaded from their publishers.

| Signal | File | Flow rate (l/s) | Source |
|---|---|---|---|
| Chamran pipeline, two leaks | `Chamran_Exp.mat` | 0.95 | [10.5281/zenodo.6413965](https://doi.org/10.5281/zenodo.6413965), folder `Experimental Datasets` |
| Chamran pipeline, intact | `IntactRPV.xls` | from the first rise | [10.5281/zenodo.22842966](https://doi.org/10.5281/zenodo.22842966), `Data.rar` |
| Perugia pipeline, one leak | `Perugia_test.mat` | from the first rise | [10.5281/zenodo.6413965](https://doi.org/10.5281/zenodo.6413965), folder `Experimental Datasets` |
| Branched Perugia pipeline, one leak | `initialP2H.txt` | 1.26 | [10.5281/zenodo.6988558](https://doi.org/10.5281/zenodo.6988558), `experimentalhead.zip` |

`localize.py` calculates the flow rate from the first pressure rise when `--flow` is not given.

## Results

Simulated test sets, mean of the Chamran and the Perugia pipeline and of three runs. Both recall measures count leaks
of at least 30 % of the flow rate at the valve, and a leak is located within 2 % of the pipeline length.

| Test set | Baseline signal | Top-3 recall | Mean localization error (m) | Recall | Precision |
|---|---|---|---|---|---|
| In-distribution | without | 0.951 | 2.2 | 0.851 | 0.968 |
| | with | 0.970 | 1.6 | 0.903 | 0.965 |
| Out-of-distribution | without | 0.829 | 5.9 | 0.624 | 0.873 |
| | with | 0.897 | 3.3 | 0.760 | 0.893 |

A network is trained for one pipeline and for the ranges in `leaknet/samples.py`. Outside of these ranges, the detected
leaks are less reliable. The paper gives the results for the measured signals and their limits.

## Citation

```bibtex
@article{hwang2026leak,
  title  = {Transient-based leak localization in pipelines with unknown features using a pipeline-specific neural network},
  author = {Hwang, Mikyung and Choi, Minseok},
  year   = {2026}
}
```

## License

MIT, see `LICENSE`.
