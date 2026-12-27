# Transient-based leak localization in pipelines with unrecorded features using a pipeline-specific neural network

Code of a pipeline-specific neural network that locates leaks from the pressure record of one hydraulic transient
test. The valve at the end of a pipeline is closed, and the reflections of the pressure wave contain the positions
of the leaks. An installed pipeline may also contain section changes and dead-end branches that its drawing does
not show, and they reflect the wave as well. The network is therefore trained on simulated tests of one pipeline
with a fixed drawing and random leaks, unrecorded features, wall properties and sensor errors. It returns the
probability of a leak along the pipeline, three candidate locations and the leaks that it reports.

![Output for a measured record](docs/branched.png)

Measured record of the branched Perugia pipeline (above) and output of the network (below). The filled circle is
the reported leak. The leak lies at 234.0 m and the branch, which is not given to the network, at 197.8 m.

## Layout

```
leaknet/
  transient.py          method of characteristics for many pipelines at once
  problems.py           random states of a pipeline, their simulated tests and records, training targets
  network.py            inputs, transformer encoder, loss and candidate locations
  training.py           simulation and training on one GPU
  evaluation.py         recall, precision and the threshold of the reported leaks
  records.py            measured records in the form of the simulated ones
configs/
  leaknet.py            settings of the paper
  branched.py           branches of up to half the pipeline length, for the branched pipeline
  no_features.py        training without unrecorded features
train.py                trains the network of one pipeline
build_problems.py       validation and test problems
evaluate.py             threshold from the validation problems, performance on the test problems
localize.py             leaks in a measured record
```

## Requirements

Python 3.11 and one CUDA GPU. `requirements.txt` pins the versions this code was run with:

```bash
pip install -r requirements.txt
```

## Running

Training simulates 8,000,000 problems and takes 0.8 h on an NVIDIA L40. The validation problems then set the
thresholds of the network, and everything goes to `results/`:

```bash
python train.py --config.pipeline=chamran
python build_problems.py --config.pipeline=chamran
python evaluate.py --config.pipeline=chamran
```

The pipelines are `chamran`, `perugia` and `perugia_branched`, and the last one uses `--config=configs/branched.py`.
Other runs have another `--config.seed`. For another pipeline, its length, diameter, wave speed and static head are
added to `PIPELINES` in `leaknet/problems.py`.

The trained network reads a measured record, with the flow before the closure in l/s and optionally a record of the
leak-free pipeline (`--base_record`):

```bash
python localize.py --config=configs/branched.py --record=initialP2H.txt --flow=1.26 --plot=branched.png
```

```
 230.2 m  score 0.973  reported leak
 175.4 m  score 0.078  candidate location
  88.2 m  score 0.065  candidate location
```

## Measured records

The records are not part of this repository and can be downloaded from their publishers.

| Record | File | Flow (l/s) | Source |
|---|---|---|---|
| Chamran pipeline, two leaks | `Chamran_Exp.mat` | 0.95 | [10.5281/zenodo.6413965](https://doi.org/10.5281/zenodo.6413965), folder `Experimental Datasets` |
| Chamran pipeline, leak-free | `IntactRPV.xls` | from the first rise | [10.5281/zenodo.22842966](https://doi.org/10.5281/zenodo.22842966), `Data.rar` |
| Perugia pipeline, one leak | `Perugia_test.mat` | from the first rise | [10.5281/zenodo.6413965](https://doi.org/10.5281/zenodo.6413965), folder `Experimental Datasets` |
| Branched Perugia pipeline, one leak | `initialP2H.txt` | 1.26 | [10.5281/zenodo.6988558](https://doi.org/10.5281/zenodo.6988558), `experimentalhead.zip` |

`localize.py` calculates the flow from the first pressure rise when `--flow` is not given.

## Results

Simulated test problems, mean of the Chamran and the Perugia pipeline and of three runs. Recall counts leaks of at
least 30 % of the flow at the valve, and a leak is found within 2 % of the pipeline length.

| Test problems | Leak-free record | Candidate recall | Mean error (m) | Reported recall | Precision |
|---|---|---|---|---|---|
| In range | without | 0.957 | 2.2 | 0.864 | 0.962 |
| | with | 0.964 | 1.8 | 0.896 | 0.967 |
| Out of range | without | 0.887 | 3.5 | 0.767 | 0.830 |
| | with | 0.928 | 2.5 | 0.834 | 0.891 |

A network is trained for one pipeline and for the ranges in `leaknet/problems.py`. Outside of these ranges, the
reported leaks are less reliable. The paper gives the results for the measured records and their limits.

## Citation

```bibtex
@article{hwang2026leak,
  title  = {Transient-based leak localization in pipelines with unrecorded features using a pipeline-specific neural network},
  author = {Hwang, Mikyung and Choi, Minseok},
  year   = {2026}
}
```

## License

MIT, see `LICENSE`.
