# transformer-datasets

Datasets for [transformer-oc](https://github.com/SegmentLinking/transformer-oc): CMS Phase-2 (PU200) simulation turned into one PyTorch Geometric graph per event.

## Pipeline

```
step2 RAW (GEN-SIM-DIGI-RAW)
    │  cmssw/trackingntuple_maker.sh     (CMSSW, cmsRun)
    ▼
trackingntuple_<name>.root
    │  cmssw/lstntuple_maker.sh          (CMSSW, LST standalone)
    ▼
LSTNtuple_<name>.root
    │  transformer_datasets.t3_processing (Python)
    ▼
{train,val}/graph_<N>.pt
```

The first two stages run in a CMSSW environment, which the scripts set up themselves from `/cvmfs` if `cmsRun` or `lst_cpu` isn't already on the `PATH`. Only the last stage is Python.

## Layout

- `cmssw/`: shell scripts for the CMSSW stages.
- `samples/<sample>/`: input file lists, one path per line. `relval.txt` lists the step2 files and `trackingntuple.txt` lists the tracking ntuples made from them.
- `src/transformer_datasets/`: the Python package. `t3_processing.py` builds the graphs and `constants.py` holds the ntuple column names.
- `tests/`: unit tests for the Python package.

## Setup

The CMSSW stages need a CMSSW release area with LST built (default: `/ceph/users/atuna/CMSSW_20_1_0_pre2/src`). Override it with `CMSSW_SRC` for `trackingntuple_maker.sh`, or edit `CMSSW_SRC` in `lstntuple_maker.sh`.

For the Python stage, install the package into a virtual environment (Python ≥ 3.10):

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -e .
```

The CPU build of torch is enough. Graph building doesn't use a GPU.

## Usage

### 1. Tracking ntuples

Run from the directory where the outputs should go. For example:

```bash
# voms-proxy-init -voms cms -hours 96, if necessary
cd samples/qcd/
for F in $(cat relval.txt); do ../../cmssw/trackingntuple_maker.sh $F; done
```

### 2. LST ntuples

`lstntuple_parallel.sh` runs `lstntuple_maker.sh` over every file listed in `trackingntuple.txt` in the current directory. Outputs are `LSTNtuple_<name>.root`. For example:

```bash
cd samples/qcd/
../../cmssw/lstntuple_parallel.sh
```

### 3. Graphs

```bash
cd samples/qcd/
python -m transformer_datasets.t3_processing --input LSTNtuple_*.root --output graphs/ --seed 42
```

Run with `--help` for all options (`--n_events`, `--split`, `--nofakes`, `--overwrite`, ...).

Each `graph_<N>.pt` is a `torch_geometric.data.Data`.

transformer-oc depends on the column order of `x`: if you add, remove or reorder features, update the normalization and the η/φ column indices there too.

### 3b. MD datasets (experimental)

An alternative to the T3 graphs, with one node per outer-tracker MD instead of per T3:

```bash
venv/bin/python -m transformer_datasets.md_processing --input LSTNtuple_*.root --output md_events/ --seed 42
```

Each `event_<N>.pt` is a plain dict of tensors (no PyG), loadable with `torch.load(path, weights_only=True)`. See the module docstring for the keys.

## Tests

```bash
pytest
```

## Shortcuts

Here's a sequence of commands to process from tracking ntuples to LSTNtuples to torch datasets.

```bash
cd samples/qcd/
  ../../cmssw/lstntuple_parallel.sh && \
  mkdir lstntuple_allsim && \
  mv LSTNtuple_*root lstntuple_allsim/ && \
  ../../venv/bin/python -m transformer_datasets.md_processing --input lstntuple_allsim/LSTNtuple_*.root --output pt/ --seed 42 && \\
  echo "Done"
```

## Finding relval (release validation) datasets

Here are a few commands for browsing relval datasets.

List all RelVal datasets:

```basg
dasgoclient -query="dataset dataset=/RelVal*/CMSSW_20_*/*"
```

List a particular RelVal, namely `RelValDoubleMuFlatPt1To100`:

```bash
dasgoclient -query="dataset dataset=/RelValDoubleMuFlatPt1To100/CMSSW_20_*/*"
```

Get information about a particular RelVal dataset, such as size in bytes, number of files, and number of events:

```bash
dasgoclient -query="summary dataset=/RelValDoubleMuFlatPt1To100/CMSSW_20_1_0_pre1-PU_150X_mcRun4_realistic_v1_RV302_Run4D121_PU200-v1/GEN-SIM-DIGI-RAW"
```

List local file names (LFN) about a particular RelVal dataset for xrootd access:

```bash
dasgoclient -query="file dataset=/RelValDoubleMuFlatPt1To100/CMSSW_20_1_0_pre1-PU_150X_mcRun4_realistic_v1_RV302_Run4D121_PU200-v1/GEN-SIM-DIGI-RAW"
```
