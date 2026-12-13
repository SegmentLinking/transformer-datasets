import uproot
import awkward as ak
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import rcParams
rcParams.update(
    {
        "font.size": 16,
        "figure.figsize": (8, 8),
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "axes.grid": True,
        "axes.grid.which": "both",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.1,
        "grid.color": "gray",
        "figure.subplot.left": 0.13,
        "figure.subplot.bottom": 0.09,
        "figure.subplot.right": 0.95,
        "figure.subplot.top": 0.95,
    }
)

LSTDIR = "/ceph/users/atuna/work/cms_tracking_ml/transformer-datasets/samples/ttbar/nominal_pre6"
LSTNTUPLES = [
    f"{LSTDIR}/LSTNtuple_101b722e-bc54-4136-b7c4-1204e1373674.root",
    f"{LSTDIR}/LSTNtuple_16926f45-3156-4fda-8459-5d95ecfea0f0.root",
    # f"{LSTDIR}/LSTNtuple_21823291-21b2-4ad1-894b-ccc946496792.root",
    # f"{LSTDIR}/LSTNtuple_239241ef-8757-4888-ae0a-9e445f525254.root",
    # f"{LSTDIR}/LSTNtuple_2f48fd37-d674-47e4-9d64-6db1c0b149c9.root",
]
PDFNAME = "md_pt_vs_sim_pt.pdf"
COLUMNS = [
    "md_isPLS",
    "md_pt",
    "md_simIdx",
    "sim_pt",
    "sim_q",
]
CMIN = 0.5
CMAP = "rainbow"
PT_BINS = np.linspace(-10, 10, 201)


def main():
    data = ak.concatenate([get_data(fn) for fn in LSTNTUPLES])
    with PdfPages(PDFNAME) as pdf:
        plot(data, pdf)


def get_data(fname: str) -> ak.Array:
    with uproot.open(fname) as root_file:
        tree = root_file["tree"]
        return tree.arrays(COLUMNS)


def plot(data: ak.Array, pdf: PdfPages) -> None:

    md_isPLS = ak.flatten(data["md_isPLS"]).to_numpy()
    md_pt = ak.flatten(data["md_pt"]).to_numpy()
    md_simIdx = ak.flatten(data["md_simIdx"]).to_numpy()
    sim_pt = ak.flatten(data["sim_pt"]).to_numpy()
    sim_q = ak.flatten(data["sim_q"]).to_numpy()

    # count number of sim per event [ [event_0, ...], [event_1, ...], ...]
    sim_n = ak.num(data["sim_pt"])
    sim_offset = np.cumsum(ak.num(data["sim_pt"]).to_numpy()) - ak.num(data["sim_pt"]).to_numpy()

    # and tile sim_n to match the flattened MD array
    sim_n = np.repeat(sim_n, ak.num(data["md_pt"])).to_numpy()
    sim_offset = np.repeat(sim_offset, ak.num(data["md_pt"]).to_numpy())

    # mask for matched MDs
    md_mask = (md_simIdx >= 0) & (md_simIdx < sim_n) & ~md_isPLS

    # match MDs to sim tracks
    md_sim_pt = np.full(md_pt.shape, np.nan)
    md_sim_q = np.full(md_pt.shape, np.nan)
    md_sim_pt[md_mask] = sim_pt[md_simIdx[md_mask] + sim_offset[md_mask]]
    md_sim_q[md_mask] = sim_q[md_simIdx[md_mask] + sim_offset[md_mask]]

    fig, ax = plt.subplots(figsize=(8, 8))
    _, _, _, im = ax.hist2d(
        md_pt[md_mask],
        md_sim_q[md_mask] * md_sim_pt[md_mask],
        bins=[PT_BINS, PT_BINS],
        cmap=CMAP,
        cmin=CMIN,
    )
    fig.colorbar(im, ax=ax, pad=0.01, label="MDs")
    ax.set_xlabel("md_pt")
    ax.set_ylabel("sim_q * sim_pt")
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    main()
