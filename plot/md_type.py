"""
Plot "md_type" in barrel and endcap regions.

md_type refers to the type of module, either 2S or PS.
md_type=0 is 2S and md_type=1 is PS.

Run with:
> apptainer exec ~/ml-tracking.sif python3 plot/md_type.py
"""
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
    f"{LSTDIR}/LSTNtuple_21823291-21b2-4ad1-894b-ccc946496792.root",
    f"{LSTDIR}/LSTNtuple_239241ef-8757-4888-ae0a-9e445f525254.root",
    f"{LSTDIR}/LSTNtuple_2f48fd37-d674-47e4-9d64-6db1c0b149c9.root",
]
PDFNAME = "md_type.pdf"
COLUMNS = [
    "md_anchor_x",
    "md_anchor_y",
    "md_anchor_z",
    "md_layer",
    "md_type",
    "md_isPLS",
]
BARREL_LAYERS = [1, 2, 3, 4, 5, 6]
ENDCAP_LAYERS = [7, 8, 9, 10, 11, 12]
TYPE_2S = 0
TYPE_PS = 1
R_BINS = np.linspace(0, 120, 181)
Z_BINS = np.linspace(-320, 320, 181)
X_BINS = np.linspace(-120, 120, 181)
Y_BINS = np.linspace(-120, 120, 181)
CMIN = 0.5
CMAP = "rainbow"

def main():
    data = ak.concatenate([get_data(fn) for fn in LSTNTUPLES])
    with PdfPages(PDFNAME) as pdf:
        plot(data, pdf)


def get_data(fname: str) -> ak.Array:
    with uproot.open(fname) as root_file:
        tree = root_file["tree"]
        return tree.arrays(COLUMNS)


def plot(data: ak.Array, pdf: PdfPages) -> None:

    args2d = dict(cmin=CMIN, cmap=CMAP)
    argscb = dict(label="MDs", pad=0.01)
    md_x = ak.flatten(data["md_anchor_x"]).to_numpy()
    md_y = ak.flatten(data["md_anchor_y"]).to_numpy()
    md_z = ak.flatten(data["md_anchor_z"]).to_numpy()
    md_r = np.hypot(md_x, md_y)
    md_isPLS = ak.flatten(data["md_isPLS"]).to_numpy()
    md_layer = ak.flatten(data["md_layer"]).to_numpy()
    md_type = ak.flatten(data["md_type"]).to_numpy()
    barrel = np.isin(md_layer, BARREL_LAYERS) & ~md_isPLS
    endcap = np.isin(md_layer, ENDCAP_LAYERS) & ~md_isPLS

    # type
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.hist(md_type[~md_isPLS])
    ax.set_xlabel("MD Type")
    ax.set_ylabel("MDs")
    pdf.savefig(fig)
    plt.close(fig)

    # barrel: rz for each type
    for md_type_val, md_type_label in [
        (TYPE_2S, "2S"),
        (TYPE_PS, "PS"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 8))
        mask = barrel & (md_type == md_type_val)
        _, _, _, im = ax.hist2d(md_z[mask], md_r[mask], bins=[Z_BINS, R_BINS], **args2d)
        fig.colorbar(im, ax=ax, **argscb)
        ax.set_xlabel("Z [cm]")
        ax.set_ylabel("R [cm]")
        ax.set_title(f"Barrel {md_type_label}")
        pdf.savefig(fig)
        plt.close(fig)

    # endcap: rz for each type
    for md_type_val, md_type_label in [
        (TYPE_2S, "2S"),
        (TYPE_PS, "PS"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 8))
        mask = endcap & (md_type == md_type_val)
        _, _, _, im = ax.hist2d(md_z[mask], md_r[mask], bins=[Z_BINS, R_BINS], **args2d)
        fig.colorbar(im, ax=ax, **argscb)
        ax.set_xlabel("Z [cm]")
        ax.set_ylabel("R [cm]")
        ax.set_title(f"Endcap {md_type_label}")
        pdf.savefig(fig)
        plt.close(fig)

    # endcap: xy for each type
    for md_type_val, md_type_label in [
        (TYPE_2S, "2S"),
        (TYPE_PS, "PS"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 8))
        mask = endcap & (md_type == md_type_val)
        _, _, _, im = ax.hist2d(md_x[mask], md_y[mask], bins=[X_BINS, Y_BINS], **args2d)
        fig.colorbar(im, ax=ax, **argscb)
        ax.set_xlabel("X [cm]")
        ax.set_ylabel("Y [cm]")
        ax.set_title(f"Endcap {md_type_label}")
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
