from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import sem
from PIL import Image, ImageChops
# Reproducible export: interactive pylustrator disabled; saved layout commands retained.


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / 'data/experiment_1/trials.csv'

PANEL_A_PATH = ROOT / 'code/figures/assets/Figure1_panelA.png'

OUTPUT_DIR = ROOT / 'outputs/figure1'

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD INPUTS
# ============================================================

df = pd.read_csv(DATA_PATH)
assert len(df) == 22519 and df['participant_new'].nunique() == 78
assert set(df['participant_new']) == set(range(1,79))
assert df['selected_angle'].notna().all()
np.testing.assert_array_equal(
    df['effect'].eq('Motion repulsion'),
    np.sign(df['angle_diff_rdk1_rdk2']) * df['corrected_error_distance'] > 0,
)



def crop_white_margins(image_path):

    image = Image.open(
        image_path
    ).convert("RGB")

    background = Image.new(
        "RGB",
        image.size,
        (255, 255, 255)
    )

    diff = ImageChops.difference(
        image,
        background
    )

    bbox = diff.getbbox()

    if bbox:
        image = image.crop(bbox)

    return np.asarray(image)


# NOTE:
# This is exactly the same automatic white-margin crop as before.
# No additional cropping is being applied.
panel_a = crop_white_margins(
    PANEL_A_PATH
)


# ============================================================
# COMMON STYLES
# ============================================================

experiment_order = [
    "1-property",
    "2-properties",
    "3-properties",
    "4-properties",
]


experiment_styles_MRE = {

    "1-property": {
        "color": "mediumspringgreen",
        "label": "1-Property",
    },

    "2-properties": {
        "color": "limegreen",
        "label": "2-Properties",
    },

    "3-properties": {
        "color": "green",
        "label": "3-Properties",
    },

    "4-properties": {
        "color": "darkgreen",
        "label": "4-Properties",
    },
}


# ============================================================
# PANEL A
# Experimental design
# ============================================================

def plot_panel_A(
    ax,
    image
):

    ax.imshow(image)

    ax.axis(
        "off"
    )


# ============================================================
# PANEL B — TOP
# Signed mean error distance
# + individual participant means
# ============================================================

def plot_panel_B_top(
    ax,
    df
):

    # Fixed RNG so participant dots reproduce identically
    rng = np.random.default_rng(12345)

    # --------------------------------------------------------
    # Subject-level means
    # --------------------------------------------------------

    subject_means = (
        df.groupby(
            [
                "participant_new",
                "Experiment",
                "angle_diff_rdk1_rdk2"
            ],
            as_index=False
        )["corrected_error_distance"]
        .mean()
        .rename(
            columns={
                "corrected_error_distance": "mean_error_distance"
            }
        )
    )

    # --------------------------------------------------------
    # Group mean + SEM
    # --------------------------------------------------------

    means_sems = (
        subject_means
        .groupby(
            [
                "Experiment",
                "angle_diff_rdk1_rdk2"
            ]
        )["mean_error_distance"]
        .agg(["mean", sem])
        .reset_index()
    )

    # --------------------------------------------------------
    # Jitter configuration
    # --------------------------------------------------------

    jitter_width = 3

    experiment_jitter_offsets = [
        -7,
        -3.5,
        3.5,
        7
    ]

    # --------------------------------------------------------
    # Individual participant means
    # --------------------------------------------------------

    for i, experiment in enumerate(experiment_order):

        exp_subject_means = subject_means[
            subject_means["Experiment"] == experiment
        ]

        style = experiment_styles_MRE[experiment]

        jitter = (
            experiment_jitter_offsets[i]
            + (
                rng.random(len(exp_subject_means)) - 0.5
            ) * jitter_width
        )

        ax.scatter(
            exp_subject_means["angle_diff_rdk1_rdk2"] + jitter,
            exp_subject_means["mean_error_distance"],
            color=style["color"],
            alpha=0.25,
            s=18,
            edgecolor="none",
            zorder=1
        )

    # --------------------------------------------------------
    # Group mean ± SEM
    # --------------------------------------------------------

    for i, experiment in enumerate(experiment_order):

        group = means_sems[
            means_sems["Experiment"] == experiment
        ]

        style = experiment_styles_MRE[experiment]

        mean_positions = (
            group["angle_diff_rdk1_rdk2"]
            + experiment_jitter_offsets[i]
        )

        ax.errorbar(
            mean_positions,
            group["mean"],
            yerr=group["sem"],
            fmt="-o",
            color=style["color"],
            capsize=4,
            linewidth=1.8,
            markersize=4.5,
            zorder=3
        )

    # --------------------------------------------------------
    # Grid/reference lines
    # --------------------------------------------------------

    yticks = [-10, -5, 0, 5, 10]

    for y in yticks:
        ax.axhline(
            y,
            color="lightgrey",
            linewidth=0.5,
            alpha=0.7
        )

    # No black horizontal zero line.
    # Keep vertical zero reference.
    ax.axvline(
        0,
        color="black",
        linewidth=1.0,
        alpha=0.7
    )

    # --------------------------------------------------------
    # Axes
    # --------------------------------------------------------

    ax.set_xticks(
        [-90, -60, -30, 0, 30, 60, 90]
    )

    ax.set_yticks(yticks)

    ax.set_ylim(-12, 12)
    ax.set_xlim(-110, 110)

    ax.tick_params(
        axis="both",
        labelsize=8
    )

    ax.set_xlabel(
        "Angular separation (°)",
        fontsize=9,
        fontweight="bold"
    )

    ax.set_ylabel(
        "Mean error distance (°)",
        fontsize=9,
        fontweight="bold"
    )

    # --------------------------------------------------------
    # Formatting
    # --------------------------------------------------------

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")

    ax.tick_params(
        bottom=False,
        left=False
    )

    ax.set_axisbelow(True)

    ax.yaxis.grid(
        True,
        color="gainsboro"
    )

    ax.xaxis.grid(False)


# ============================================================
# PANEL B — BOTTOM
# Mean repulsion-positive MRE at absolute separations
# + individual participant means
# ============================================================

def plot_panel_B_bottom(
    ax,
    df
):

    rng = np.random.default_rng(54321)

    # --------------------------------------------------------
    # Subject-level means
    # --------------------------------------------------------

    # Approved analysis estimand: normalize at TRIAL level, pool +/- angles
    # within participant, then weight participants equally for group estimates.
    trial_values = df.assign(
        abs_angle_diff=df['angle_diff_rdk1_rdk2'].abs(),
        signed_repulsion=(np.sign(df['angle_diff_rdk1_rdk2']) * df['corrected_error_distance']),
    )
    subject_means = (
        trial_values.groupby(
            ['participant_new', 'Experiment', 'abs_angle_diff'], as_index=False
        )['signed_repulsion'].mean()
        .rename(columns={'signed_repulsion': 'mean_signed_mre'})
    )
    means_sems = (
        subject_means.groupby(['Experiment', 'abs_angle_diff'])['mean_signed_mre']
        .agg(mean='mean', sem=sem, n_participants='count').reset_index()
    )
    subject_means.to_csv(OUTPUT_DIR / 'lower_MED_participant_estimates.csv', index=False)
    means_sems.to_csv(OUTPUT_DIR / 'lower_MED_group_statistics.csv', index=False)

    jitter_width = 3

    experiment_jitter_offsets = [
        -7,
        -3.5,
        3.5,
        7
    ]

    # --------------------------------------------------------
    # Individual participant points
    # --------------------------------------------------------

    for i, experiment in enumerate(experiment_order):

        exp_subject_means = subject_means[
            subject_means["Experiment"] == experiment
        ]

        style = experiment_styles_MRE[experiment]

        jitter = (
            experiment_jitter_offsets[i]
            + (
                rng.random(len(exp_subject_means)) - 0.5
            ) * jitter_width
        )

        ax.scatter(
            exp_subject_means["abs_angle_diff"] + jitter,
            exp_subject_means["mean_signed_mre"],
            color=style["color"],
            alpha=0.25,
            s=18,
            edgecolor="none",
            zorder=1
        )

    # --------------------------------------------------------
    # Group mean ± SEM
    # --------------------------------------------------------

    for i, experiment in enumerate(experiment_order):

        group = means_sems[
            means_sems["Experiment"] == experiment
        ]

        style = experiment_styles_MRE[experiment]

        mean_positions = (
            group["abs_angle_diff"]
            + experiment_jitter_offsets[i]
        )

        ax.errorbar(
            mean_positions,
            group["mean"],
            yerr=group["sem"],
            fmt="-o",
            color=style["color"],
            capsize=4,
            linewidth=1.8,
            markersize=4.5,
            zorder=3
        )

    # --------------------------------------------------------
    # Grid
    # --------------------------------------------------------

    yticks = [-4, -2, 0, 2, 4, 6, 8, 10]

    for y in yticks:
        ax.axhline(
            y,
            color="lightgrey",
            linewidth=0.5,
            alpha=0.7
        )

    # --------------------------------------------------------
    # Axes
    # --------------------------------------------------------

    ax.set_xticks([30, 60, 90])
    ax.set_yticks(yticks)

    ax.set_ylim(-5, 10)
    ax.set_xlim(15, 115)

    ax.tick_params(
        axis="both",
        labelsize=8
    )

    ax.set_xlabel(
        "Absolute angular separation (°)",
        fontsize=9,
        fontweight="bold"
    )

    ax.set_ylabel(
        "Mean signed MRE (°)",
        fontsize=9,
        fontweight="bold"
    )

    # --------------------------------------------------------
    # Formatting
    # --------------------------------------------------------

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")

    ax.tick_params(
        bottom=False,
        left=False
    )

    ax.set_axisbelow(True)

    ax.yaxis.grid(
        True,
        color="gainsboro"
    )

    ax.xaxis.grid(False)
    

# ============================================================
# PANEL C — LEFT
# Repulsion proportion
# ============================================================

def plot_panel_C_left(
    ax,
    df,
    participant_col="participant_new",
    experiment_col="Experiment",
    selected_angle_col="selected_angle",
    ori_col="ori_rdk2",
    angle_col="angle_diff_rdk1_rdk2",
    ylim=(0.0, 1.0)
):

    def adjust_angle(angle):
        return angle - 360 if angle > 180 else angle

    jitter_offsets = {
        "1-property": -5,
        "2-properties": -2.5,
        "3-properties": 2.5,
        "4-properties": 5
    }

    overall_x_positions = {
        "1-property": -140,
        "2-properties": -132,
        "3-properties": -124,
        "4-properties": -116
    }

    for experiment in experiment_order:

        style = experiment_styles_MRE[experiment]

        df_exp = df[
            df[experiment_col] == experiment
        ].copy()

        df_exp = df_exp.dropna(
            subset=[selected_angle_col]
        )

        if df_exp.empty:
            continue

        # ----------------------------------------------------
        # Define attraction / repulsion
        # ----------------------------------------------------

        # Use the validated wrapped-error classification without changing trials.
        df_exp['is_repulsion'] = df_exp['effect'].eq('Motion repulsion').astype(int)
        np.testing.assert_array_equal(
            df_exp['is_repulsion'],
            (np.sign(df_exp[angle_col]) * df_exp['corrected_error_distance'] > 0).astype(int),
        )

        # ----------------------------------------------------
        # Subject proportions by angle
        # ----------------------------------------------------

        subject_angle = (
            df_exp
            .groupby(
                [
                    participant_col,
                    angle_col
                ],
                observed=True
            )["is_repulsion"]
            .mean()
            .reset_index(
                name="repulsion_proportion"
            )
        )

        # ----------------------------------------------------
        # Group mean + SEM
        # ----------------------------------------------------

        angle_summary = (
            subject_angle
            .groupby(
                angle_col,
                observed=True
            )["repulsion_proportion"]
            .agg(
                mean="mean",
                std="std",
                subject_count="count"
            )
            .reset_index()
        )

        angle_summary["sem"] = (
            angle_summary["std"]
            / np.sqrt(
                angle_summary["subject_count"]
            )
        )

        # ----------------------------------------------------
        # Overall proportion per participant
        # ----------------------------------------------------

        subject_overall = (
            df_exp
            .groupby(
                participant_col,
                observed=True
            )["is_repulsion"]
            .mean()
            .reset_index(
                name="repulsion_proportion"
            )
        )

        overall_mean = (
            subject_overall[
                "repulsion_proportion"
            ].mean()
        )

        overall_sem = (
            subject_overall[
                "repulsion_proportion"
            ].std()
            / np.sqrt(
                len(subject_overall)
            )
        )

        subject_angle.assign(Experiment=experiment).to_csv(
            OUTPUT_DIR / f'frequency_subject_angles_{experiment}.csv', index=False)
        angle_summary.assign(Experiment=experiment).to_csv(
            OUTPUT_DIR / f'frequency_group_angles_{experiment}.csv', index=False)
        subject_overall.assign(Experiment=experiment).to_csv(
            OUTPUT_DIR / f'frequency_subject_overall_{experiment}.csv', index=False)

        color = style["color"]
        jitter = jitter_offsets[experiment]

        # ----------------------------------------------------
        # Overall bars
        # ----------------------------------------------------

        ax.bar(
            overall_x_positions[experiment],
            overall_mean,
            yerr=overall_sem,
            color=color,
            alpha=0.85,
            width=6,
            capsize=4,
            edgecolor="black",
            linewidth=0.8,
            zorder=2
        )

        # ----------------------------------------------------
        # Individual subject dots
        # ----------------------------------------------------

        ax.scatter(
            subject_angle[angle_col] + jitter,
            subject_angle["repulsion_proportion"],
            color=color,
            alpha=0.25,
            s=18,
            edgecolor="none",
            zorder=1
        )

        # ----------------------------------------------------
        # Group mean ± SEM
        # ----------------------------------------------------

        group = angle_summary.sort_values(
            angle_col
        )

        ax.errorbar(
            group[angle_col] + jitter,
            group["mean"],
            yerr=group["sem"],
            fmt="-o",
            color=color,
            linewidth=1.8,
            markersize=4.5,
            capsize=4,
            zorder=3
        )

    # --------------------------------------------------------
    # Chance level
    # --------------------------------------------------------

    ax.axhline(
        0.5,
        color="firebrick",
        linestyle="--",
        linewidth=1.2
    )

    # Place label in empty central region
    ax.text(
        0,
        0.515,
        "Chance",
        color="firebrick",
        fontsize=7,
        ha="center",
        va="bottom"
    )

    # Separator between Total and angle conditions
    ax.axvline(
        -105,
        color="black",
        linewidth=1.0,
        alpha=0.6
    )

    # --------------------------------------------------------
    # X axis
    # --------------------------------------------------------

    xticks = [
        -140, -132, -124, -116,
        -90, -60, -30, 0, 30, 60, 90
    ]

    xticklabels = [
        "", "", "", "",
        "-90", "-60", "-30", "0", "30", "60", "90"
    ]

    ax.set_xticks(xticks)

    ax.set_xticklabels(
        xticklabels,
        fontsize=8
    )

    ax.text(
        -128,
        -0.08,
        "Total",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=8
    )

    ax.set_xlim(-150, 100)
    ax.set_ylim(ylim)

    ax.set_xlabel(
        "Angular separation (°)",
        fontsize=9,
        fontweight="bold"
    )

    ax.set_ylabel(
        "Repulsion proportion",
        fontsize=9,
        fontweight="bold"
    )

    ax.tick_params(
        axis="y",
        labelsize=8
    )

    ax.yaxis.grid(
        True,
        color="gainsboro"
    )

    ax.xaxis.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_axisbelow(True)


# ============================================================
# PANEL C — RIGHT
# Precision
# + shared experiment legend
# ============================================================

def plot_panel_C_right(
    ax,
    df
):

    # --------------------------------------------------------
    # Participant-level SD
    # --------------------------------------------------------

    subject_sds = (
        df.groupby(
            [
                "participant_new",
                "Experiment",
                "angle_diff_rdk1_rdk2"
            ]
        )["corrected_error_distance"]
        .std()
        .reset_index(
            name="sd_error_distance"
        )
    )

    subject_sds = (
        subject_sds.dropna(
            subset=["sd_error_distance"]
        )
    )

    # --------------------------------------------------------
    # Group mean + SEM
    # --------------------------------------------------------

    means_sems = (
        subject_sds
        .groupby(
            [
                "Experiment",
                "angle_diff_rdk1_rdk2"
            ]
        )["sd_error_distance"]
        .agg(
            mean="mean",
            sem=sem
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # Plot each cognitive-load condition
    # --------------------------------------------------------

    for experiment in experiment_order:

        group = means_sems[
            means_sems["Experiment"] == experiment
        ]

        style = experiment_styles_MRE[experiment]

        ax.errorbar(
            group["angle_diff_rdk1_rdk2"],
            group["mean"],
            yerr=group["sem"],
            fmt="-o",
            color=style["color"],

            # IMPORTANT:
            # labels are created here specifically
            # so this axis owns the shared legend.
            label=style["label"],

            linewidth=1.8,
            markersize=4.5,
            capsize=4
        )

    # --------------------------------------------------------
    # Grid
    # --------------------------------------------------------

    yticks = [5, 10, 15, 20]

    for y in yticks:

        ax.axhline(
            y,
            color="lightgrey",
            linewidth=0.5,
            alpha=0.7
        )

    # No vertical black zero line.

    # --------------------------------------------------------
    # Axes
    # --------------------------------------------------------

    ax.set_xticks(
        [-90, -60, -30, 0, 30, 60, 90]
    )

    ax.set_yticks(yticks)

    ax.set_ylim(5, 20)
    ax.set_xlim(-100, 100)

    ax.tick_params(
        axis="both",
        labelsize=8
    )

    ax.set_xlabel(
        "Angular separation (°)",
        fontsize=9,
        fontweight="bold"
    )

    ax.set_ylabel(
        "SD of error distance (°)",
        fontsize=9,
        fontweight="bold"
    )

    # --------------------------------------------------------
    # Shared experiment legend
    #
    # Precision values occupy approximately the middle/upper
    # part of the panel, leaving substantial space below.
    # --------------------------------------------------------

    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.02, 0.04),
        fontsize=7,
        frameon=False,
        ncols=2,
        handlelength=1.8,
        handletextpad=0.4,
        columnspacing=0.8,
        labelspacing=0.25,
        borderpad=0.1
    )

    # --------------------------------------------------------
    # Formatting
    # --------------------------------------------------------

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")

    ax.tick_params(
        bottom=False,
        left=False
    )

    ax.set_axisbelow(True)

    ax.yaxis.grid(
        True,
        color="gainsboro"
    )

    ax.xaxis.grid(False)

# ============================================================
# PANEL D
# Subject-level CDFs at absolute 30°
# ============================================================

def plot_panel_D(
    axes,
    df,
    absolute_angle=30,
    xlim=(-25, 25),
    participant_col="participant_new",
    experiment_col="Experiment",
    angle_col="angle_diff_rdk1_rdk2",
    error_col="corrected_error_distance",
    mean_color="forestgreen"
):

    df_plot = (
        df.copy()
    )


    df_plot = (

        df_plot.dropna(
            subset=[
                participant_col,
                experiment_col,
                angle_col,
                error_col
            ]
        )

        .copy()
    )


    # --------------------------------------------------------
    # Sign correction
    # Positive = repulsion direction
    # --------------------------------------------------------

    df_plot[
        "signed_repulsion"
    ] = (

        np.sign(
            df_plot[
                angle_col
            ].astype(float)
        )

        * df_plot[
            error_col
        ]
    )


    # --------------------------------------------------------
    # Collapse + / - angular separations
    # --------------------------------------------------------

    df_plot[
        "absolute_angle"
    ] = (

        df_plot[
            angle_col
        ]

        .astype(float)

        .abs()
    )


    df_plot = (

        df_plot[
            df_plot[
                "absolute_angle"
            ]
            == float(
                absolute_angle
            )
        ]

        .copy()
    )


    # Common grid for participant mean CDF
    x_grid = np.linspace(
        xlim[0],
        xlim[1],
        500
    )


    for ax, experiment in zip(
        axes,
        experiment_order
    ):

        df_exp = (

            df_plot[
                df_plot[
                    experiment_col
                ] == experiment
            ]

            .copy()
        )


        participant_cdfs = []


        # ----------------------------------------------------
        # Individual participants
        # ----------------------------------------------------

        for participant, df_sub in (
            df_exp.groupby(
                participant_col,
                observed=True
            )
        ):

            values = (

                df_sub[
                    "signed_repulsion"
                ]

                .dropna()

                .to_numpy()
            )


            if len(values) == 0:
                continue


            values = np.sort(
                values
            )


            cumulative = (

                np.arange(
                    1,
                    len(values) + 1
                )

                / len(values)
            )


            ax.step(

                values,

                cumulative,

                where="post",

                color="darkgrey",

                alpha=0.65,

                linewidth=1.0,

                zorder=1
            )


            cdf_grid = (

                np.searchsorted(
                    values,
                    x_grid,
                    side="right"
                )

                / len(values)
            )


            participant_cdfs.append(
                cdf_grid
            )


        # ----------------------------------------------------
        # Mean participant CDF
        # ----------------------------------------------------

        if len(
            participant_cdfs
        ) > 0:

            participant_cdfs = (
                np.vstack(
                    participant_cdfs
                )
            )


            mean_cdf = (

                participant_cdfs
                .mean(
                    axis=0
                )
            )


            ax.plot(

                x_grid,

                mean_cdf,

                color=mean_color,

                linewidth=2.5,

                zorder=4
            )


        # ----------------------------------------------------
        # Reference lines
        # ----------------------------------------------------

        ax.axvline(

            0,

            color="black",

            linewidth=1.0,

            alpha=0.8,

            zorder=2
        )


        ax.axhline(

            0.5,

            color="gainsboro",

            linestyle="--",

            linewidth=1.0,

            zorder=0
        )


        # ----------------------------------------------------
        # Formatting
        # ----------------------------------------------------

        ax.set_title(

            experiment,

            fontsize=9,

            fontweight="bold"
        )


        ax.set_xlim(
            xlim
        )

        ax.set_ylim(
            0,
            1
        )


        ax.set_yticks(
            [
                0,
                0.25,
                0.50,
                0.75,
                1.00
            ]
        )


        ax.tick_params(
            axis="both",
            labelsize=8
        )


        ax.spines[
            "top"
        ].set_visible(False)

        ax.spines[
            "right"
        ].set_visible(False)

        ax.spines[
            "left"
        ].set_visible(False)

        ax.spines[
            "bottom"
        ].set_color("#DDDDDD")


        ax.tick_params(
            bottom=False,
            left=False
        )


        ax.set_axisbelow(
            True
        )


        ax.yaxis.grid(

            True,

            color="gainsboro",

            alpha=0.6
        )


        ax.xaxis.grid(
            False
        )


# ============================================================
# MASTER FIGURE
# ============================================================

# Reproducible export: no interactive GUI startup.

fig = plt.figure(

    figsize=(
        8.5,
        11
    ),

    constrained_layout=False
)


# ------------------------------------------------------------
# Overall vertical bands
# ------------------------------------------------------------

outer = fig.add_gridspec(

    nrows=3,

    ncols=1,

    height_ratios=[
        1.20,
        0.70,
        1.45
    ],

    hspace=0.22
)


# ============================================================
# TOP BAND — A + B
# ============================================================

grid_AB = (

    outer[0]

    .subgridspec(

        1,
        2,

        width_ratios=[
            1.55,
            1.00
        ],

        # Slightly reduced gap:
        # use available space before touching Panel A crop
        wspace=0.12
    )
)


# ------------------------------------------------------------
# A
# ------------------------------------------------------------

ax_A = fig.add_subplot(
    grid_AB[
        0,
        0
    ]
)


plot_panel_A(
    ax_A,
    panel_a
)


# ------------------------------------------------------------
# B
# ------------------------------------------------------------

grid_B = (

    grid_AB[
        0,
        1
    ]

    .subgridspec(

        2,
        1,

        hspace=0.28
    )
)


ax_B_top = fig.add_subplot(
    grid_B[
        0,
        0
    ]
)


ax_B_bottom = fig.add_subplot(
    grid_B[
        1,
        0
    ]
)


plot_panel_B_top(
    ax_B_top,
    df
)


plot_panel_B_bottom(
    ax_B_bottom,
    df
)


# ============================================================
# MIDDLE BAND — C
# ============================================================

grid_C = (

    outer[1]

    .subgridspec(

        1,
        2,

        width_ratios=[
            1,
            1
        ],

        wspace=0.22
    )
)


ax_C_left = fig.add_subplot(
    grid_C[
        0,
        0
    ]
)


ax_C_right = fig.add_subplot(
    grid_C[
        0,
        1
    ]
)


plot_panel_C_left(
    ax_C_left,
    df
)


plot_panel_C_right(
    ax_C_right,
    df
)


# ============================================================
# BOTTOM BAND — D
# ============================================================

grid_D = (

    outer[2]

    .subgridspec(

        2,
        2,

        hspace=0.22,

        wspace=0.14
    )
)


axes_D = []


for i in range(4):

    row = i // 2

    col = i % 2


    if i == 0:

        ax = fig.add_subplot(
            grid_D[
                row,
                col
            ]
        )

    else:

        ax = fig.add_subplot(

            grid_D[
                row,
                col
            ],

            sharex=axes_D[0],

            sharey=axes_D[0]
        )


    axes_D.append(
        ax
    )


plot_panel_D(

    axes_D,

    df,

    absolute_angle=30,

    xlim=(-25, 25)
)


# ------------------------------------------------------------
# Hide redundant D tick labels
# ------------------------------------------------------------

for i, ax in enumerate(
    axes_D
):

    row = i // 2

    col = i % 2


    if col != 0:

        ax.tick_params(
            labelleft=False
        )


    if row != 1:

        ax.tick_params(
            labelbottom=False
        )


# ============================================================
# PANEL D SHARED LABELS
# ============================================================

fig.text(

    0.52,
    0.055,

    "Signed error distance (°)",

    ha="center",

    fontsize=10,

    fontweight="bold"
)


fig.text(

    0.040,
    0.205,

    "Cumulative proportion of trials",

    va="center",

    rotation="vertical",

    fontsize=10,

    fontweight="bold"
)


# ============================================================
# PANEL LETTERS
# ============================================================

ax_A.text(

    -0.03,
    1.02,

    "A",

    transform=ax_A.transAxes,

    fontsize=16,

    fontweight="bold",

    va="top"
)


ax_B_top.text(

    -0.22,
    1.10,

    "B",

    transform=ax_B_top.transAxes,

    fontsize=16,

    fontweight="bold",

    va="top"
)


ax_C_left.text(

    -0.10,
    1.08,

    "C",

    transform=ax_C_left.transAxes,

    fontsize=16,

    fontweight="bold",

    va="top"
)


axes_D[0].text(

    -0.12,
    1.12,

    "D",

    transform=axes_D[0].transAxes,

    fontsize=16,

    fontweight="bold",

    va="top"
)


# ============================================================
# OVERALL SPACING
# ============================================================

fig.subplots_adjust(

    left=0.09,

    right=0.98,

    top=0.98,

    bottom=0.07
)


# ============================================================
# SAVE BASE FIGURE
# ============================================================

OUTPUT_PATH = (

    OUTPUT_DIR
    / "Figure1_v2_base.png"
)


fig.savefig(
    str(OUTPUT_PATH),
    dpi=300,
    bbox_inches="tight"
)


print(
    "Figure 1 v2 base saved to:"
)

print(
    OUTPUT_PATH
)


#% start: automatic generated code from pylustrator
plt.figure(1).ax_dict = {ax.get_label(): ax for ax in plt.figure(1).axes}
import matplotlib as mpl
getattr(plt.figure(1), '_pylustrator_init', lambda: ...)()
plt.figure(1).axes[0].set(position=[0.009039, 0.6975, 0.5757, 0.2446])
plt.figure(1).axes[0].texts[0].set(position=(0.0077, 1.206))
plt.figure(1).axes[1].set(position=[0.6507, 0.8511, 0.3293, 0.1247])
plt.figure(1).axes[1].yaxis.labelpad = 1.262001
plt.figure(1).axes[1].texts[0].set(position=(-0.2118, 1.133))
plt.figure(1).axes[1].get_yaxis().get_label().set(position=(462.6, 0.4665), fontsize=8.)
plt.figure(1).axes[2].set(position=[0.6507, 0.6884, 0.3293, 0.1247], ylabel='Mean signed MRE (°)')
plt.figure(1).axes[2].xaxis.labelpad = 2.860570
plt.figure(1).axes[2].yaxis.labelpad = 6.283382
plt.figure(1).axes[2].get_yaxis().get_label().set(position=(455., 0.5), fontsize=8.)
plt.figure(1).axes[3].set(position=[0.07917, 0.4717, 0.4009, 0.1658])
plt.figure(1).axes[3].texts[2].set(position=(-0.1628, 1.067))
plt.figure(1).axes[4].legend(loc=(0.3137, 0.7457), frameon=False, borderpad=0.7, labelspacing=0.65, handlelength=1.8, handletextpad=0.4, ncols=2, columnspacing=0.8, fontsize=9.)
plt.figure(1).axes[4].set(position=[0.5764, 0.4717, 0.4009, 0.1658])
plt.figure(1).axes[4].yaxis.labelpad = 1.721139
plt.figure(1).axes[5].set(position=[0.08594, 0.2452, 0.4159, 0.1547])
plt.figure(1).axes[5].texts[0].set(position=(-0.183, 1.188))
plt.figure(1).axes[6].set(position=[0.5573, 0.2473, 0.4159, 0.1547])
plt.figure(1).axes[7].set(position=[0.08594, 0.05642, 0.4159, 0.1547])
plt.figure(1).axes[8].set(position=[0.5573, 0.05851, 0.4159, 0.1547])
plt.figure(1).texts[0].set(position=(0.75, 0.0257), fontsize=9.)
plt.figure(1).texts[1].set(position=(0.0197, 0.2363))
plt.figure(1).text(0.2848, 0.0257, 'Signed error distance (°)', transform=plt.figure(1).transFigure, ha='center', fontsize=9., weight='bold')  # id=plt.figure(1).texts[2].new
#% end: automatic generated code from pylustrator

# ------------------------------------------------------------
# Final manual override: align Panel B y-labels
# ------------------------------------------------------------
ax_B_top.yaxis.set_label_coords(-0.14, 0.4)
ax_B_bottom.yaxis.set_label_coords(-0.14, 0.5)


# Display-only boundary handling, after the final layout is fixed.
# Mask entire markers that would intersect a y-boundary; calculations above
# retain every participant estimate. Export counts for reproducible disclosure.
fig.canvas.draw()
from matplotlib.collections import PathCollection
import json as _visibility_json
_visibility = []
for _name, _axis in [('Figure 1 B top', ax_B_top), ('Figure 1 B bottom', ax_B_bottom)]:
    _total = _hidden = 0
    for _collection in _axis.collections:
        if not isinstance(_collection, PathCollection):
            continue
        _offsets = np.asarray(_collection.get_offsets(), dtype=float)
        if not len(_offsets):
            continue
        _sizes = np.resize(_collection.get_sizes(), len(_offsets))
        _path = _collection.get_paths()[0].get_extents()
        # Circle radius plus half a point of clearance, in display pixels.
        _radius = (np.sqrt(_sizes) * max(abs(_path.ymin), abs(_path.ymax)) + .5) * fig.dpi / 72
        _pixels = _axis.transData.transform(_offsets)[:, 1]
        _visible = ((_pixels - _radius >= _axis.bbox.ymin) &
                    (_pixels + _radius <= _axis.bbox.ymax))
        _collection.set_offsets(np.ma.array(_offsets, mask=np.repeat((~_visible)[:, None], 2, axis=1)))
        _total += len(_offsets)
        _hidden += int((~_visible).sum())
        assert np.all(_pixels[_visible] - _radius[_visible] >= _axis.bbox.ymin)
        assert np.all(_pixels[_visible] + _radius[_visible] <= _axis.bbox.ymax)
    _visibility.append({'panel': _name, 'total': _total, 'hidden': _hidden,
                        'visible': _total - _hidden, 'ylim': list(_axis.get_ylim()),
                        'yticks': list(map(float, _axis.get_yticks())),
                        'partially_cropped_markers': 0})
(OUTPUT_DIR / 'MARKER_VISIBILITY.json').write_text(
    _visibility_json.dumps(_visibility, indent=2), encoding='utf-8')

# Reproducibility exports for independent validation of rendered artists.
import json as _audit_json
_artist_data = []
for _ax in fig.axes:
    _artist_data.append({
        'position': list(_ax.get_position().bounds), 'xlabel': _ax.get_xlabel(),
        'ylabel': _ax.get_ylabel(), 'xlim': list(_ax.get_xlim()), 'ylim': list(_ax.get_ylim()),
        'lines': [{'x': np.asarray(_line.get_xdata()).tolist(),
                   'y': np.asarray(_line.get_ydata()).tolist()} for _line in _ax.lines],
        'scatter_offsets': [np.asarray(_collection.get_offsets()).tolist()
                            for _collection in _ax.collections
                            if _collection.__class__.__name__ == 'PathCollection'],
    })
(OUTPUT_DIR / 'Figure1_artist_data.json').write_text(
    _audit_json.dumps(_artist_data, indent=2, default=str), encoding='utf-8')

# ============================================================
# FINAL PUBLICATION EXPORT
# ============================================================

FINAL_PNG = OUTPUT_DIR / "Figure1_final.png"
FINAL_PDF = OUTPUT_DIR / "Figure1_final.pdf"

# High-resolution raster version
fig.savefig(
    str(FINAL_PNG),
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

# Vector version
fig.savefig(
    str(FINAL_PDF),
    bbox_inches="tight",
    facecolor="white"
)

print("Final Figure 1 exported to:")
print(FINAL_PNG)
print(FINAL_PDF)

plt.close(fig)