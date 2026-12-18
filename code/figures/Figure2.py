from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import sem
from PIL import Image, ImageChops
from matplotlib.lines import Line2D
# Noninteractive export; saved pylustrator geometry is retained.


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / 'data'

PANEL_A_PATH = ROOT / 'code/figures/assets/Figure2_panelA.png'

OUTPUT_DIR = ROOT / 'outputs/figure2'

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DF_ATM_PATH = ROOT / 'data/experiment_2/trials.csv'

DF_3PROP_PATH = ROOT / 'data/experiment_1/trials.csv'



# ============================================================
# LOAD DATA
# ============================================================

df_atm = pd.read_csv(
    DF_ATM_PATH
)

df_3prop = pd.read_csv(
    DF_3PROP_PATH
)

# Only response presence is needed here; accuracy is not computed by this figure.
assert len(df_atm) == 19105 and df_atm['participant'].nunique() == 41
assert set(df_atm['participant']) == set(range(1,42))
df_3prop = df_3prop.loc[df_3prop['Experiment'].eq('3-properties')].copy()
df_3prop['participant'] = df_3prop['participant_new']
assert len(df_3prop) == 5457 and df_3prop['participant'].nunique() == 20
df_final = df_atm[['participant', 'PostattQ_resp']].copy()


# ============================================================
# PANEL A IMAGE
# ============================================================

def crop_white_margins(image_path):
    """
    Remove only completely white external margins from an image.
    """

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


panel_a = crop_white_margins(
    PANEL_A_PATH
)


# ============================================================
# COMMON VARIABLES
# ============================================================



# ------------------------------------------------------------
# Cue-accuracy conditions
# Panel B-left
# ------------------------------------------------------------

cue_accuracy_order = [
    "65-congruent",
    "80-congruent"
]

cue_accuracy_styles = {

    "65-congruent": {
        "label": "65%",
        "color": "gold"
    },

    "80-congruent": {
        "label": "80%",
        "color": "orange"
    }
}



# ------------------------------------------------------------
# Attentional responses
# Panel C
# ------------------------------------------------------------

attention_response_order = [
    "cued",
    "multiple",
    "uncued",
    "not attended"
]


# ------------------------------------------------------------
# Stimulus-property order
# Panel D
# ------------------------------------------------------------

category_order = [
    "density",
    "orientation",
    "speed"
]


# ============================================================
# PANEL A
# ============================================================

def plot_panel_A(
    ax,
    image
):

    ax.imshow(
        image
    )

    ax.axis(
        "off"
    )
    
# ============================================================
# PANEL B-Left
# Mean error distance by cue-accuracy condition
# ============================================================

def plot_panel_B_top(
    ax,
    df,
    participant_col="participant",
    experiment_col="Experiment",
    angle_col="angle_diff_rdk1_rdk2",
    error_col="corrected_error_distance"
):
    """
    Panel B-left:
    Mean error distance across angular separation,
    comparing 65% vs 80% cue-accuracy conditions.

    Shows:
    - individual participant means
    - group mean ± SEM
    """

    df_plot = df.copy()

    df_plot[experiment_col] = pd.Categorical(
        df_plot[experiment_col],
        categories=cue_accuracy_order,
        ordered=True
    )

    # Subject-level means
    subject_means = (
        df_plot
        .groupby([experiment_col, participant_col, angle_col], observed=True)[error_col]
        .mean()
        .reset_index()
    )

    # Group mean and SEM across subjects
    means_sems = (
        subject_means
        .groupby([experiment_col, angle_col], observed=True)[error_col]
        .agg(mean="mean", sem=sem)
        .reset_index()
    )

    # Fixed offsets for the two cue-accuracy conditions
    experiment_offsets = {
        "65-congruent": -2.5,
        "80-congruent":  2.5
    }

    rng = np.random.default_rng(42)

    for experiment in cue_accuracy_order:

        style = cue_accuracy_styles[experiment]

        # -------------------------
        # Individual participant dots
        # -------------------------
        subj_exp = subject_means[
            subject_means[experiment_col] == experiment
        ].copy()

        x_subject = (
            subj_exp[angle_col]
            + experiment_offsets[experiment]
            + rng.normal(0, 0.8, len(subj_exp))
        )

        ax.scatter(
            x_subject,
            subj_exp[error_col],
            color=style["color"],
            alpha=0.25,
            s=22,
            edgecolor="none",
            zorder=1
        )

        # -------------------------
        # Group trace
        # -------------------------
        group = means_sems[
            means_sems[experiment_col] == experiment
        ].sort_values(angle_col)

        x_mean = group[angle_col] + experiment_offsets[experiment]

        ax.errorbar(
            x_mean,
            group["mean"],
            yerr=group["sem"],
            fmt="-o",
            color=style["color"],
            linewidth=2.2,
            markersize=6,
            capsize=4,
            label=style["label"],
            zorder=3
        )

    # Grid/reference lines
    yticks = [-15, -10, 0, 10, 15]

    for y in yticks:
        ax.axhline(
            y,
            color="lightgrey",
            linewidth=0.5,
            alpha=0.7,
            zorder=0
        )

    ax.axvline(0, color="black", linewidth=1.2, zorder=0)

    # For now, keep the 0 horizontal line.
    # If later you prefer, we can remove it in the integrated figure.
    ax.axhline(0, color="black", linewidth=1.2, alpha=0.7, zorder=0)

    # Axes formatting
    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_yticks(yticks)
    ax.set_xlim(-100, 100)
    ax.set_ylim(-10, 10)

    ax.set_xlabel("Angular separation (°)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean error distance (°)", fontsize=12, fontweight="bold")

    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=10)

    ax.legend(
        frameon=False,
        fontsize=10,
        loc="lower right",
        ncols=1
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")

    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="gainsboro")
    ax.xaxis.grid(False)


# ============================================================
# PANEL B-RIGHT
# Mean error distance by cue correctness
# Correct vs Incorrect
# ============================================================

def plot_panel_B_bottom(
    ax,
    df,
    participant_col="participant",
    correctness_col="Congruence",
    angle_col="angle_diff_rdk1_rdk2",
    error_col="corrected_error_distance",
    ylim=(-10, 10)
):
    """
    Panel B-right:
    Mean error distance across angular separation,
    comparing correct vs incorrect cue trials.

    Shows:
    - individual participant means
    - group mean ± SEM

    The underlying dataframe retains:
        congruent / incongruent

    Display terminology:
        congruent   -> Correct
        incongruent -> Incorrect
    """

    df_plot = df.copy()

    # --------------------------------------------------------
    # Convert underlying Congruence labels into
    # manuscript/figure terminology
    # --------------------------------------------------------

    df_plot["Correctness"] = (
        df_plot[correctness_col]
        .astype(str)
        .str.lower()
        .replace({
            "congruent": "correct",
            "incongruent": "incorrect"
        })
    )

    correctness_order = [
        "correct",
        "incorrect"
    ]

    correctness_styles = {

        "correct": {
            "label": "Correct",
            "color": "royalblue"
        },

        "incorrect": {
            "label": "Incorrect",
            "color": "firebrick"
        }
    }

    # --------------------------------------------------------
    # Subject-level means
    # --------------------------------------------------------

    subject_means = (
        df_plot
        .groupby(
            [
                participant_col,
                "Correctness",
                angle_col
            ],
            observed=True
        )[error_col]
        .mean()
        .reset_index()
    )

    # --------------------------------------------------------
    # Group-level mean + SEM
    # --------------------------------------------------------

    means_sems = (
        subject_means
        .groupby(
            [
                "Correctness",
                angle_col
            ],
            observed=True
        )[error_col]
        .agg(
            mean="mean",
            std="std",
            subject_count="count"
        )
        .reset_index()
    )

    means_sems["sem"] = (
        means_sems["std"]
        / np.sqrt(
            means_sems["subject_count"]
        )
    )

    means_sems = (
        means_sems.drop(
            columns="std"
        )
    )

    # --------------------------------------------------------
    # Fixed offsets so traces and participant dots
    # do not overlap exactly
    # --------------------------------------------------------

    correctness_offsets = {
        "correct": -2.0,
        "incorrect": 2.0
    }

    # Reproducible jitter
    rng = np.random.default_rng(84)

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    for correctness in correctness_order:

        style = correctness_styles[
            correctness
        ]

        # -------------------------
        # Individual subject means
        # -------------------------

        subj_condition = subject_means[
            subject_means["Correctness"]
            == correctness
        ].copy()

        x_subject = (
            subj_condition[angle_col]
            + correctness_offsets[correctness]
            + rng.normal(
                loc=0,
                scale=0.7,
                size=len(subj_condition)
            )
        )

        ax.scatter(
            x_subject,
            subj_condition[error_col],
            color=style["color"],
            alpha=0.22,
            s=22,
            edgecolor="none",
            zorder=1
        )

        # -------------------------
        # Group mean ± SEM
        # -------------------------

        group = means_sems[
            means_sems["Correctness"]
            == correctness
        ].sort_values(
            angle_col
        )

        x_mean = (
            group[angle_col]
            + correctness_offsets[correctness]
        )

        ax.errorbar(
            x_mean,
            group["mean"],
            yerr=group["sem"],
            fmt="-o",
            color=style["color"],
            linewidth=2.2,
            markersize=6,
            capsize=4,
            label=style["label"],
            zorder=3
        )

    # --------------------------------------------------------
    # Reference lines
    # --------------------------------------------------------

    yticks = [-15, -10, 0, 10, 15]

    for y in yticks:

        ax.axhline(
            y,
            color="lightgrey",
            linewidth=0.5,
            alpha=0.7,
            zorder=0
        )

    ax.axhline(
        0,
        color="black",
        linewidth=1.2,
        alpha=0.7,
        zorder=0
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1.2,
        zorder=0
    )

    # --------------------------------------------------------
    # Axes
    # --------------------------------------------------------

    ax.set_xticks(
        [-90, -60, -30, 0, 30, 60, 90]
    )

    ax.set_yticks(
        yticks
    )

    ax.set_xlim(
        -100,
        100
    )

    ax.set_ylim(
        ylim
    )

    ax.set_xlabel(
        "Angular separation (°)",
        fontsize=12,
        fontweight="bold"
    )

    ax.set_ylabel(
        "Mean error distance (°)",
        fontsize=12,
        fontweight="bold"
    )

    ax.tick_params(
        axis="x",
        labelsize=10
    )

    ax.tick_params(
        axis="y",
        labelsize=10
    )
    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------

    ax.legend(
        frameon=False,
        fontsize=10,
        loc="lower right",
        ncols=1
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

    return means_sems, subject_means
    
# ============================================================
# Identify subjects without post-attention responses
# ============================================================

def analyze_postattq_responses(
    df,
    participant_col="participant",
    response_col="PostattQ_resp"
):
    """
    Identify participants with zero non-missing
    post-attention responses and count the number
    of available responses for every participant.
    """

    response_counts = (
        df.groupby(participant_col)[response_col]
        .apply(lambda x: x.notna().sum())
        .reset_index(name="response_count")
    )

    subjects_no_responses = (
        response_counts.loc[
            response_counts["response_count"] == 0,
            participant_col
        ]
        .to_numpy()
    )

    print(
        "Subjects without any post-attention responses:",
        list(subjects_no_responses)
    )

    print(
        "\nResponse counts per subject:"
    )

    print(
        response_counts
    )

    return (
        subjects_no_responses,
        response_counts
    )
    
subjects_no_responses_atm, response_counts_atm = (
    analyze_postattq_responses(
        df_final
    )
)

# ============================================================
# PANEL C
# Mean error distance by attentional response
# ============================================================

def plot_panel_C(
    axes,
    df,
    subjects_no_responses_atm,
    participant_col="participant",
    experiment_col="Experiment",
    angle_col="angle_diff_rdk1_rdk2",
    error_col="corrected_error_distance",
    response_col="PostattQ_resp"
):
    """
    Panel C:
    Mean error distance across angular separation,
    split by attentional response type.

    Shows:
    - individual participant means
    - group mean ± SEM
    - two cue-accuracy conditions

    Response order:
    cued, multiple, uncued, not attended
    """

    df_plot = df[
        ~df[participant_col].isin(subjects_no_responses_atm)
    ].copy()

    # Normalize response labels
    df_plot[response_col] = (
        df_plot[response_col]
        .astype(str)
        .str.lower()
        .str.replace("_", " ", regex=False)
    )

    # Keep experiment order consistent
    df_plot[experiment_col] = pd.Categorical(
        df_plot[experiment_col],
        categories=cue_accuracy_order,
        ordered=True
    )

    # Fixed horizontal offsets
    experiment_offsets = {
        "65-congruent": -2.0,
        "80-congruent":  2.0
    }

    # Reproducible jitter
    rng = np.random.default_rng(126)

    results_list = []
    subject_means_list = []

    for ax, response in zip(
        axes,
        attention_response_order
    ):

        response_df = df_plot[
            df_plot[response_col] == response
        ].copy()

        # ----------------------------------------------------
        # Subject-level means
        # ----------------------------------------------------

        subject_means = (
            response_df
            .groupby(
                [
                    experiment_col,
                    participant_col,
                    angle_col
                ],
                observed=True
            )[error_col]
            .mean()
            .reset_index()
        )

        subject_means[response_col] = response

        subject_means_list.append(
            subject_means
        )

        # ----------------------------------------------------
        # Group mean + SEM
        # ----------------------------------------------------

        means_sems = (
            subject_means
            .groupby(
                [
                    experiment_col,
                    angle_col
                ],
                observed=True
            )[error_col]
            .agg(
                mean="mean",
                std="std",
                count="count"
            )
            .reset_index()
        )

        means_sems["sem"] = (
            means_sems["std"]
            / np.sqrt(
                means_sems["count"]
            )
        )

        means_sems = means_sems.drop(
            columns="std"
        )

        means_sems[response_col] = response

        results_list.append(
            means_sems
        )

        # ----------------------------------------------------
        # Plot each cue-accuracy condition
        # ----------------------------------------------------

        for experiment in cue_accuracy_order:

            style = cue_accuracy_styles[
                experiment
            ]

            # -------------------------
            # Individual participant means
            # -------------------------

            subj_exp = subject_means[
                subject_means[experiment_col]
                == experiment
            ].copy()

            x_subject = (
                subj_exp[angle_col]
                + experiment_offsets[experiment]
                + rng.normal(
                    loc=0,
                    scale=0.7,
                    size=len(subj_exp)
                )
            )

            ax.scatter(
                x_subject,
                subj_exp[error_col],
                color=style["color"],
                alpha=0.22,
                s=18,
                edgecolor="none",
                zorder=1
            )

            # -------------------------
            # Group mean ± SEM
            # -------------------------

            group = means_sems[
                means_sems[experiment_col]
                == experiment
            ].sort_values(
                angle_col
            )

            x_mean = (
                group[angle_col]
                + experiment_offsets[experiment]
            )

            ax.errorbar(
                x_mean,
                group["mean"],
                yerr=group["sem"],
                fmt="-o",
                color=style["color"],
                linewidth=1.8,
                markersize=5,
                capsize=3,
                label=style["label"],
                zorder=3
            )

        # ----------------------------------------------------
        # Reference lines
        # ----------------------------------------------------

        yticks = [-15, -10, -5, 0, 5, 10, 15]

        for y in yticks:

            ax.axhline(
                y,
                color="lightgrey",
                linewidth=0.5,
                alpha=0.7,
                zorder=0
            )

        ax.axhline(
            0,
            color="black",
            linewidth=1.0,
            alpha=0.7,
            zorder=0
        )

        ax.axvline(
            0,
            color="black",
            linewidth=1.0,
            zorder=0
        )

        # ----------------------------------------------------
        # Axes
        # ----------------------------------------------------

        ax.set_xticks(
            [-90, -60, -30, 0, 30, 60, 90]
        )

        ax.set_yticks(
            yticks
        )

        ax.set_xlim(
            -100,
            100
        )

        ax.set_ylim(
            -10,
            10
        )

        ax.tick_params(
            axis="both",
            labelsize=8
        )


        response_titles = {
            "cued": "Cued",
            "multiple": "Multiple",
            "uncued": "Uncued",
            "not attended": "Not attended"
        }

        ax.set_title(
            response_titles[response],
            fontsize=9,
            fontweight="bold"
        )
        # ----------------------------------------------------
        # Formatting
        # ----------------------------------------------------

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

    # --------------------------------------------------------
    # Show y-axis tick labels only on the first subplot
    # --------------------------------------------------------

    for ax in axes[1:]:
        ax.tick_params(
            axis="y",
            labelleft=False
        )   

    # Shared y-label only on first plot
    axes[0].set_ylabel(
        "Mean error distance (°)",
        fontsize=9,
        fontweight="bold"
    )

    results_df = pd.concat(
        results_list,
        ignore_index=True
    )

    subject_means_all = pd.concat(
        subject_means_list,
        ignore_index=True
    )

    return results_df, subject_means_all

# ============================================================
# PANEL D
# All retained attentional-response trials by stimulus property
# Correct vs Incorrect vs No cue
# ============================================================

def plot_panel_D(
    axes,
    df_atm,
    df_3prop,
    subjects_no_responses_atm=None,
    show_subject_points=False,
    response_filter=None,
    participant_col="participant",
    experiment_col="Experiment",
    category_col="Category",
    correctness_col="Congruence",
    response_col="PostattQ_resp",
    angle_col="angle_diff_rdk1_rdk2",
    error_col="corrected_error_distance",
    experiment_3prop_value="3-properties",
    ylim=(-10, 10),
    xlim=(-100, 100)
):
    """
    Panel D:
    Category-specific MRE for selected attentional-response trials.

    For each stimulus property:
        - Correct cue trials
        - Incorrect cue trials
        - No-cue 3-properties comparison

    Parameters
    ----------
    show_subject_points : bool
        If True, show faint individual participant means.
        Default False for the main manuscript figure.

    response_filter : str or None
        None pools all retained attentional-response trials for main Figure 2.
        "cued" and "multiple" produce supplementary descriptive subsets.
    """

    # --------------------------------------------------------
    # Prepare ATM dataframe
    # --------------------------------------------------------

    df_atm_plot = df_atm.copy()

    if subjects_no_responses_atm is not None:

        df_atm_plot = df_atm_plot[
            ~df_atm_plot[participant_col].isin(
                subjects_no_responses_atm
            )
        ].copy()

    # Normalize response labels
    df_atm_plot[response_col] = (
        df_atm_plot[response_col]
        .astype(str)
        .str.lower()
        .str.replace("_", " ", regex=False)
    )

    # Normalize congruence labels
    df_atm_plot[correctness_col] = (
        df_atm_plot[correctness_col]
        .astype(str)
        .str.lower()
    )

    response_filter = (
        str(response_filter)
        .lower()
        .replace("_", " ")
    )

    # --------------------------------------------------------
    # Select requested attentional-response trials
    # --------------------------------------------------------

    df_atm_selected = df_atm_plot[
        (
            (response_filter == "none")
            | (df_atm_plot[response_col] == response_filter)
        )
        &
        (
            df_atm_plot[correctness_col]
            .isin([
                "congruent",
                "incongruent"
            ])
        )
    ].copy()

    # --------------------------------------------------------
    # Prepare no-cue 3-properties dataframe
    # --------------------------------------------------------

    df_3_plot = df_3prop.copy()

    df_3_plot[experiment_col] = (
        df_3_plot[experiment_col]
        .astype(str)
    )

    df_3_plot = df_3_plot[
        df_3_plot[experiment_col]
        == experiment_3prop_value
    ].copy()

    # --------------------------------------------------------
    # Fixed category order
    # --------------------------------------------------------

    categories = [
        category
        for category in category_order
        if category in df_atm_selected[category_col]
        .dropna()
        .astype(str)
        .str.lower()
        .unique()
    ]

    # Normalize category labels in both dataframes
    df_atm_selected[category_col] = (
        df_atm_selected[category_col]
        .astype(str)
        .str.lower()
    )

    df_3_plot[category_col] = (
        df_3_plot[category_col]
        .astype(str)
        .str.lower()
    )

    # --------------------------------------------------------
    # Subject-level ATM means
    # Correctness × Category × Angle
    # --------------------------------------------------------

    atm_subject_means = (
        df_atm_selected
        .groupby(
            [
                participant_col,
                correctness_col,
                category_col,
                angle_col
            ],
            observed=True
        )[error_col]
        .mean()
        .reset_index()
    )

    # --------------------------------------------------------
    # ATM group mean + SEM
    # --------------------------------------------------------

    atm_summary = (
        atm_subject_means
        .groupby(
            [
                correctness_col,
                category_col,
                angle_col
            ],
            observed=True
        )[error_col]
        .agg(
            mean="mean",
            std="std",
            count="count"
        )
        .reset_index()
    )

    atm_summary["sem"] = (
        atm_summary["std"]
        / np.sqrt(
            atm_summary["count"]
        )
    )

    atm_summary = atm_summary.drop(
        columns="std"
    )

    # --------------------------------------------------------
    # Subject-level no-cue means
    # Category × Angle
    # --------------------------------------------------------

    three_subject_means = (
        df_3_plot
        .groupby(
            [
                participant_col,
                category_col,
                angle_col
            ],
            observed=True
        )[error_col]
        .mean()
        .reset_index()
    )

    # --------------------------------------------------------
    # No-cue group mean + SEM
    # --------------------------------------------------------

    three_summary = (
        three_subject_means
        .groupby(
            [
                category_col,
                angle_col
            ],
            observed=True
        )[error_col]
        .agg(
            mean="mean",
            std="std",
            count="count"
        )
        .reset_index()
    )

    three_summary["sem"] = (
        three_summary["std"]
        / np.sqrt(
            three_summary["count"]
        )
    )

    three_summary = three_summary.drop(
        columns="std"
    )

    # --------------------------------------------------------
    # Plotting styles
    #
    # Underlying:
    # congruent   = Correct
    # incongruent = Incorrect
    # --------------------------------------------------------

    curve_styles = {

        "congruent": {
            "label": "Correct",
            "color": "royalblue"
        },

        "incongruent": {
            "label": "Incorrect",
            "color": "firebrick"
        },

        "3-properties": {
            "label": "3-properties",
            "color": "black"
        }
    }

    # Slight offsets for visual separation
    condition_offsets = {
        "congruent": -2.5,
        "incongruent": 0.0,
        "3-properties": 2.5
    }

    rng = np.random.default_rng(168)

    # --------------------------------------------------------
    # Plot each stimulus property
    # --------------------------------------------------------

    for ax, category in zip(
        axes,
        categories
    ):

        # ====================================================
        # Correct / Incorrect ATM trials
        # ====================================================

        for correctness in [
            "congruent",
            "incongruent"
        ]:

            style = curve_styles[
                correctness
            ]

            # -------------------------
            # Subject points
            # -------------------------

            if show_subject_points:

                subj_df = atm_subject_means[
                    (
                        atm_subject_means[category_col]
                        == category
                    )
                    &
                    (
                        atm_subject_means[correctness_col]
                        == correctness
                    )
                ].copy()

                x_subject = (
                    subj_df[angle_col]
                    + condition_offsets[correctness]
                    + rng.normal(
                        loc=0,
                        scale=0.65,
                        size=len(subj_df)
                    )
                )

                ax.scatter(
                    x_subject,
                    subj_df[error_col],
                    color=style["color"],
                    alpha=0.18,
                    s=16,
                    edgecolor="none",
                    zorder=1
                )

            # -------------------------
            # Group mean ± SEM
            # -------------------------

            group = atm_summary[
                (
                    atm_summary[category_col]
                    == category
                )
                &
                (
                    atm_summary[correctness_col]
                    == correctness
                )
            ].sort_values(
                angle_col
            )

            if not group.empty:

                x_mean = (
                    group[angle_col]
                    + condition_offsets[correctness]
                )

                ax.errorbar(
                    x_mean,
                    group["mean"],
                    yerr=group["sem"],
                    fmt="-o",
                    color=style["color"],
                    linewidth=1.8,
                    markersize=5,
                    capsize=3,
                    label=style["label"],
                    zorder=3
                )

        # ====================================================
        # No-cue 3-properties comparison
        # ====================================================

        style = curve_styles[
            "3-properties"
        ]

        if show_subject_points:

            subj_df = three_subject_means[
                three_subject_means[category_col]
                == category
            ].copy()

            x_subject = (
                subj_df[angle_col]
                + condition_offsets["3-properties"]
                + rng.normal(
                    loc=0,
                    scale=0.65,
                    size=len(subj_df)
                )
            )

            ax.scatter(
                x_subject,
                subj_df[error_col],
                color=style["color"],
                alpha=0.15,
                s=16,
                edgecolor="none",
                zorder=1
            )

        group = three_summary[
            three_summary[category_col]
            == category
        ].sort_values(
            angle_col
        )

        if not group.empty:

            x_mean = (
                group[angle_col]
                + condition_offsets["3-properties"]
            )

            ax.errorbar(
                x_mean,
                group["mean"],
                yerr=group["sem"],
                fmt="--s",
                color=style["color"],
                linewidth=1.6,
                markersize=4.5,
                capsize=3,
                label=style["label"],
                zorder=3
            )

        # ----------------------------------------------------
        # Reference lines
        # ----------------------------------------------------

        yticks = [
            -10,
            -5,
            0,
            5,
            10
        ]

        for y in yticks:

            ax.axhline(
                y,
                color="lightgrey",
                linewidth=0.5,
                alpha=0.7,
                zorder=0
            )

        ax.axhline(
            0,
            color="black",
            linewidth=1.0,
            alpha=0.7,
            zorder=0
        )

        ax.axvline(
            0,
            color="black",
            linewidth=1.0,
            alpha=0.8,
            zorder=0
        )

        # ----------------------------------------------------
        # Axes
        # ----------------------------------------------------

        ax.set_xticks(
            [-90, -60, -30, 0, 30, 60, 90]
        )

        ax.set_yticks(
            yticks
        )

        ax.set_xlim(
            xlim
        )

        ax.set_ylim(
            ylim
        )

        ax.tick_params(
            axis="both",
            labelsize=8
        )

        ax.set_title(
            category.capitalize(),
            fontsize=9,
            fontweight="bold"
        )

        # ----------------------------------------------------
        # Formatting
        # ----------------------------------------------------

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

        # --------------------------------------------------------
        # Shared legend for Panel D
        # --------------------------------------------------------

        handles, labels = axes[-1].get_legend_handles_labels()

        unique_legend = dict(zip(labels, handles))

        axes[-1].legend(
            unique_legend.values(),
            unique_legend.keys(),
            frameon=False,
            fontsize=9,
            loc="lower right",
            ncols=1
        )

    # Shared y-label on first category
    axes[0].set_ylabel(
        "Mean error distance (°)",
        fontsize=9,
        fontweight="bold"
    )

    return {
        "atm_summary":
            atm_summary,

        "atm_subject_means":
            atm_subject_means,

        "three_summary":
            three_summary,

        "three_subject_means":
            three_subject_means
    }
    
# ============================================================
# MASTER FIGURE — FIGURE 2 BASE
# ============================================================

fig = plt.figure(
    figsize=(8.5, 11),
    constrained_layout=False
)


# ------------------------------------------------------------
# Overall vertical structure
#
# A = experimental design
# B = overall MRE
# C = attentional responses
# D = all retained trials by property
# ------------------------------------------------------------

outer = fig.add_gridspec(
    nrows=4,
    ncols=1,
    height_ratios=[
        1.45,   # A
        0.90,   # B
        0.90,   # C
        0.95    # D
    ],
    hspace=0.38
)


# ============================================================
# PANEL A
# Experimental design
# ============================================================

ax_A = fig.add_subplot(
    outer[0]
)

plot_panel_A(
    ax_A,
    panel_a
)


# ============================================================
# PANEL B
# All trials
# ============================================================

grid_B = (
    outer[1]
    .subgridspec(
        1,
        2,
        wspace=0.22
    )
)

ax_B_left = fig.add_subplot(
    grid_B[0, 0]
)

ax_B_right = fig.add_subplot(
    grid_B[0, 1]
)


# B-left:
# 65% vs 80%
plot_panel_B_top(
    ax_B_left,
    df_atm
)


# B-right:
# Correct vs Incorrect
plot_panel_B_bottom(
    ax_B_right,
    df_atm
)


# ============================================================
# PANEL C
# Attentional responses
# ============================================================

grid_C = (
    outer[2]
    .subgridspec(
        1,
        4,
        wspace=0.18
    )
)

axes_C = [
    fig.add_subplot(
        grid_C[0, i]
    )
    for i in range(4)
]


panel_C_results, panel_C_subjects = (
    plot_panel_C(
        axes_C,
        df_atm,
        subjects_no_responses_atm
    )
)


# ============================================================
# PANEL D
# All retained attentional-response trials by stimulus property
# ============================================================

grid_D = (
    outer[3]
    .subgridspec(
        1,
        3,
        wspace=0.18
    )
)

axes_D = [
    fig.add_subplot(
        grid_D[0, i]
    )
    for i in range(3)
]


panel_D_results = plot_panel_D(
    axes_D,
    df_atm,
    df_3prop,
    subjects_no_responses_atm=
        subjects_no_responses_atm,
    show_subject_points=False,
    response_filter=None
)

# ============================================================
# SHARED ROW LABELS
# ============================================================

fig.text(
    0.52,
    0.275,
    "Angular separation (°)",
    ha="center",
    fontsize=9,
    fontweight="bold"
)

fig.text(
    0.52,
    0.055,
    "Angular separation (°)",
    ha="center",
    fontsize=9,
    fontweight="bold"
)

# ============================================================
# PANEL LETTERS
# ============================================================

ax_A.text(
    -0.02,
    1.03,
    "A",
    transform=ax_A.transAxes,
    fontsize=16,
    fontweight="bold",
    va="top"
)

ax_B_left.text(
    -0.18,
    1.10,
    "B",
    transform=ax_B_left.transAxes,
    fontsize=16,
    fontweight="bold",
    va="top"
)

axes_C[0].text(
    -0.30,
    1.12,
    "C",
    transform=axes_C[0].transAxes,
    fontsize=16,
    fontweight="bold",
    va="top"
)

axes_D[0].text(
    -0.22,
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
    bottom=0.06
)


# B includes all participant estimates; C uses a shared -15 to 15 degree display range.
# These are display-range corrections only; no observation is filtered.
for _axis in (ax_B_left, ax_B_right):
    _axis.set_ylim(-15, 15)
    _axis.set_yticks([-15, -10, 0, 10, 15])
for _axis in axes_C:
    _axis.set_ylim(-15, 15)
    _axis.set_yticks([-15, -10, -5, 0, 5, 10, 15])

# ============================================================
# SAVE BASE PREVIEW
# ============================================================

BASE_OUTPUT_PATH = (
    OUTPUT_DIR
    / "Figure2_base.png"
)

fig.savefig(
    str(BASE_OUTPUT_PATH),
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

print(
    "Figure 2 base saved to:"
)

print(
    BASE_OUTPUT_PATH
)

# Saved layout below executes without opening a GUI.


#% start: automatic generated code from pylustrator
plt.figure(1).ax_dict = {ax.get_label(): ax for ax in plt.figure(1).axes}
import matplotlib as mpl
getattr(plt.figure(1), '_pylustrator_init', lambda: ...)()
plt.figure(1).axes[0].set(position=[0.1519, 0.724, 0.6869, 0.2472])
plt.figure(1).axes[0].texts[0].set(position=(-0.2013, 1.03))
plt.figure(1).axes[1].legend(loc=(0.7563, -0.01934), frameon=False, labelspacing=0.4)
plt.figure(1).axes[1].set(position=[0.08008, 0.5401, 0.4009, 0.1534])
plt.figure(1).axes[1].xaxis.labelpad = 3.330940
plt.figure(1).axes[1].yaxis.labelpad = -2.628222
plt.figure(1).axes[1].texts[0].set(position=(-0.1658, 1.111))
plt.figure(1).axes[1].get_xaxis().get_label().set(position=(0.5, 608.2), fontsize=10.)
plt.figure(1).axes[1].get_yaxis().get_label().set(position=(40.78, 0.5), fontsize=9., rotation=89.)
plt.figure(1).axes[2].legend(loc=(0.7031, -0.008315), frameon=False, borderpad=0.6, labelspacing=0.4, fontsize=9.)
plt.figure(1).axes[2].set(position=[0.5791, 0.5401, 0.4009, 0.1534])
plt.figure(1).axes[2].xaxis.labelpad = 3.330940
plt.figure(1).axes[2].yaxis.labelpad = 1.107879
plt.figure(1).axes[2].get_xaxis().get_label().set(position=(0.5, 608.2), fontsize=10.)
plt.figure(1).axes[2].get_yaxis().get_label().set(position=(477.6, 0.5), fontsize=9.)
plt.figure(1).axes[3].set(position=[0.08008, 0.3128, 0.196, 0.1534])
plt.figure(1).axes[3].yaxis.labelpad = -0.876646
plt.figure(1).axes[3].texts[0].set(position=(-0.3391, 1.12))
plt.figure(1).axes[4].set(position=[0.3114, 0.3128, 0.196, 0.1534])
plt.figure(1).axes[5].set(position=[0.5526, 0.3128, 0.196, 0.1534])
plt.figure(1).axes[6].set(position=[0.784, 0.3119, 0.196, 0.1534])
plt.figure(1).axes[7].set(position=[0.09, 0.07691, 0.2649, 0.1619])
plt.figure(1).axes[7].texts[0].set(position=(-0.2884, 1.12))
plt.figure(1).axes[8].set(position=[0.4026, 0.07691, 0.2649, 0.1619])
plt.figure(1).axes[9].legend(loc=(0.5032, 0.003791), frameon=False, labelspacing=0.6, handlelength=1.4, handletextpad=0.5, columnspacing=1.5, fontsize=9.)
plt.figure(1).axes[9].set(position=[0.7151, 0.07691, 0.2649, 0.1619])
plt.figure(1).texts[0].set(position=(0.52, 0.2733))
plt.figure(1).texts[1].set(position=(0.52, 0.039))
#% end: automatic generated code from pylustrator


# Correct only the heading; preserve the original raster asset and panel layout.
from matplotlib.patches import Rectangle
ax_A.add_patch(Rectangle((0, -0.5), 124, 43, facecolor='white', edgecolor='none', zorder=5))
ax_A.text(63, 4, 'Cue\npredictiveness', ha='center', va='top',
          fontsize=6.4, fontweight='bold', color='black', linespacing=.95, zorder=6)


# Display-only boundary handling, after the final layout is fixed.
# Mask entire markers that would intersect a y-boundary; calculations above
# retain every participant estimate. Export counts for reproducible disclosure.
fig.canvas.draw()
from matplotlib.collections import PathCollection
import json as _visibility_json
_visibility = []
for _name, _axis in [('Figure 2 B left', ax_B_left), ('Figure 2 B right', ax_B_right)] + list(zip(['Figure 2 C cued', 'Figure 2 C multiple', 'Figure 2 C uncued', 'Figure 2 C not attended'], axes_C)):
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

# ============================================================
# SAVE FINAL FIGURE 2
# ============================================================

FINAL_PNG = OUTPUT_DIR / "Figure2_final.png"
FINAL_PDF = OUTPUT_DIR / "Figure2_final.pdf"

fig.savefig(
    str(FINAL_PNG),
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    str(FINAL_PDF),
    bbox_inches="tight",
    facecolor="white"
)

print("Figure 2 final saved to:")
print(FINAL_PNG)
print(FINAL_PDF)



# Participant-level descriptive exports for main and supplementary Panel D.
for _table_name, _table in panel_D_results.items():
    _table.to_csv(OUTPUT_DIR / ('PanelD_all_' + _table_name + '.csv'), index=False)
assert len(df_atm) == 19105 and df_atm['participant'].nunique() == 41
assert panel_D_results['atm_subject_means']['participant'].nunique() == 41
assert len(panel_D_results['atm_subject_means']) == 1476

# Supplementary subsets reuse exactly the same participant means/SEM workflow.
# This does not refit any inferential models or alter main Figure 2 layout.
SUPPLEMENT_DIR = OUTPUT_DIR / 'supplementary_property_subsets'
SUPPLEMENT_DIR.mkdir(exist_ok=True)
for _response in ['cued', 'multiple']:
    _supp_fig, _supp_axes = plt.subplots(1, 3, figsize=(9, 3.1))
    _supp_results = plot_panel_D(
        _supp_axes, df_atm, df_3prop,
        subjects_no_responses_atm=subjects_no_responses_atm,
        show_subject_points=False, response_filter=_response)
    _supp_fig.suptitle(_response.capitalize() + ' attentional responses',
                       fontsize=10, fontweight='bold')
    _supp_fig.supxlabel('Angular separation (°)', fontsize=9, fontweight='bold')
    _supp_fig.tight_layout(rect=(0, .04, 1, .95))
    for _ext in ['png', 'pdf']:
        _supp_fig.savefig(SUPPLEMENT_DIR / ('Figure2_property_' + _response + '.' + _ext),
                          dpi=600, bbox_inches='tight', facecolor='white')
    for _table_name, _table in _supp_results.items():
        _table.to_csv(SUPPLEMENT_DIR / (_response + '_' + _table_name + '.csv'), index=False)
    plt.close(_supp_fig)

plt.close(fig)


