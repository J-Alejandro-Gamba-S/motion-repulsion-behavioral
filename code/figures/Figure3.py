from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D

from scipy.stats import sem
from PIL import Image, ImageChops


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / 'data'

OUTPUT_DIR = ROOT / 'outputs/figure3'

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PANEL_A_PATH = ROOT / 'code/figures/assets/Figure3_panelA.png'

DF_MRE_PATH = ROOT / 'outputs/combined.csv'

MODEL_COMPARISON_PATH = OUTPUT_DIR / "MRE_decomposition_model_comparison_v2.csv"

COEFFICIENTS_PATH = OUTPUT_DIR / "MRE_decomposition_coefficients_v2.csv"


# ============================================================
# LOAD DATA
# ============================================================

# Original validated decomposition functions; formulas unchanged.
def f_MRE_pooled_decomposition(
    df,
    analysis_name
):

    print(
        "\n"
        + "=" * 75
    )

    print(
        f"POOLED MRE DECOMPOSITION: {analysis_name}"
    )

    print(
        "=" * 75
    )


    df_decomp = df.copy()


    # --------------------------------------------------------------
    # Signed-angle formatting
    # --------------------------------------------------------------

    df_decomp["signed_angle"] = (
        df_decomp[
            "angle_diff_rdk1_rdk2"
        ]
        .astype(int)
        .astype(str)
    )


    # --------------------------------------------------------------
    # Side and absolute angle
    # --------------------------------------------------------------

    df_decomp["Side"] = np.where(
        df_decomp[
            "angle_diff_rdk1_rdk2"
        ] > 0,
        "positive",
        "negative"
    )


    df_decomp["AbsoluteAngle"] = (
        np.abs(
            df_decomp[
                "angle_diff_rdk1_rdk2"
            ]
        )
        .astype(int)
        .astype(str)
    )


    # --------------------------------------------------------------
    # Subject-level decomposition
    # --------------------------------------------------------------

    rows = []


    for (
        participant,
        signed_angle
    ), g in df_decomp.groupby(
        [
            "participant_combined",
            "signed_angle"
        ],
        observed=True
    ):


        # Repulsion frequency

        freq_rep = np.mean(
            g["signed_repulsion"] > 0
        )


        # Repulsion and attraction trials

        rep_trials = g[
            g["signed_repulsion"] > 0
        ]

        att_trials = g[
            g["signed_repulsion"] < 0
        ]


        # Repulsion magnitude

        rep_mag = (
            rep_trials[
                "signed_repulsion"
            ].mean()
            if len(rep_trials) > 0
            else np.nan
        )


        # Attraction magnitude

        att_mag = (
            np.abs(
                att_trials[
                    "signed_repulsion"
                ]
            ).mean()
            if len(att_trials) > 0
            else np.nan
        )


        # Expected MRE from the decomposition

        expected_mre = (
            freq_rep * rep_mag
            -
            (1 - freq_rep) * att_mag
        )


        # Actual net MRE

        real_mre = (
            g[
                "signed_repulsion"
            ].mean()
        )


        # Trial count

        n_trials = len(g)


        # Side and absolute angle

        angle_numeric = int(
            signed_angle
        )

        side = (
            "positive"
            if angle_numeric > 0
            else "negative"
        )

        absolute_angle = str(
            abs(angle_numeric)
        )


        rows.append([
            participant,
            signed_angle,
            side,
            absolute_angle,
            freq_rep,
            rep_mag,
            att_mag,
            expected_mre,
            real_mre,
            n_trials
        ])


    df_decomp_summary = pd.DataFrame(
        rows,
        columns=[
            "participant_combined",
            "signed_angle",
            "Side",
            "AbsoluteAngle",
            "repulsion_frequency",
            "repulsion_magnitude",
            "attraction_magnitude",
            "expected_mre",
            "real_mre",
            "n_trials"
        ]
    )


    # --------------------------------------------------------------
    # Factors
    # --------------------------------------------------------------

    df_decomp_summary[
        "participant_combined"
    ] = (
        df_decomp_summary[
            "participant_combined"
        ]
        .astype(str)
    )


    df_decomp_summary[
        "signed_angle"
    ] = pd.Categorical(
        df_decomp_summary[
            "signed_angle"
        ],
        categories=[
            "-90",
            "-60",
            "-30",
            "30",
            "60",
            "90"
        ],
        ordered=False
    )


    df_decomp_summary[
        "Side"
    ] = pd.Categorical(
        df_decomp_summary[
            "Side"
        ],
        categories=[
            "negative",
            "positive"
        ],
        ordered=False
    )


    df_decomp_summary[
        "AbsoluteAngle"
    ] = pd.Categorical(
        df_decomp_summary[
            "AbsoluteAngle"
        ],
        categories=[
            "30",
            "60",
            "90"
        ],
        ordered=False
    )


    # --------------------------------------------------------------
    # Checks
    # --------------------------------------------------------------

    print(
        "\n--- Subject-level decomposition dataset ---"
    )

    print(
        df_decomp_summary.head()
    )


    print(
        "\nNumber of participants:",
        df_decomp_summary[
            "participant_combined"
        ].nunique()
    )


    print(
        "\nNumber of subject × angle observations:",
        len(
            df_decomp_summary
        )
    )


    # --------------------------------------------------------------
    # Correlation table
    # --------------------------------------------------------------

    corr_vars = [
        "repulsion_frequency",
        "repulsion_magnitude",
        "attraction_magnitude",
        "expected_mre",
        "real_mre"
    ]


    df_corrs = (
        df_decomp_summary[
            corr_vars
        ]
        .corr()
    )


    print(
        "\n--- Correlations among decomposition components ---"
    )

    print(
        df_corrs
        .round(3)
    )


    return (
        df_decomp_summary,
        df_corrs
    )

def f_MRE_decomposition_models(
    df_decomp_summary,
    analysis_name
):

    print(
        "\n"
        + "=" * 75
    )

    print(
        f"FREQUENCY VS MAGNITUDE: {analysis_name}"
    )

    print(
        "=" * 75
    )


    # --------------------------------------------------------------
    # Common complete-case dataset
    # --------------------------------------------------------------
    #
    # IMPORTANT:
    # All four models are fitted to the same observations so that
    # AIC, BIC, and R² comparisons are not influenced by differences
    # in sample composition.

    df_models = (
        df_decomp_summary
        .dropna(
            subset=[
                "real_mre",
                "repulsion_frequency",
                "repulsion_magnitude",
                "attraction_magnitude"
            ]
        )
        .copy()
    )


    print(
        "\nComplete observations used in all models:",
        len(df_models)
    )


    # --------------------------------------------------------------
    # Model 1: Frequency only
    # --------------------------------------------------------------

    model_frequency = smf.ols(
        "real_mre ~ "
        "repulsion_frequency",
        data=df_models
    ).fit()


    # --------------------------------------------------------------
    # Model 2: Magnitude only
    # --------------------------------------------------------------

    model_magnitude = smf.ols(
        "real_mre ~ "
        "repulsion_magnitude + "
        "attraction_magnitude",
        data=df_models
    ).fit()


    # --------------------------------------------------------------
    # Model 3: Frequency + magnitude
    # --------------------------------------------------------------

    model_combined = smf.ols(
        "real_mre ~ "
        "repulsion_frequency + "
        "repulsion_magnitude + "
        "attraction_magnitude",
        data=df_models
    ).fit()


    # --------------------------------------------------------------
    # Model 4: Frequency × magnitude
    # --------------------------------------------------------------

    model_interaction = smf.ols(
        "real_mre ~ "
        "repulsion_frequency * repulsion_magnitude + "
        "repulsion_frequency * attraction_magnitude",
        data=df_models
    ).fit()


    # --------------------------------------------------------------
    # Print models
    # --------------------------------------------------------------

    print(
        "\n--- Frequency-only model ---"
    )

    print(
        model_frequency.summary()
    )


    print(
        "\n--- Magnitude-only model ---"
    )

    print(
        model_magnitude.summary()
    )


    print(
        "\n--- Frequency + magnitude model ---"
    )

    print(
        model_combined.summary()
    )


    print(
        "\n--- Frequency × magnitude model ---"
    )

    print(
        model_interaction.summary()
    )


    # --------------------------------------------------------------
    # Model comparison
    # --------------------------------------------------------------

    models = {
        "Frequency":
            model_frequency,

        "Magnitude":
            model_magnitude,

        "Frequency + magnitude":
            model_combined,

        "Frequency × magnitude":
            model_interaction
    }


    model_comparison = []


    for (
        model_name,
        model
    ) in models.items():

        model_comparison.append({
            "Analysis":
                analysis_name,

            "Model":
                model_name,

            "N":
                int(
                    model.nobs
                ),

            "R2":
                model.rsquared,

            "Adj_R2":
                model.rsquared_adj,

            "AIC":
                model.aic,

            "BIC":
                model.bic
        })


    df_model_comparison = pd.DataFrame(
        model_comparison
    )


    print(
        "\n--- Model comparison ---"
    )

    print(
        df_model_comparison
        .round(3)
        .to_string(
            index=False
        )
    )


    return {
        "frequency":
            model_frequency,

        "magnitude":
            model_magnitude,

        "combined":
            model_combined,

        "interaction":
            model_interaction,

        "comparison":
            df_model_comparison,

        "model_data":
            df_models
    }

df_mre = pd.read_csv(
    DF_MRE_PATH
)

assert len(df_mre) == 41624 and df_mre['participant_combined'].nunique() == 119
assert df_mre.groupby('participant_combined').size().gt(50).all()
decomposition_cells, _ = f_MRE_pooled_decomposition(df_mre, 'All experiments')
decomposition_models = f_MRE_decomposition_models(decomposition_cells, 'All experiments')
df_models = decomposition_models['comparison'].copy()
df_models['Analysis'] = 'All experiments'
_combined_model = decomposition_models['combined']
df_coefs = pd.DataFrame([
    {'Predictor': label, 'b': _combined_model.params[key], 'SE': _combined_model.bse[key],
     't': _combined_model.tvalues[key], 'p': _combined_model.pvalues[key]}
    for key, label in [('repulsion_frequency', r'$p_R$'),
                       ('repulsion_magnitude', r'$\mu_R$'),
                       ('attraction_magnitude', r'$\mu_A$')]
])
df_models.to_csv(MODEL_COMPARISON_PATH, index=False)
df_coefs.to_csv(COEFFICIENTS_PATH, index=False)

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

subject_col = "participant_combined"
angle_col = "angle_diff_rdk1_rdk2"
error_col = "corrected_error_distance"
effect_col = "effect"

angle_order = [-90, -60, -30, 30, 60, 90]

trace_color = "dimgrey"


# ------------------------------------------------------------
# Decomposition models
# Panel D
# ------------------------------------------------------------

model_order = [
    "Frequency",
    "Magnitude",
    "Frequency + magnitude",
    "Frequency × magnitude"
]

model_labels = {
    "Frequency": "Frequency",
    "Magnitude": "Magnitude",
    "Frequency + magnitude": "Combined",
    "Frequency × magnitude": "Exact\nreconstruction"
}

model_predictors = {
    "Frequency": r"$p_R$",
    "Magnitude": r"$\mu_R$, $\mu_A$",
    "Frequency + magnitude": r"$p_R$, $\mu_R$, $\mu_A$"
}

model_colors = {
    "Frequency": "#BDBDBD",
    "Magnitude": "#BDBDBD",
    "Frequency + magnitude": "dimgrey",
    "Frequency × magnitude": "white"
}


# ============================================================
# PANEL C DATA
# ============================================================

df_mre = df_mre[
    df_mre[angle_col].isin(angle_order)
].copy()

# Apply the same participant eligibility rule before every data panel.
# Counts refer to retained trials in the combined analysis CSV, not raw
# experimental rows or the number of trials within an individual angle cell.
MIN_PARTICIPANT_TRIALS = 50
participant_trial_counts = df_mre.groupby(subject_col).size()
eligible_participants = participant_trial_counts[
    participant_trial_counts > MIN_PARTICIPANT_TRIALS
].index
excluded_participants = participant_trial_counts[
    participant_trial_counts <= MIN_PARTICIPANT_TRIALS
]
df_mre = df_mre.loc[df_mre[subject_col].isin(eligible_participants)].copy()
print("Combined analysis requires >50 retained trials per participant.")
print("Excluded participant trial counts:", excluded_participants.to_dict())
print("Included participants:", df_mre[subject_col].nunique(),
      "| Retained trials:", len(df_mre),
      "| Minimum participant trial count:",
      int(participant_trial_counts.loc[eligible_participants].min()))
if df_mre[subject_col].nunique() != 119:
    raise ValueError("Figure 3 inputs no longer match the validated 119-person sample.")

df_mre["is_repulsion"] = (
    df_mre[effect_col] == "Motion repulsion"
).astype(float)

# Participant-level means first
subject_means = (
    df_mre
    .groupby([subject_col, angle_col], as_index=False)
    .agg(
        error=(error_col, "mean"),
        p_repulsion=("is_repulsion", "mean")
    )
)

# Then group mean ± SEM across participants
group_stats = (
    subject_means
    .groupby(angle_col)
    .agg(
        error_mean=("error", "mean"),
        error_sem=("error", sem),
        prop_mean=("p_repulsion", "mean"),
        prop_sem=("p_repulsion", sem)
    )
    .reindex(angle_order)
    .reset_index()
)


# ============================================================
# NEW PANEL B: MATCHED PARTICIPANT-LEVEL LATERALITY
# ============================================================

# The original figure CSV has no SignedAngle column. The existing
# Combined_analysis_3RDK_CL_and_ATM.py explicitly defines SignedAngle as
# angle_diff_rdk1_rdk2.astype(int). Reconcile that definition explicitly;
# all panels use the >50-trial eligible sample without altering the source CSV.
scatter_data = df_mre.copy()
if scatter_data[subject_col].isna().any() or scatter_data["Dataset"].isna().any():
    raise ValueError("Laterality scatter requires participant and dataset IDs.")
if scatter_data.groupby(subject_col)["Dataset"].nunique().ne(1).any():
    raise ValueError("Participant identifiers are not unique across datasets.")

canonical_signed_angle = scatter_data[angle_col].astype(int)
np.testing.assert_array_equal(scatter_data[angle_col], canonical_signed_angle)
if "SignedAngle" in scatter_data:
    np.testing.assert_array_equal(
        scatter_data["SignedAngle"], canonical_signed_angle
    )
else:
    print("SignedAngle explicitly mapped from angle_diff_rdk1_rdk2.astype(int), "
          "matching the existing combined-analysis definition.")
    scatter_data["SignedAngle"] = canonical_signed_angle

np.testing.assert_allclose(
    scatter_data["signed_repulsion"],
    np.sign(scatter_data["SignedAngle"]) * scatter_data[error_col],
    atol=1e-6, rtol=0,
)
_geometry = ((scatter_data['rdk2_direction_360'] - scatter_data['rdk1_direction_360'] + 180) % 360) - 180
np.testing.assert_allclose(scatter_data['signed_repulsion'],
                          np.sign(_geometry) * scatter_data['raw_signed_error'], atol=1e-6, rtol=0)
print("Repulsion-positive normalization validated against corrected error and reconstructed stimulus geometry.")

scatter_data["AbsSep"] = scatter_data["SignedAngle"].abs()
scatter_data["Sign"] = np.where(
    scatter_data["SignedAngle"] < 0, "Negative", "Positive"
)
side_means = (
    scatter_data.groupby(
        [subject_col, "Dataset", "AbsSep", "Sign"], observed=True
    )["signed_repulsion"].mean().unstack("Sign")
)
unpaired_comparisons = side_means.loc[
    side_means[["Negative", "Positive"]].isna().any(axis=1)
]
participant_means = side_means.dropna(
    subset=["Negative", "Positive"]
).reset_index()
participant_means["Difference"] = (
    participant_means["Positive"] - participant_means["Negative"]
)
laterality_summary = (
    participant_means.groupby("AbsSep", observed=True).agg(
        N=(subject_col, "size"),
        Mean_negative=("Negative", "mean"),
        Mean_positive=("Positive", "mean"),
        Mean_difference=("Difference", "mean"),
        SEM_difference=("Difference", sem),
    ).reset_index()
)
assert len(participant_means) == 357
assert participant_means.groupby('AbsSep').size().eq(119).all()
assert len(unpaired_comparisons) == 0
print("\nPanel B matched participant means:")
print(laterality_summary.to_string(index=False))
print("Paired observations:", len(participant_means),
      "| Unique participants:", participant_means[subject_col].nunique())
print("Unpaired participant/separation comparisons excluded from Panel B only:")
print(unpaired_comparisons.to_string())
print("Scatter differences are descriptive; inferential laterality results "
      "are validated separately on this same eligible sample.")


# ============================================================
# PANEL D DATA
# ============================================================

df_models_all = (
    df_models[
        df_models["Analysis"] == "All experiments"
    ]
    .set_index("Model")
    .reindex(model_order)
    .reset_index()
)

# Decomposition tables already use 714 participant-by-angle cells (119 x 6).
if not df_models_all["N"].eq(df_mre[subject_col].nunique() * 6).all():
    raise ValueError("Decomposition model tables use a different participant sample.")

sample_report = {
    "minimum_trial_rule": ">50 retained trials per participant",
    "included_participants": int(df_mre[subject_col].nunique()),
    "included_trials": len(df_mre),
    "minimum_included_trial_count": int(
        participant_trial_counts.loc[eligible_participants].min()
    ),
    "maximum_included_trial_count": int(
        participant_trial_counts.loc[eligible_participants].max()
    ),
    "excluded_participant_trial_counts": excluded_participants.to_dict(),
    "paired_observations": len(participant_means),
    "pairs_by_absolute_separation": participant_means.groupby("AbsSep").size().to_dict(),
    "unpaired_comparisons": len(unpaired_comparisons),
    "decomposition_participant_angle_cells": int(df_models_all["N"].iloc[0]),
    "laterality_summary": laterality_summary.to_dict(orient="records"),
}
(OUTPUT_DIR / "Figure3_sample_report.json").write_text(
    json.dumps(sample_report, indent=2), encoding="utf-8"
)


# ============================================================
# HELPERS
# ============================================================

def style_line_axis(ax):
    """
    Shared axis formatting for the Panel C line plots
    (matches Figure 2).
    """

    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_xlim(-100, 100)

    ax.set_xlabel(
        "Angular separation (°)",
        fontsize=10,
        fontweight="bold"
    )

    ax.tick_params(
        axis="both",
        labelsize=9,
        bottom=False,
        left=False
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")

    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="gainsboro")
    ax.xaxis.grid(False)


def plot_group_trace(ax, y, yerr):

    ax.errorbar(
        group_stats[angle_col],
        group_stats[y],
        yerr=group_stats[yerr],
        fmt="-o",
        color=trace_color,
        linewidth=1.8,
        markersize=5,
        capsize=3,
        zorder=3
    )


def format_p(value):
    """
    Keep string p-values (e.g. '< .001') as-is.
    """

    if isinstance(value, str):
        return value

    if value < .001:
        return "< .001"

    return f"{value:.3f}".lstrip("0")


def style_table(table, n_cols, fontsize=8.5):

    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(1, 1.6)

    for (row, col), cell in table.get_celld().items():

        cell.set_edgecolor("white")
        cell.set_linewidth(0)

        if row == 0:
            cell.set_text_props(fontweight="bold")
            cell.visible_edges = "B"
            cell.set_edgecolor("black")
            cell.set_linewidth(1.0)
        else:
            cell.set_facecolor("white")

    # Bottom rule under the last row
    last_row = max(r for r, _ in table.get_celld().keys())

    for col in range(n_cols):
        cell = table[last_row, col]
        cell.visible_edges = "B"
        cell.set_edgecolor("black")
        cell.set_linewidth(1.0)


# ============================================================
# FIGURE LAYOUT
# ============================================================

fig = plt.figure(figsize=(8.5, 11.8), facecolor="white")

outer = fig.add_gridspec(
    3, 1, height_ratios=[1.25, 0.78, 1.15], hspace=0.30,
    left=0.095, right=0.97, top=0.95, bottom=0.065,
)
top = outer[0].subgridspec(1, 2, width_ratios=[1.05, 1], wspace=0.42)
ax_A = fig.add_subplot(top[0, 0])
scatter_region = top[0, 1].subgridspec(
    2, 1, height_ratios=[1, 0.18], hspace=0.48
)
ax_B = fig.add_subplot(scatter_region[0])
ax_B_legend = fig.add_subplot(scatter_region[1])
ax_B_legend.axis("off")

middle = outer[1].subgridspec(1, 2, wspace=0.32)
ax_C_left = fig.add_subplot(middle[0, 0])
ax_C_right = fig.add_subplot(middle[0, 1])

bottom = outer[2].subgridspec(
    2, 2, height_ratios=[0.18, 1], width_ratios=[1.15, 1.5],
    hspace=0.20, wspace=0.22,
)
ax_D_eq = fig.add_subplot(bottom[0, :])
ax_D_left = fig.add_subplot(bottom[1, 0])
tables = bottom[1, 1].subgridspec(2, 1, hspace=0.48)
ax_D_table_top = fig.add_subplot(tables[0])
ax_D_table_bottom = fig.add_subplot(tables[1])


# ============================================================
# PANEL A
# Angular convention (unit circle)
# ============================================================

ax = ax_A

ax.imshow(
    panel_a,
    interpolation="lanczos"
)

ax.set_anchor("N")
ax.axis("off")


# ============================================================
# PANEL B: PARTICIPANT-LEVEL LATERALITY
# ============================================================

marker_map = {30: "o", 60: "x", 90: "s"}
color_map = {30: "#4776A8", 60: "#5A8468", 90: "#8B6C9F"}
for abs_sep in [30, 60, 90]:
    points = participant_means.loc[participant_means["AbsSep"] == abs_sep]
    ax_B.scatter(
        points["Negative"], points["Positive"], s=16,
        marker=marker_map[abs_sep], color=color_map[abs_sep],
        alpha=0.50, linewidths=0.8, zorder=2,
    )
    mean_style = dict(
        s=80, marker=marker_map[abs_sep], color="darkorange",
        linewidths=1.3, zorder=10,
    )
    if marker_map[abs_sep] != "x":
        mean_style["edgecolors"] = "black"
    ax_B.scatter(points["Negative"].mean(), points["Positive"].mean(),
                 **mean_style)

all_values = participant_means[["Negative", "Positive"]].to_numpy()
lower = np.floor(all_values.min() - 2)
upper = np.ceil(all_values.max() + 2)
ax_B.plot([lower, upper], [lower, upper], color="black", linewidth=1, zorder=1)
ax_B.axhline(0, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
ax_B.axvline(0, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
ax_B.set(xlim=(lower, upper), ylim=(lower, upper))
ax_B.set_aspect("equal", adjustable="box")
ax_B.set_xlabel("Negative-separation MR (\N{DEGREE SIGN})", fontsize=9, fontweight="bold")
ax_B.set_ylabel("Positive-separation MR (\N{DEGREE SIGN})", fontsize=9, fontweight="bold")
ax_B.tick_params(labelsize=8)
ax_B.grid(alpha=0.15)

legend_handles = [
    Line2D([0], [0], marker=marker_map[sep], color=color_map[sep],
           linestyle="None", markersize=4, alpha=0.7,
           label=f"{sep}\N{DEGREE SIGN}")
    for sep in [30, 60, 90]
] + [
    Line2D([0], [0], marker=marker_map[sep], color="darkorange",
           markeredgecolor="darkorange" if sep == 60 else "black",
           linestyle="None", markersize=5, label=f"{sep}\N{DEGREE SIGN} mean")
    for sep in [30, 60, 90]
]
legend_handles = [legend_handles[i] for i in [0, 3, 1, 4, 2, 5]]
ax_B_legend.legend(
    handles=legend_handles, loc="center", ncols=3, frameon=False,
    fontsize=7.5, handletextpad=0.3, columnspacing=0.9,
)


# ============================================================
# PANEL C-LEFT
# Mean error distance
# ============================================================

ax = ax_C_left

plot_group_trace(ax, "error_mean", "error_sem")

ax.axhline(0, color="black", linewidth=1.0, alpha=0.7, zorder=0)
ax.axvline(0, color="black", linewidth=1.0, zorder=0)

ax.set_ylim(-8, 8)
ax.set_yticks([-8, -4, 0, 4, 8])

ax.set_ylabel(
    "Mean error distance (°)",
    fontsize=10,
    fontweight="bold"
)

style_line_axis(ax)


# ============================================================
# PANEL C-RIGHT
# Proportion of motion repulsion
# ============================================================

ax = ax_C_right

plot_group_trace(ax, "prop_mean", "prop_sem")

ax.axhline(
    0.5,
    color="black",
    linewidth=1.0,
    linestyle="--",
    alpha=0.7,
    zorder=0
)
ax.axvline(0, color="black", linewidth=1.0, zorder=0)

ax.set_ylim(0.4, 0.8)
ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8])

ax.set_ylabel(
    "Proportion of motion repulsion",
    fontsize=10,
    fontweight="bold"
)

style_line_axis(ax)


# ============================================================
# PANEL D-TOP
# Decomposition equation
# ============================================================

ax_D_eq.axis("off")

ax_D_eq.text(
    0.5,
    0.5,
    r"$\widehat{\mathrm{MRE}} = p_R\mu_R - (1-p_R)\mu_A$",
    transform=ax_D_eq.transAxes,
    fontsize=15,
    ha="center",
    va="center"
)


# ============================================================
# PANEL D-LEFT
# Variance explained (R²) per model
# ============================================================

ax = ax_D_left

x_pos = np.arange(len(model_order))
r2_values = df_models_all["R2"].to_numpy()

bars = ax.bar(
    x_pos,
    r2_values,
    width=0.65,
    color=[model_colors[m] for m in model_order],
    edgecolor="black",
    linewidth=0.8,
    zorder=2
)

# Hatch the exact-reconstruction bar (identity, not a fitted model)
bars[-1].set_hatch("///")

for x, r2 in zip(x_pos, r2_values):
    ax.text(
        x,
        r2 + 0.015,
        f"{r2:.2f}",
        ha="center",
        va="bottom",
        fontsize=9
    )

ax.set_xticks(x_pos)
ax.set_xticklabels(
    [model_labels[m] for m in model_order],
    fontsize=8, rotation=20, ha="right"
)

ax.set_ylim(0, 1.1)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])

ax.set_ylabel(
    r"Variance explained ($R^2$)",
    fontsize=10,
    fontweight="bold"
)

ax.tick_params(
    axis="both",
    labelsize=9,
    bottom=False,
    left=False
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_color("#DDDDDD")

ax.set_axisbelow(True)
ax.yaxis.grid(True, color="gainsboro")
ax.xaxis.grid(False)


# ============================================================
# PANEL D-RIGHT (TOP)
# Model comparison table
# ============================================================

ax = ax_D_table_top
ax.axis("off")

comparison_models = [
    "Frequency",
    "Magnitude",
    "Frequency + magnitude"
]

comparison_rows = []

for model in comparison_models:

    row = df_models_all[
        df_models_all["Model"] == model
    ].iloc[0]

    comparison_rows.append([
        model_labels[model],
        model_predictors[model],
        f"{row['R2']:.2f}",
        f"{row['Adj_R2']:.2f}",
        f"{row['AIC']:.1f}",
        f"{row['BIC']:.1f}"
    ])

table_top = ax.table(
    cellText=comparison_rows,
    colLabels=["Model", "Predictors", r"$R^2$", r"Adj. $R^2$", "AIC", "BIC"],
    colWidths=[0.20, 0.24, 0.12, 0.14, 0.15, 0.15],
    cellLoc="center",
    loc="center"
)

style_table(table_top, n_cols=6, fontsize=8)

ax.set_title(
    "Model comparison",
    fontsize=10,
    fontweight="bold",
    pad=2
)


# ============================================================
# PANEL D-RIGHT (BOTTOM)
# Coefficients of the combined model
# ============================================================

ax = ax_D_table_bottom
ax.axis("off")

coef_rows = [
    [
        row["Predictor"],
        f"{row['b']:.3f}",
        f"{row['SE']:.3f}",
        f"{row['t']:.2f}",
        format_p(row["p"])
    ]
    for _, row in df_coefs.iterrows()
]

table_bottom = ax.table(
    cellText=coef_rows,
    colLabels=["Predictor", r"$b$", r"$SE$", r"$t$", r"$p$"],
    colWidths=[0.2, 0.18, 0.18, 0.18, 0.18],
    cellLoc="center",
    loc="center"
)

style_table(table_bottom, n_cols=5, fontsize=8.5)

ax.set_title(
    "Combined model coefficients",
    fontsize=10,
    fontweight="bold",
    pad=2
)


# ============================================================
# PANEL LETTERS
# ============================================================

# Align the upper-right column to the lower-right plot, including its
# y-axis label. Shift the scatter and its legend together without changing
# scales, aspect ratio, or any of the lower panels' positions.
fig.canvas.draw()
for axis in (ax_B, ax_B_legend):
    position = axis.get_position()
    axis.set_position([position.x0 - 0.035, position.y0,
                       position.width, position.height])
for axis in (ax_B, ax_C_left, ax_C_right, ax_D_left):
    axis.xaxis.label.set_fontweight("bold")
    axis.yaxis.label.set_fontweight("bold")
    for tick in axis.get_xticklabels() + axis.get_yticklabels():
        tick.set_fontweight("normal")

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
right_column_label_left = (
    ax_C_right.yaxis.label.get_window_extent(renderer).x0 / fig.bbox.width
)

# Anchor labels to panel regions rather than image/aspect-adjusted axes.
for letter, region in [("A", top[0, 0]), ("B", top[0, 1]),
                       ("C", outer[1]), ("D", outer[2])]:
    bounds = region.get_position(fig)
    letter_x = right_column_label_left - 0.015 if letter == "B" else bounds.x0 - 0.065
    fig.text(letter_x, bounds.y1 + 0.012, letter,
             fontsize=16, fontweight="bold", va="bottom", ha="left")


# ============================================================
# SAVE BASE FIGURE 3
# ============================================================

BASE_PNG = OUTPUT_DIR / "Figure3_base.png"

fig.savefig(
    str(BASE_PNG),
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

print("Figure 3 base saved to:")
print(BASE_PNG)

FINAL_PNG = OUTPUT_DIR / "Figure3_final.png"
FINAL_PDF = OUTPUT_DIR / "Figure3_final.pdf"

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


plt.close(fig)
