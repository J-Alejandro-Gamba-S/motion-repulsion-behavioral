# Data dictionary and methods

The starting point is the retained analytical cohort. Numeric values were selected from the extended v2 tables without rounding. Source row indices, clocks, dates, machine metadata, keys, raw IDs and free text were omitted.

|Table|Unit and scope|
|---|---|
|experiment_1/trials.csv|22,519 retained direction reports, four load groups of 19, 19, 20 and 20|
|experiment_1/comparison.csv|78 unlinked retained participant summaries of comparison proportion correct (accuracy) and first-order sensitivity (dprime), selected from the independent reconstruction using target membership|
|experiment_2/trials.csv|19,105 retained direction reports, 9,563 and 9,542 by predictiveness|
|experiment_2/accuracy.csv|19,674 comparison responses of the same 41 people before direction filtering|

- participant_new is a shuffled E1 code after session corrections. participant is a shared E2 ordinal across both tables. E1 trial rows were shuffled. E2 retains reference ordering for numerical stability. The generated participant_combined uses CL and ATM prefixes.
- Experiment is load in properties or 65/80 percent congruence. Category identifies the changed property. Congruence records cue agreement. Validity labels congruent as valid. PostattQ_resp records cued, multiple, uncued or not attended. corr_num is one for correct and zero otherwise.
- ori_rdk2 is the target direction. selected_angle and corr_select_angle are reported and coordinate-corrected directions. angle_diff_rdk1_rdk2 is signed separation, positive counterclockwise. All angles are degrees. corrected_error_distance wraps corrected response minus target to [-180,180). effect labels attraction or repulsion. Sign normalization multiplies error by the separation sign. Positive values indicate repulsion. Precision uses sample SD of signed errors.
- Aggregate within participant and condition before group summaries. Match positive and negative sides at 30, 60 and 90 degrees. No-one-property sensitivity retains 100 people and 36,115 reports. Mean normalized error equals repulsion frequency times positive magnitude minus attraction frequency times absolute negative magnitude for these nonzero errors.

## Upstream decisions

These rules describe private ingestion. Do not reapply them to the released analytical subset. The historical loader discarded the final row of each nonempty CSV and the final concatenated row. Keeping every started row instead adds one E1 and two E2 direction reports. Resolve duplicated load codes by condition, remove the documented short attempt and correct E2 prefix errors before screening. No linkage map is included.

For E1, 82 tested minus three with comparison d-prime at or below 0.5 and one QC removal leaves 78. Use the position of the correct alternative and the chosen position with 0.25 padding per confidence-response cell. E2 starts with 59. Only among those exceeding 0.5 in every session does any session-by-validity cell at or below 0.5 trigger exclusion. Eleven fail that rule. Six lack attention responses, overlapping two of the eleven. One documented individual low-completion exclusion brings the unique count to 16. Do not generalize this exception into a threshold. Two additional QC removals leave 41.

Check 50 nonmissing reports before trimming, exclude errors beyond three pooled sample SD from the experiment mean in one pass, then require 100 retained reports. E2 checks each session, treating a missing session as zero. screening.py provides reusable rules for harmonized restricted records. Raw parsing and exception adjudication cannot be repeated here.

## Experimental materials

Participants retained properties of the first random-dot display, reported the second direction and compared the first and third displays. E2 added a probabilistic feature cue and post-trial attention report. Panel A assets show the trial structure. The 1D, 3D and 4D CSVs transcribe the acquisition staircase worksheets. Labels, initial values, bounds, repetition counts, linear steps, up/down and reversal settings follow those worksheets. A blank reversal entry is unspecified. Both 3D workbook copies were identical. The complete PsychoPy task variants, instructions and hardware calibration have not been cleared or validated for redistribution.

## Supplementary sources and adaptations

Reviewed both current and old full load, attention and combined Python analyses, independent verification helpers and model specifications. No notebooks were present. Original analytical files are retained outside the repository.

- S1. comparison.py extracts the preprocessing, count preparation, flattening and SDT functions from 3RDK_CL_analysis.py lines 1012–1303. The score function accepts the original counting and estimation routines as arguments. It requires harmonized pre-direction-filter comparison records with option order, condition, accuracy and confidence. Neither the approved unlinked summaries nor the trimmed direction reports contain those inputs. The translated estimator is excluded pending rights review. Do not infer missing confidence or response positions.
- S2. 3RDK_ATM.py lines 4280–4324 and 5008–5134 use the retained comparison cohort. supplement.py computes zero-filled response percentages by participant and session, then group means and SD. Accuracy uses participant means and SEM. The main allocation analysis uses retained direction reports.
- S3. The original multiple-property model at 3RDK_ATM.py line 21800 was extracted from the additional model specification. S3.R uses the same signed-angle, category and validity factors and participant intercept as the source. The cued subset remains in models.R. The diagnostic S3C plot uses within-cell means and group SEM.
- S4. The independent vertical_check.py rule requires at least two trials per side within participant and absolute angle for RDK2 from 85 through 95 degrees. Use S4_vertical.csv and the printed checks. The unrestricted vertical diagnostic in summary.json uses a different threshold. precision.R and prepare.py implement precision and equivalence checks.
- S5. Combined_analysis_3RDK_CL_and_ATM.py includes pooled decomposition, regression and mixed model functions. Side tests use sum contrasts. S5_optional.R applies sum contrasts after excluding the one-property condition. No approved artwork was altered.

## Supplementary Figure 1

The tested commands summarize first-order sensitivity and accuracy from comparison.csv. They do not estimate meta-d-prime. The complete interactive S1 workflow has not been tested independently.

The historical source is preserved privately at 05_Supplementary_Analysis/3RDK_CL_analysis.py. The reference adaptation in code/analyses/3RDK_CL_analysis.py retains the study functions and calculations. Comments, inactive text, private locations and identifying constants have been removed or parameterized. Historical analyses beyond S1 are not entry points for the reported results.

For authorized private reproduction, use a cell-aware Python editor in a separate working directory. Obtain Alan Lee's original [Python translations of trials2counts and fit_meta_d_MLE](https://www.columbia.edu/~bsm2105/type2sdt/) separately and verify their versions against the preserved implementation. The estimator includes fit_meta_d_logL. No redistribution license for those translations was established. Cite Maniscalco and Lau (2012) and the implementation source.

The historical environment used Python 3.11.5, pymer4 0.8.2, pingouin 0.5.4 and rpy2 3.5.16. In addition to the core Python packages, the broader script imports seaborn, patsy and scikit-posthocs and uses R with lme4, lmerTest, emmeans and car. These are external requirements, not a tested installation recipe.

Set S1_PRIVATE_RAW_DIRECTORY to the restricted E1 acquisition CSV folder and S1_PRIVATE_OUTPUT_CSV to a new scratch file. S1_CODE_1 through S1_CODE_8 represent private values in first-occurrence order. S1_EXCLUDED_ATTEMPT_DATE identifies the recorded short attempt. Obtain these from the authorized custodian. Never infer them from public pseudonyms. Later historical comparisons use S1_PRIVATE_POOLED_CSV for comb_rdkdata_MRE_filt.csv. This file is not required by the current combined analysis.

Review cells before execution. Preserve the session corrections and run ingestion, classification, confidence coding and f_pre_process_rdkdata on df_final_data2. Pass the two original routines to comparison.score for the two-rating padded-count workflow or use the historical f_pre_pro_meta_d_simple chain. Retain the original flattening, relabeling, SDT merge and filter_and_report steps. The performance panels use f_accur_categ, f_accur_confi_per_sub, f_combine_and_plot_with_individual_error_bars and f_sdt_rates_by_experiment. Do not substitute direction-filtered responses.
