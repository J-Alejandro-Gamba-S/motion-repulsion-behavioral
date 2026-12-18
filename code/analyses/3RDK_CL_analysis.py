"""Historical interactive source. See docs/methods.md before use. Requires restricted records."""



# In[ ]:


# In[ ]:


import os
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import sem, shapiro, levene, pearsonr, norm
from scipy import stats
import seaborn as sns

from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
import pingouin as pg
from collections import defaultdict
from itertools import combinations
from pymer4.models import Lmer
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd


var_directory = os.environ["S1_PRIVATE_RAW_DIRECTORY"]


empty_files = []


df_list = []


for filename in os.listdir(var_directory):
    if filename.endswith('.csv'):

        filepath = os.path.join(var_directory, filename)


        df = pd.read_csv(filepath)


        if df.empty:

            empty_files.append(filename)
        else:

            df = df.drop(df.index[-1])
            df_list.append(df)


df_all_raw_data = pd.concat(df_list, ignore_index=True)


if len(df_all_raw_data) > 0:
    df_all_raw_data = df_all_raw_data.drop(df_all_raw_data.index[-1])


print("Files with empty DataFrames:")
for empty_file in empty_files:
    print(empty_file)


df_all_raw_data.head()

# In[ ]:


# In[105]:


def f_classify_experiment(row):
    if "1D" in row['expName']:
        return "1-property"
    elif "2D" in row['expName']:
        return "2-properties"
    elif "3D" in row['expName']:
        if pd.isna(row['dotsize_count']):
            return "3-properties"
        else:
            return "4-properties"
    else:
        return "Unknown"


df_all_raw_data['Experiment'] = df_all_raw_data.apply(f_classify_experiment, axis=1)


df_all_raw_data.head()


column_names = df_all_raw_data.columns.tolist()


print("Column names in the DataFrame:")
print(column_names)


unnamed_nan_columns = [col for col in df_all_raw_data.columns if col.startswith("Unnamed") and df_all_raw_data[col].isna().all()]


print("Columns that are unnamed and contain only NaN values:")
print(unnamed_nan_columns)


df_all_raw_data_remove_na = df_all_raw_data.drop(columns=unnamed_nan_columns)


column_names_remove_na = df_all_raw_data_remove_na.columns.tolist()
print(column_names_remove_na)


normalized_columns = [col.lower().replace('_', '').replace('-', '') for col in column_names_remove_na]


from collections import defaultdict


similar_columns = defaultdict(list)


for original, normalized in zip(column_names_remove_na, normalized_columns):
    similar_columns[normalized].append(original)


print("Potentially similar columns:")
for norm_name, orig_cols in similar_columns.items():
    if len(orig_cols) > 1:
        print(f"{norm_name}: {orig_cols}")


columns_to_unify = {
    'Qtext_perc_rdk2.started': ['Qtext_perc_rdk2.started', 'Qtext_Perc_rdk2.started'],
    'Circle_perc_report.started': ['Circle_perc_report.started', 'Circle_Perc_report.started'],
    'Qtext_perc_rdk2.stopped': ['Qtext_perc_rdk2.stopped', 'Qtext_Perc_rdk2.stopped'],
    'Circle_perc_report.stopped': ['Circle_perc_report.stopped', 'Circle_Perc_report.stopped'],
    'Last_rdk.started': ['Last_rdk.started', 'Last_RDK.started'],
    'Last_rdk.stopped': ['Last_rdk.stopped', 'Last_RDK.stopped'],
    'spe_rdk3': ['spe_rdk3', 'Spe_rdk3'],
    'dens_rdk3': ['dens_rdk3', 'Dens_rdk3'],
    'dens_diff_rdk1_3': ['dens_diff_rdk1_3', 'Dens_diff_rdk1_3']
}


df_all_raw_data_r_unified_columns = df_all_raw_data_remove_na.copy()


for new_column, columns in columns_to_unify.items():
    temp_column = f'temp_{new_column}'


    df_all_raw_data_r_unified_columns[temp_column] = df_all_raw_data_remove_na[columns[0]].combine_first(df_all_raw_data_remove_na[columns[1]])


    print(f"Combined column '{temp_column}':")
    print(df_all_raw_data_r_unified_columns[[temp_column, columns[0], columns[1]]].head())


    df_all_raw_data_r_unified_columns[new_column] = df_all_raw_data_r_unified_columns[temp_column]


    df_all_raw_data_r_unified_columns.drop(columns=[columns[1], temp_column], inplace=True)


print("Final columns after unification:")
print(df_all_raw_data_r_unified_columns.columns.tolist())


print(f"Original number of columns: {df_all_raw_data_remove_na.shape[1]}")
print(f"Number of columns after unification: {df_all_raw_data_r_unified_columns.shape[1]}")


df_all_raw_data_ru_unistair_columns = df_all_raw_data_r_unified_columns.copy()


selected_prefixes = ["Ori_st", "Adapt_2Stair", "Adapt_4Stair", "Adapt_3Stair"]


suffix_columns = defaultdict(list)


for col in df_all_raw_data_ru_unistair_columns.columns:

    if any(col.startswith(prefix) for prefix in selected_prefixes):
        if '.' in col:
            suffix = col.split('.')[-1]
            suffix_columns[suffix].append(col)


for suffix, columns in suffix_columns.items():
    if len(columns) > 1:
        new_column = f'Combined_Staircase.{suffix}'
        temp_column = f'temp_{new_column}'


        combined_series = df_all_raw_data_ru_unistair_columns[columns[0]].combine_first(df_all_raw_data_ru_unistair_columns[columns[1]])


        for col in columns[2:]:
            combined_series = combined_series.combine_first(df_all_raw_data_ru_unistair_columns[col])


        df_all_raw_data_ru_unistair_columns[new_column] = combined_series


        df_all_raw_data_ru_unistair_columns.drop(columns=columns, inplace=True)


        print(f"Combined columns into '{new_column}':")
        print(df_all_raw_data_ru_unistair_columns[[new_column]].head())


print("Final columns after unification:")
print(df_all_raw_data_ru_unistair_columns.columns.tolist())


print(f"Original number of columns: {df_all_raw_data_r_unified_columns.shape[1]}")
print(f"Number of columns after unification: {df_all_raw_data_ru_unistair_columns.shape[1]}")


def f_assign_confidence(key):
    if key in ['a', 'd']:
        return 'low confidence'
    elif key in ['s', 'f']:
        return 'high confidence'
    else:
        return 'unknown'


df_all_raw_data_ru_unistair_columns.loc[
    df_all_raw_data_ru_unistair_columns['Experiment'].isin(['3-properties', '4-properties']), 'confidence'
] = df_all_raw_data_ru_unistair_columns.loc[
    df_all_raw_data_ru_unistair_columns['Experiment'].isin(['3-properties', '4-properties']), 'Key_pressed'
].apply(f_assign_confidence)


df_confidence_check = df_all_raw_data_ru_unistair_columns[
    df_all_raw_data_ru_unistair_columns['Experiment'].isin(['3-properties', '4-properties'])
][['Experiment', 'Key_pressed', 'confidence']]


print(df_confidence_check.head(10))


def f_assign_category(row):
    if row['Experiment'] == '1-property':
        if row['Combined_Staircase.label'] == 'ori_stair_up':
            return 'orientation-up'
        elif row['Combined_Staircase.label'] == 'ori_stair_down':
            return 'orientation-down'
    return row['Category']


df_all_raw_data_ru_unistair_columns['Category'] = df_all_raw_data_ru_unistair_columns.apply(f_assign_category, axis=1)


nan_count_cat = df_all_raw_data_ru_unistair_columns['Category'].isna().sum()

print(f"Number of NaN values in the 'Category' column: {nan_count_cat}")


df_all_data_ruucc = df_all_raw_data_ru_unistair_columns.copy()


df_all_data_ruucc['participant_new'] = df_all_data_ruucc['participant']


df_all_data_ruucc.loc[(df_all_data_ruucc['participant'] == int(os.environ["S1_CODE_1"])) & (df_all_data_ruucc['Experiment'] == '1-property'), 'participant_new'] = int(os.environ["S1_CODE_1"])
df_all_data_ruucc.loc[(df_all_data_ruucc['participant'] == int(os.environ["S1_CODE_1"])) & (df_all_data_ruucc['Experiment'] == '4-properties'), 'participant_new'] = int(os.environ["S1_CODE_2"])


df_all_data_ruucc.loc[(df_all_data_ruucc['participant'] == int(os.environ["S1_CODE_3"])) & (df_all_data_ruucc['Experiment'] == '2-properties'), 'participant_new'] = int(os.environ["S1_CODE_4"])
df_all_data_ruucc.loc[(df_all_data_ruucc['participant'] == int(os.environ["S1_CODE_3"])) & (df_all_data_ruucc['Experiment'] == '3-properties'), 'participant_new'] = int(os.environ["S1_CODE_3"])


df_all_data_ruucc.loc[(df_all_data_ruucc['participant'] == int(os.environ["S1_CODE_5"])) & (df_all_data_ruucc['date'] == os.environ["S1_EXCLUDED_ATTEMPT_DATE"]), 'participant_new'] = None


df_all_data_ruucc = df_all_data_ruucc.dropna(subset=['participant_new'])

df_all_data_ruucc.reset_index(drop=True, inplace=True)


df_all_data_ruucc_participant_mis = df_all_data_ruucc
df_all_data_ruuccp = df_all_data_ruucc_participant_mis.copy()


print("Final columns after unification:")
print(df_all_data_ruuccp.columns.tolist())

# In[ ]:


# In[]:


from trials2counts import trials2counts
from fit_meta_d_MLE import fit_meta_d_MLE
from scipy.stats import norm
from scipy.optimize import Bounds, LinearConstraint, minimize, SR1


# In[]


df_final_data2 = df_all_data_ruuccp.copy()


def f_pre_process_rdkdata(dataframe):


    def f_refined_group_assignment(row):
        category = row['Category']
        experiment = row['Experiment']
        options_set = tuple([opt[:3].lower() for opt in row['options_shown'].split()])
        return category, experiment, options_set


    dataframe[['Category_Group', 'Experiment_Group', 'Options_Set']] = dataframe.apply(f_refined_group_assignment, axis=1, result_type='expand')


    def f_generate_stimuli(row):
        experiment = row['Experiment_Group']
        category = row['Category_Group']
        Exp_condition = row['Exp_condition']
        options_set = row['Options_Set']


        if experiment == '1-property':
            if Exp_condition == 'c_orientation':
                if options_set == ('yes', 'no'):
                    return 0
                elif options_set == ('no', 'yes'):
                    return 1
            if Exp_condition == 'nc_orientation':
                if options_set == ('no', 'yes'):
                    return 0
                elif options_set == ('yes', 'no'):
                    return 1
        elif experiment == '2-properties':
            if category == 'orientation':
                if options_set == ('ori', 'spe'):
                    return 0
                elif options_set == ('spe', 'ori'):
                    return 1
            elif category == 'speed':
                if options_set == ('spe', 'ori'):
                    return 0
                elif options_set == ('ori', 'spe'):
                    return 1
        elif experiment == '3-properties':
            if category == 'orientation':
                if options_set in [('ori', 'spe'), ('ori', 'den')]:
                    return 0
                elif options_set in [('spe', 'ori'), ('den', 'ori')]:
                    return 1
            elif category == 'speed':
                if options_set in [('spe', 'den'), ('spe', 'ori')]:
                    return 0
                elif options_set in [('ori', 'spe'), ('den', 'spe')]:
                    return 1
            elif category == 'density':
                if options_set in [('den', 'spe'), ('den', 'ori')]:
                    return 0
                elif options_set in [('ori', 'den'), ('spe', 'den')]:
                    return 1
        elif experiment == '4-properties':
            if category == 'orientation':
                if options_set in [('ori', 'spe'), ('ori', 'den'), ('ori', 'dot')]:
                    return 0
                elif options_set in [('spe', 'ori'), ('den', 'ori'), ('dot', 'ori')]:
                    return 1
            elif category == 'speed':
                if options_set in [('spe', 'ori'), ('spe', 'den'), ('spe', 'dot')]:
                    return 0
                elif options_set in [('ori', 'spe'), ('den', 'spe'), ('dot', 'spe')]:
                    return 1
            elif category == 'density':
                if options_set in [('den', 'ori'), ('den', 'spe'), ('den', 'dot')]:
                    return 0
                elif options_set in [('ori', 'den'), ('spe', 'den'), ('dot', 'den')]:
                    return 1
            elif category == 'dot_size':
                if options_set in [('dot', 'ori'), ('dot', 'spe'), ('dot', 'den')]:
                    return 0
                elif options_set in [('ori', 'dot'), ('spe', 'dot'), ('den', 'dot')]:
                    return 1
        return 0


    dataframe['Stimuli'] = dataframe.apply(f_generate_stimuli, axis=1)


    def f_assign_responses(row):
        experiment = row['Experiment_Group']
        category = row['Category_Group']
        options_set = tuple([opt[:3].lower() for opt in row['options_shown'].split()])
        corr_num = row['corr_num']
        Exp_condition = row['Exp_condition']

        if experiment == '1-property':
            if Exp_condition == 'c_orientation':
                if options_set == ('yes', 'no'):
                    return 0 if corr_num == 1 else 1
                elif options_set == ('no', 'yes'):
                    return 1 if corr_num == 1 else 0
            if Exp_condition == 'nc_orientation':
                if options_set == ('no', 'yes'):
                    return 0 if corr_num == 1 else 1
                elif options_set == ('yes', 'no'):
                    return 1 if corr_num == 1 else 0
        elif experiment == '2-properties':
            if category == 'orientation':
                if options_set == ('ori', 'spe'):
                    return 0 if corr_num == 1 else 1
                elif options_set == ('spe', 'ori'):
                    return 1 if corr_num == 1 else 0
            elif category == 'speed':
                if options_set == ('spe', 'ori'):
                    return 0 if corr_num == 1 else 1
                elif options_set == ('ori', 'spe'):
                    return 1 if corr_num == 1 else 0
        elif experiment == '3-properties':
            if category == 'orientation':
                if options_set in [('ori', 'spe'), ('ori', 'den')]:
                    return 0 if corr_num == 1 else 1
                elif options_set in [('spe', 'ori'), ('den', 'ori')]:
                    return 1 if corr_num == 1 else 0
            elif category == 'speed':
                if options_set in [('spe', 'den'), ('spe', 'ori')]:
                    return 0 if corr_num == 1 else 1
                elif options_set in [('ori', 'spe'), ('den', 'spe')]:
                    return 1 if corr_num == 1 else 0
            elif category == 'density':
                if options_set in [('den', 'spe'), ('den', 'ori')]:
                    return 0 if corr_num == 1 else 1
                elif options_set in [('ori', 'den'), ('spe', 'den')]:
                    return 1 if corr_num == 1 else 0
        elif experiment == '4-properties':
            if category == 'orientation':
                if options_set in [('ori', 'spe'), ('ori', 'den'), ('ori', 'dot')]:
                    return 0 if corr_num == 1 else 1
                elif options_set in [('spe', 'ori'), ('den', 'ori'), ('dot', 'ori')]:
                    return 1 if corr_num == 1 else 0
            elif category == 'speed':
                if options_set in [('spe', 'ori'), ('spe', 'den'), ('spe', 'dot')]:
                    return 0 if corr_num == 1 else 1
                elif options_set in [('ori', 'spe'), ('den', 'spe'), ('dot', 'spe')]:
                    return 1 if corr_num == 1 else 0
            elif category == 'density':
                if options_set in [('den', 'ori'), ('den', 'spe'), ('den', 'dot')]:
                    return 0 if corr_num == 1 else 1
                elif options_set in [('ori', 'den'), ('spe', 'den'), ('dot', 'den')]:
                    return 1 if corr_num == 1 else 0
            elif category == 'dot_size':
                if options_set in [('dot', 'ori'), ('dot', 'spe'), ('dot', 'den')]:
                    return 0 if corr_num == 1 else 1
                elif options_set in [('ori', 'dot'), ('spe', 'dot'), ('den', 'dot')]:
                    return 1 if corr_num == 1 else 0

        return 0 if corr_num == 1 else 1


    dataframe['Responses'] = dataframe.apply(f_assign_responses, axis=1)


    dataframe['Confidence'] = dataframe['confidence'].apply(lambda x: 2 if x == 'high confidence' else 1)
    dataframe['Subject'] = dataframe['participant_new']
    dataframe.rename(columns={'Accuracy': 'accuracy'}, inplace=True)
    dataframe['Accuracy'] = dataframe['accuracy'].apply(lambda x: 1 if x == 'correct' else 0)


    columns_of_interest = ['Subject','Experiment','Category', 'Stimuli', 'Responses', 'Accuracy', 'Confidence', 'confidence', 'Options_Set', 'options_shown']
    return dataframe[columns_of_interest]


processed_df_final_data2 = f_pre_process_rdkdata(df_final_data2)


def f_pre_pro_meta_d_simple(dataframe):
    experiments = dataframe['Experiment'].unique()
    all_experiment_data = []

    for experiment in experiments:
        print(f"Processing experiment: {experiment}")
        exp_df = dataframe[dataframe['Experiment'] == experiment]
        subjects = exp_df['Subject'].unique()
        experiment_data = {'experiment': experiment, 'subjects': []}

        for subject_id in subjects:
            print(f"  Processing subject: {subject_id}")
            subject_df = exp_df[exp_df['Subject'] == subject_id]
            subject_data = {'subject_id': subject_id, 'results': {}}


            stimID_array = subject_df['Stimuli'].to_numpy()
            response_array = subject_df['Responses'].to_numpy()
            rating_array = subject_df['Confidence'].to_numpy()


            nR_S1, nR_S2 = trials2counts(stimID_array, response_array, rating_array, 2, 1)

            try:
                subject_fit_result = fit_meta_d_MLE(nR_S1, nR_S2)
            except ValueError:
                print(f"    Error in processing subject {subject_id}. Assigning NaN.")
                subject_fit_result = np.nan


            subject_data['results'] = {
                'nR_S1': nR_S1,
                'nR_S2': nR_S2,
                'fit_result': subject_fit_result
            }

            experiment_data['subjects'].append(subject_data)

        all_experiment_data.append(experiment_data)

    return all_experiment_data


all_sub_metad_df_final_data2 = f_pre_pro_meta_d_simple(processed_df_final_data2)


def f_flatten_subject_data(all_experiment_data):
    flattened_data = []
    for experiment_data in all_experiment_data:
        experiment = experiment_data['experiment']
        for subject_data in experiment_data['subjects']:
            subject_id = subject_data['subject_id']

            results_data = subject_data['results']
            flattened_dict = {'subject_id': subject_id, 'experiment': experiment}


            for key, value in results_data.items():
                if isinstance(value, dict):
                    for inner_key, inner_value in value.items():
                        flattened_dict[f"{inner_key}"] = inner_value
                else:
                    flattened_dict[key] = value
            flattened_data.append(flattened_dict)


    df_results = pd.DataFrame(flattened_data)
    return df_results


df_metad_results_df_final_data2 = f_flatten_subject_data(all_sub_metad_df_final_data2)


def f_relabel_df(dataframe):
    dataframe.rename(columns={'da': "d_prime",
                              'meta_da':'meta_d',
                              'M_diff':'M_difference',
                              'meta_ca':'criterion_type_1',
                              't2ca_rS1':'criterion_S1',
                              't2ca_rS2':'criterion_S2'
                              }, inplace=True)
    return dataframe


df_metad_results2_df_final_data2 = f_relabel_df(df_metad_results_df_final_data2)


def f_sdt_measures_per_sub(dataframe):

    subjects = dataframe['Subject'].unique()
    subject_sdt_measures = []

    for subject in subjects:
        subject_df = dataframe[dataframe['Subject'] == subject]


        hits = subject_df[(subject_df['Stimuli'] == 1) & (subject_df['Accuracy'] == 1)].shape[0]
        misses = subject_df[(subject_df['Stimuli'] == 1) & (subject_df['Accuracy'] == 0)].shape[0]
        false_alarms = subject_df[(subject_df['Stimuli'] == 0) & (subject_df['Accuracy'] == 0)].shape[0]
        correct_rejections = subject_df[(subject_df['Stimuli'] == 0) & (subject_df['Accuracy'] == 1)].shape[0]


        subject_sdt_measures.append({
            'subject_id': subject,
            'Hits': hits,
            'Misses': misses,
            'False Alarms': false_alarms,
            'Correct Rejections': correct_rejections
        })


    sdt_measures_df = pd.DataFrame(subject_sdt_measures)

    return sdt_measures_df


sdt_measures_per_sub_processed_df_final_data2 = f_sdt_measures_per_sub(processed_df_final_data2)


def merge_sdt_measures_with_flattened_data(flattened_df, sdt_measures_df):

    merged_df = pd.merge(flattened_df, sdt_measures_df, on='subject_id', how='left')
    return merged_df


df_combined_metad_RDK_CL = merge_sdt_measures_with_flattened_data(df_metad_results2_df_final_data2, sdt_measures_per_sub_processed_df_final_data2)


def filter_and_report(df, d_prime_threshold=0.5):
    experiments = df['experiment'].unique()
    all_filtered_data = []
    all_excluded_subjects = []
    excluded_subject_ids = []

    for experiment in experiments:
        print(f"Processing experiment: {experiment}")
        exp_df = df[df['experiment'] == experiment]


        filtered_df = exp_df[exp_df['d_prime'] > d_prime_threshold]


        excluded_subjects = exp_df[~exp_df['subject_id'].isin(filtered_df['subject_id'])]


        if not excluded_subjects.empty:
            print(f"Excluded subjects in {experiment}:")
            for index, row in excluded_subjects.iterrows():
                print(f"Subject ID: {row['subject_id']}, d_prime: {row['d_prime']}")
                all_excluded_subjects.append({'subject_id': row['subject_id'], 'experiment': experiment, 'd_prime': row['d_prime']})
                excluded_subject_ids.append(row['subject_id'])
        else:
            print(f"No subjects were excluded in {experiment}.")


        all_filtered_data.append(filtered_df)


    final_filtered_df = pd.concat(all_filtered_data, ignore_index=True)


    if all_excluded_subjects:
        print("\nSummary of all excluded subjects:")
        for excluded in all_excluded_subjects:
            print(f"Experiment: {excluded['experiment']}, Subject ID: {excluded['subject_id']}, d_prime: {excluded['d_prime']}")
    else:
        print("\nNo subjects were excluded from any experiment.")


    return final_filtered_df, excluded_subject_ids


df_combined_metad_RDK_CL_filtered, excluded_subjects_list_SDT = filter_and_report(df_combined_metad_RDK_CL)

print(excluded_subjects_list_SDT)

experiment_order = ["1-property", "2-properties", "3-properties", "4-properties"]
df_combined_metad_RDK_CL_filtered['experiment'] = pd.Categorical(
    df_combined_metad_RDK_CL_filtered['experiment'],
    categories=experiment_order,
    ordered=True
)

df_combined_metad_RDK_CL_filtered = df_combined_metad_RDK_CL_filtered.sort_values(by='experiment').reset_index(drop=True)


# In[]


df_all_data_ruuccp = df_all_data_ruuccp.copy()


df_all_data_ruuccp["source_row_id"] = np.arange(
    len(df_all_data_ruuccp)
)


df_all_data_ruuccp["trial_order"] = (
    df_all_data_ruuccp
    .groupby(["participant_new", "date"])["Main_stimuli.started"]
    .rank(method="first")
    .astype("Int64")
)


df_final_data3 = df_all_data_ruuccp.copy()

df_filtered_data3 = df_final_data3.loc[~df_final_data3['participant_new'].isin(excluded_subjects_list_SDT)].copy()


df_filtered_data3.loc[df_filtered_data3['Experiment'] == '2-properties', 'angle_diff_rdk1_rdk2'] = df_filtered_data3['angle_diff_rdk1_rdk22']


def f_preprocess_data_Nout(df):

    df = df.dropna(subset=['selected_angle']).copy()


    def convert_angle(angle):
        return angle - 360 if angle > 180 else angle

    df['ori_rdk2_corr'] = df['ori_rdk2'].apply(convert_angle)


    data = df[[
        "Experiment", "Category",


        "ori_rdk1", "ori_rdk2", "ori_rdk2_corr",
        "Ori_rdk3",
        "angle_diff_rdk1_rdk2",


        "selected_angle", "corr_select_angle",
        "participant_new", "corr_num",
        "Accuracy", "confidence",


        "participant", "date", "session", "expName",


        "source_row_id", "trial_order",
        "Trial_index", "Combined_Staircase.thisN",
        "Main_stimuli.started",


        "dots_mem1.started", "dots_perc.started",
        "Last_rdk.started", "Last_rdk.stopped",


        "Perceptual_report.started",
        "Perceptual_report.stopped",
        "WM_report_2AFC.started",
        "WM_report_2AFC.stopped",


        "Key_pressed", "corr_response"
    ]].copy()


    data = data.rename(columns={
        "Ori_rdk3": "ori_rdk3"
    })


    data['error_distance'] = data['selected_angle'] - data['ori_rdk2_corr']
    data['error_distance_360'] = data['corr_select_angle'] - data['ori_rdk2']


    def f_angular_difference(angle1, angle2):
        difference = np.abs(angle1 - angle2)
        if difference > 180:
            difference = 360 - difference
        sign = 1 if ((angle2 - angle1 + 360) % 360) < 180 else -1
        return sign * difference

    data['corrected_error_distance'] = data.apply(lambda row: f_angular_difference(row['ori_rdk2_corr'], row['selected_angle']), axis=1)
    data['corr2_error_distance'] = data.apply(
        lambda row: f_angular_difference(row['ori_rdk2'], row['corr_select_angle']), axis=1)


    mean_distance = data['corrected_error_distance'].mean()
    std_distance = data['corrected_error_distance'].std()
    pooled = data.loc[
        np.abs(data['corrected_error_distance'] - mean_distance) <= 3 * std_distance
    ]
    retained_counts = pooled.groupby("participant_new").size().reindex(
        df["participant_new"].unique(), fill_value=0
    )
    low_retained = retained_counts[retained_counts < 100]
    print(f"Pooled 3-SD trial exclusion: {len(data) - len(pooled)} trials")
    print("Participants below 100 retained RDK2 trials:", low_retained.to_dict())
    data = pooled.loc[~pooled["participant_new"].isin(low_retained.index)].copy()


    def f_determine_effect(row):
        if np.sign(row['angle_diff_rdk1_rdk2']) == np.sign(row['corrected_error_distance']):
            return 'Motion repulsion'
        else:
            return 'Motion attraction'

    data['effect'] = data.apply(f_determine_effect, axis=1)


    results = []
    angle_diff_proportions_list = []


    experiments = data['Experiment'].unique()
    for experiment in experiments:

        df_exp = data[data['Experiment'] == experiment]


        total_trials = len(df_exp)


        repulsion_trials = len(df_exp[df_exp['effect'] == 'Motion repulsion'])
        repulsion_proportion = repulsion_trials / total_trials

        attraction_trials = len(df_exp[df_exp['effect'] == 'Motion attraction'])
        attraction_proportion = attraction_trials / total_trials


        if attraction_trials == 0:
            repulsion_attraction_ratio = np.nan
        else:
            repulsion_attraction_ratio = repulsion_trials / attraction_trials


        angle_diff_proportions = df_exp.groupby('angle_diff_rdk1_rdk2')['effect'].value_counts(normalize=True).unstack().fillna(0)
        angle_diff_proportions['Experiment'] = experiment
        angle_diff_proportions_list.append(angle_diff_proportions)


        results.append({
            'Experiment': experiment,
            'Repulsion Proportion': repulsion_proportion,
            'Attraction Proportion': attraction_proportion,
            'Repulsion/Attraction Ratio': repulsion_attraction_ratio
        })


    results_df = pd.DataFrame(results)


    angle_diff_proportions_df = pd.concat(angle_diff_proportions_list, ignore_index=True)

    return data, results_df, angle_diff_proportions_df


valid_direction_counts = df_filtered_data3.groupby("participant_new")["selected_angle"].count()
low_valid = valid_direction_counts[valid_direction_counts < 50]
print("Participants below 50 valid RDK2 direction reports:", low_valid.to_dict())
mre_input = df_filtered_data3.loc[~df_filtered_data3["participant_new"].isin(low_valid.index)]
df_MRE_data3, metrics_by_experiment_df, angle_diff_proportions_df = f_preprocess_data_Nout(mre_input)
eligible_cl_ids = df_MRE_data3["participant_new"].unique()
additional_exclusions = set(valid_direction_counts.index) - set(eligible_cl_ids)
print("Additional participant exclusions:", sorted(additional_exclusions))


df_manuscript_wm_trials = df_final_data3.loc[
    df_final_data3["participant_new"].isin(eligible_cl_ids)
].copy()
df_combined_metad_RDK_CL_filtered = df_combined_metad_RDK_CL_filtered.loc[
    df_combined_metad_RDK_CL_filtered["subject_id"].isin(eligible_cl_ids)
].copy()


df_MRE_data3_extended = df_MRE_data3.copy()


df_MRE_data3_extended["RT_RDK_to_report_end"] = (
    df_MRE_data3_extended["WM_report_2AFC.stopped"]
    - df_MRE_data3_extended["Last_rdk.started"]
)


df_MRE_data3_extended["RT_WM_report"] = (
    df_MRE_data3_extended["WM_report_2AFC.stopped"]
    - df_MRE_data3_extended["WM_report_2AFC.started"]
)


df_MRE_data3_extended["RT_perceptual_report"] = (
    df_MRE_data3_extended["Perceptual_report.stopped"]
    - df_MRE_data3_extended["Perceptual_report.started"]
)


df_MRE_data3_extended["RT_valid"] = (
    (df_MRE_data3_extended["RT_RDK_to_report_end"] > 0.5)
    & (df_MRE_data3_extended["RT_RDK_to_report_end"] < 10)
)


output_path = os.environ["S1_PRIVATE_OUTPUT_CSV"]


df_MRE_data3_extended.to_csv(output_path, index=False)

print("Extended CL dataset saved.")
print("Trials:", len(df_MRE_data3_extended))
print("Participants:", df_MRE_data3_extended["participant_new"].nunique())
print("Columns:", len(df_MRE_data3_extended.columns))

print("\nMissing chronological information:")
print(
    df_MRE_data3_extended[
        ["trial_order", "Main_stimuli.started", "date"]
    ].isna().sum()
)

print("\nReaction-time summary:")
print(
    df_MRE_data3_extended[
        [
            "RT_RDK_to_report_end",
            "RT_WM_report",
            "RT_perceptual_report"
        ]
    ].describe().round(3)
)


saved_cl = pd.read_csv(output_path)
saved_ids = set(saved_cl["participant_new"])
saved_counts = saved_cl.groupby("participant_new").size()
saved_by_condition = saved_cl.groupby("Experiment")["participant_new"].nunique().to_dict()
if (
    saved_ids != set(eligible_cl_ids)
    or len(saved_cl) != len(df_MRE_data3_extended)
    or not saved_counts.ge(100).all()
    or not valid_direction_counts.reindex(saved_counts.index).ge(50).all()
    or not saved_cl["selected_angle"].notna().all()
):
    raise ValueError("Saved CL export failed participant or trial eligibility checks.")


expected_by_condition = dict(zip(experiment_order, [19, 19, 20, 20]))
if (
    len(saved_ids) != 78
    or len(saved_cl) != 22519
    or int(os.environ["S1_CODE_6"]) in saved_ids
    or additional_exclusions != {int(os.environ["S1_CODE_6"])}
    or saved_by_condition != expected_by_condition
):
    warnings.warn(
        f"CL audit discrepancy: exclusions={sorted(additional_exclusions)}, "
        f"participants={len(saved_ids)}, trials={len(saved_cl)}, "
        f"participants by condition={saved_by_condition}",
        RuntimeWarning,
    )
print(f"Verified CL export: {output_path}")
print(f"Participants: {len(saved_ids)}; trials: {len(saved_cl)}")
print(saved_cl.groupby("Experiment")["participant_new"].agg(participants="nunique", trials="size"))


# In[113]:


color_palette = ['#0173B2', '#DE8F05', '#029E73', '#D55E00', '#CC78BC', '#CA9161', '#FBAFE4', '#949494']
category_color_map = {
    'orientation': color_palette[0],
    'orientation-up': '#5DA5DA',
    'orientation-down': '#00509E',
    'speed': color_palette[1],
    'density': color_palette[2],
    'dot_size': color_palette[4]
}


category_order = ["orientation", "speed", "density", "dot_size"]


category_hatch_patterns = {
    'ori_up': '//', 'ori_down': '\\\\', 'ori': 'x', 'speed': '--', 'density': '', 'dot_size': 'o'
}


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


category_color_map = {
    'orientation': '#0173B2',
    'orientation-up': '#5DA5DA',
    'orientation-down': '#00509E',
    'speed': '#DE8F05',
    'density': '#029E73',
    'dot_size': '#CC78BC'
}

experiment_order = [
    '1-property',
    '2-properties',
    '3-properties',
    '4-properties'
]

category_order = [
    'orientation',
    'speed',
    'density',
    'dot_size'
]

category_labels = {
    'orientation': 'Motion direction',
    'orientation-up': 'Higher starting value',
    'orientation-down': 'Lower starting value',
    'speed': 'Speed',
    'density': 'Dot density',
    'dot_size': 'Dot size'
}


category_units = {
    'orientation': 'Direction difference (°)',
    'speed': 'Speed difference (staircase units)',
    'density': 'Density difference (dots)',
    'dot_size': 'Size difference (pixels)'
}


def f_plot_staircases_summary(
    df,
    participant_col='participant',
    save_path=None
):

    trial_col = 'Combined_Staircase.thisN'
    intensity_col = 'Combined_Staircase.intensity'

    df_plot = df.copy()


    df_plot[trial_col] = pd.to_numeric(
        df_plot[trial_col], errors='coerce'
    )

    df_plot[intensity_col] = pd.to_numeric(
        df_plot[intensity_col], errors='coerce'
    )

    df_plot = df_plot.dropna(
        subset=[trial_col, intensity_col, participant_col]
    )


    df_subject = (
        df_plot.groupby(
            ['Experiment', 'Category',
             participant_col, trial_col]
        )[intensity_col]
        .mean()
        .reset_index()
    )


    df_summary = (
        df_subject.groupby(
            ['Experiment', 'Category', trial_col]
        )[intensity_col]
        .agg(
            mean='mean',
            sem='sem',
            n='count'
        )
        .reset_index()
    )


    fig, axes = plt.subplots(
        nrows=4,
        ncols=4,
        figsize=(17, 11),
        sharex=True,
        sharey='col'
    )


    for row, experiment in enumerate(experiment_order):

        for col, category in enumerate(category_order):

            ax = axes[row, col]


            if col > row:
                ax.set_visible(False)
                continue


            if experiment == '1-property' and category == 'orientation':
                categories_to_plot = [
                    'orientation-up',
                    'orientation-down'
                ]
            else:
                categories_to_plot = [category]


            for staircase in categories_to_plot:

                subset = df_summary[
                    (df_summary['Experiment'] == experiment) &
                    (df_summary['Category'] == staircase)
                ].sort_values(trial_col)

                if subset.empty:
                    continue

                x = subset[trial_col].to_numpy(dtype=float)
                y = subset['mean'].to_numpy(dtype=float)
                sem = subset['sem'].to_numpy(dtype=float)

                color = category_color_map[staircase]


                ax.plot(
                    x, y,
                    color=color,
                    linewidth=1.5,
                    label=category_labels[staircase]
                )


                ax.fill_between(
                    x,
                    y - sem,
                    y + sem,
                    color=color,
                    alpha=0.18,
                    linewidth=0
                )


            ax.set_ylabel(
                category_units[category],
                fontsize=9
            )


            ax.tick_params(
                axis='both',
                labelsize=9,
                labelleft=True
            )


            ax.grid(
                True,
                axis='y',
                linestyle='--',
                alpha=0.2
            )

            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)


            if row == 0 and col == 0:
                ax.legend(
                    fontsize=8,
                    frameon=False
                )


            if row == 3:
                ax.set_xlabel('Trial number', fontsize=10)


    for col, category in enumerate(category_order):

        position = axes[0, col].get_position()

        fig.text(
            (position.x0 + position.x1) / 2,
            0.92,
            category_labels[category],
            ha='center',
            va='center',
            fontsize=13,
            fontweight='bold',
            color=category_color_map[category]
        )


    for row, experiment in enumerate(experiment_order):

        position = axes[row, 0].get_position()

        fig.text(
            0.025,
            (position.y0 + position.y1) / 2,
            experiment,
            ha='center',
            va='center',
            rotation=90,
            fontsize=12,
            fontweight='bold'
        )

    fig.suptitle(
        'Adaptive staircase trajectories across working-memory conditions',
        fontsize=17,
        fontweight='bold',
        y=0.98
    )

    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        bottom=0.07,
        top=0.89,
        wspace=0.40,
        hspace=0.25
    )


    for col in range(4):
        position = axes[0, col].get_position()
        fig.texts[col].set_x(
            (position.x0 + position.x1) / 2
        )

    for row in range(4):
        position = axes[row, 0].get_position()
        fig.texts[4 + row].set_y(
            (position.y0 + position.y1) / 2
        )

    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches='tight',
            facecolor='white'
        )

    plt.show()

    return df_summary


df_staircase_summary = f_plot_staircases_summary(
    df_manuscript_wm_trials,
    participant_col='participant_new',
    save_path=None
)


# In[]:


# In[117]:


color_palette_bars = ['#9E4318', '#FF8C56']
y_axis_limit = 3500
figsize_single_plot = (10, 5)
figsize_multiple_plots = (20, 5)

experiment_order = ['1-property', '2-properties', '3-properties', '4-properties']

experiment_colors_wm = {
         '1-property': '#a6cee3',
         '2-properties': '#1f78b4',
         '3-properties': '#08519c',
         '4-properties': '#08306b'
 }


category_order_all_cat = ['ori_up', 'ori_down', 'ori', 'speed', 'density', 'dot_size']
category_rename_map = {
    'orientation-up': 'ori_up',
    'orientation-down': 'ori_down',
    'orientation': 'ori',
    'speed': 'speed',
    'density': 'density',
    'dot_size': 'dot_size'
}
category_color_map_all_var = {
    'ori_up': '#5DA5DA',
    'ori_down': '#00509E',
    'ori': color_palette[0],
    'speed': color_palette[1],
    'density': color_palette[2],
    'dot_size': color_palette[4]
}


def f_accur_confi_freq(dataframe):

    df_copy = dataframe.copy()


    v_mean_accuracy_all = df_copy['corr_num'].mean() * 100
    print(f"Mean Accuracy: {v_mean_accuracy_all:.2f}%")


    s_mean_accuracy_per_category_converted = df_copy.groupby("Category")["corr_num"].mean() * 100
    print(s_mean_accuracy_per_category_converted)


    print('Unique values in confidence:', df_copy['confidence'].unique())


    pivot_table = pd.pivot_table(df_copy, index='Accuracy', columns='confidence', aggfunc='size', fill_value=0)
    pivot_table.loc['Total', :] = pivot_table.sum(axis=0)
    pivot_table.loc[:, 'Total'] = pivot_table.sum(axis=1)


    plot_data = pivot_table.drop('Total', axis=0).drop('Total', axis=1)


    ax = plot_data.plot(kind='bar', figsize=figsize_single_plot, color=color_palette_bars)
    plt.title('Accuracy and Confidence Frequency', fontsize=16)
    plt.xlabel('Accuracy', fontsize=14)
    plt.ylabel('Frequency', fontsize=14)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='#EEEEEE')
    ax.xaxis.grid(False)
    plt.xticks(rotation=0, fontsize=12)
    plt.show()


def f_accur_confi_freq_side_by_side(dataframe, experiment_order):
    """
    Plot Accuracy and Confidence Frequency side by side for each experiment.
    Includes global `experiment_colors_wm` for experiment colors and hatch patterns for confidence levels.
    """

    excluded_subjects = [int(os.environ["S1_CODE_7"]), int(os.environ["S1_CODE_8"]), int(os.environ["S1_CODE_5"])]


    df_copy = dataframe.copy()
    df_copy = df_copy[~df_copy['participant_new'].isin(excluded_subjects)]


    df_copy['Experiment'] = pd.Categorical(df_copy['Experiment'], categories=experiment_order, ordered=True)


    df_copy = df_copy.sort_values(by='Experiment')


    experiments = df_copy['Experiment'].unique()
    confidence_levels = df_copy['confidence'].unique()


    fig, axes = plt.subplots(1, len(experiments), figsize=(15, 6), sharey=True)


    confidence_hatches = {'low confidence': '', 'high confidence': '//'}


    y_axis_limit = 0
    for exp in experiments:
        df_exp = df_copy[df_copy['Experiment'] == exp]
        pivot_table = pd.pivot_table(df_exp, index='Accuracy', columns='confidence', aggfunc='size', fill_value=0)
        y_axis_limit = max(y_axis_limit, pivot_table.sum(axis=1).max())


    for i, exp in enumerate(experiments):
        print(f"\nGenerating plot for Experiment: {exp}")


        df_exp = df_copy[df_copy['Experiment'] == exp]


        pivot_table = pd.pivot_table(df_exp, index='Accuracy', columns='confidence', aggfunc='size', fill_value=0)


        print(f"Pivot Table for {exp}:\n{pivot_table}\n")


        ax = axes[i]
        for conf_level in confidence_levels:

            x_positions = np.arange(len(pivot_table.index)) + (0.2 if conf_level == 'high confidence' else -0.2)


            color = experiment_colors_wm.get(exp, '#CCCCCC')
            hatch = confidence_hatches.get(conf_level, '')


            ax.bar(
                x_positions,
                pivot_table[conf_level],
                width=0.4,
                label=f'{conf_level.capitalize()}',
                color=color,
                hatch=hatch,
                edgecolor='black',
                zorder=2,
            )


        ax.text(
            0.5, 0.97,
            f'{exp}',
            fontsize=20, fontweight='bold',
            color=experiment_colors_wm.get(exp, '#000000'),
            ha='center', va='bottom', transform=ax.transAxes
            )
        if i == 0:
            ax.set_ylabel('Frequency', fontsize=20, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#DDDDDD')
        ax.tick_params(bottom=False, left=False, labelsize=18)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color='#EEEEEE')
        ax.xaxis.grid(False)
        ax.set_ylim(0, y_axis_limit * 1.1)
        ax.set_xticks(np.arange(len(pivot_table.index)))
        ax.set_xticklabels([''] * len(pivot_table.index))


        ax.text(0, 4400, 'Correct', ha='center', fontsize=16, fontweight='bold')
        ax.text(1, 4400, 'Incorrect', ha='center', fontsize=16, fontweight='bold')


    plt.suptitle('Accuracy and Confidence Frequency by Experiment', fontsize=24, fontweight='bold')


    fig.text(0.5, 0.02, 'Accuracy', ha='center', fontsize=20, fontweight='bold')


    legend_elements = [
        Patch(facecolor=experiment_colors_wm.get('2-properties', '#CCCCCC'), edgecolor='black', label='Low Confidence'),
        Patch(facecolor=experiment_colors_wm.get('2-properties', '#CCCCCC'), hatch='//', edgecolor='black', label='High Confidence')
    ]
    plt.legend(handles=legend_elements, bbox_to_anchor=(0.95, 0.85), ncol=2, fontsize=18)


    plt.show()

df_final_data1 = df_manuscript_wm_trials.copy()
f_accur_confi_freq_side_by_side(df_final_data1, experiment_order)


def f_accur_confi_propor(dataframe):


    pivot_table2 = pd.pivot_table(dataframe, index='Accuracy', columns='confidence', aggfunc='size', fill_value=0)


    pivot_table_normalized = pivot_table2.div(pivot_table2.sum(axis=1), axis=0)


    ax = pivot_table_normalized.plot(kind='bar', figsize=figsize_single_plot, capsize=5, color=color_palette_bars)


    plt.title('Proportion of Accuracy and Confidence', fontsize=16)
    plt.xlabel('Accuracy', fontsize=14)
    plt.ylabel('Proportion', fontsize=14)
    plt.ylim(0, 1.0)


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='#EEEEEE')
    ax.xaxis.grid(False)


    plt.xticks(rotation=0, fontsize=12)


    plt.tight_layout()
    plt.show()


    if 'high confidence' in pivot_table_normalized.columns:
        high_confidence_data = pivot_table_normalized['high confidence']


        ax = high_confidence_data.plot(kind='bar', figsize=figsize_single_plot, color=color_palette_bars[0])


        plt.title('Proportion of High Confidence Accuracy', fontsize=16)
        plt.xlabel('Accuracy', fontsize=14)
        plt.ylabel('Proportion', fontsize=14)
        plt.ylim(0, 1.0)


        for p in ax.patches:
            ax.annotate(f'{p.get_height():.2f}', (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='center', xytext=(0, 10), textcoords='offset points', fontsize=10)


        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#DDDDDD')
        ax.tick_params(bottom=False, left=False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color='#EEEEEE')
        ax.xaxis.grid(False)


        plt.xticks(rotation=0, fontsize=12)


        plt.tight_layout()
        plt.show()


def f_accur_confi_propor_by_experiment(dataframe, experiment_order):

    df_copy = dataframe.copy()


    df_copy['Experiment'] = pd.Categorical(df_copy['Experiment'], categories=experiment_order, ordered=True)


    df_copy = df_copy.sort_values(by='Experiment')


    experiments = df_copy['Experiment'].unique()
    fig, axes = plt.subplots(1, len(experiments), figsize=figsize_multiple_plots, sharey=True)


    for i, exp in enumerate(experiments):
        print(f"\nGenerating proportion plot for Experiment: {exp}")


        df_exp = df_copy[df_copy['Experiment'] == exp]


        pivot_table = pd.pivot_table(df_exp, index='Accuracy', columns='confidence', aggfunc='size', fill_value=0)
        pivot_table_normalized = pivot_table.div(pivot_table.sum(axis=1), axis=0)


        ax = pivot_table_normalized.plot(kind='bar', ax=axes[i], capsize=5, color=color_palette_bars)
        ax.set_title(f'{exp}', fontsize=16)
        ax.set_xlabel('Accuracy', fontsize=12)
        ax.set_ylabel('Proportion', fontsize=12)
        ax.set_ylim(0, 1.0)


        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#DDDDDD')
        ax.tick_params(bottom=False, left=False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color='#EEEEEE')
        ax.xaxis.grid(False)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=10)


    plt.suptitle('Proportion of Accuracy and Confidence by Experiment', fontsize=20)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


    fig, axes = plt.subplots(1, len(experiments), figsize=figsize_multiple_plots, sharey=True)

    for i, exp in enumerate(experiments):
        print(f"\nGenerating high confidence plot for Experiment: {exp}")


        df_exp = df_copy[df_copy['Experiment'] == exp]


        pivot_table = pd.pivot_table(df_exp, index='Accuracy', columns='confidence', aggfunc='size', fill_value=0)
        pivot_table_normalized = pivot_table.div(pivot_table.sum(axis=1), axis=0)


        if 'high confidence' in pivot_table_normalized.columns:
            high_confidence_data = pivot_table_normalized['high confidence']


            ax = high_confidence_data.plot(kind='bar', ax=axes[i], color=color_palette_bars[0])
            ax.set_title(f'{exp}', fontsize=16)
            ax.set_xlabel('Accuracy', fontsize=12)
            ax.set_ylabel('Proportion', fontsize=12)
            ax.set_ylim(0, 1.0)


            for p in ax.patches:
                ax.annotate(f'{p.get_height():.2f}', (p.get_x() + p.get_width() / 2., p.get_height()),
                            ha='center', va='center', xytext=(0, 10), textcoords='offset points', fontsize=10)


            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_color('#DDDDDD')
            ax.tick_params(bottom=False, left=False)
            ax.set_axisbelow(True)
            ax.yaxis.grid(True, color='#EEEEEE')
            ax.xaxis.grid(False)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=10)


    plt.suptitle('Proportion of High Confidence Accuracy by Experiment', fontsize=20)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


def f_accur_categ(dataframe, title):
    """
    Plot Accuracy bar graph per category with hatch patterns and a fixed color.
    Bars are colored using the "3-properties" experiment color.
    """

    df_copy = dataframe.copy()


    df_copy['Category'] = df_copy['Category'].replace(category_rename_map)


    df_copy['Category'] = pd.Categorical(df_copy['Category'], categories=category_order_all_cat, ordered=True)
    df_copy.sort_values('Category', inplace=True)


    v_mean_accuracy_all = df_copy['corr_num'].mean() * 100


    mean_accuracy_per_category = df_copy.groupby("Category")["corr_num"].agg(['mean', sem])
    mean_accuracy_per_category['mean'] *= 100
    mean_accuracy_per_category['sem'] *= 100

    categories = mean_accuracy_per_category.index
    accuracies = mean_accuracy_per_category['mean'].values
    errors = mean_accuracy_per_category['sem'].values


    fixed_color = experiment_colors_wm['3-properties']


    plt.figure(figsize=figsize_single_plot)
    bars = plt.bar(
        categories,
        accuracies,
        yerr=errors,
        color=fixed_color,
        edgecolor='black',
        capsize=5
    )


    for bar, cat in zip(bars, categories):
        bar.set_hatch(category_hatch_patterns.get(cat, ''))


    plt.title(title, fontsize=18, pad=16, fontweight='bold')
    plt.ylabel('Mean Accuracy (%) & SEM', fontsize=16, fontweight='bold')


    plt.ylim(50, 100)


    plt.axhline(y=v_mean_accuracy_all, color='r', linestyle='--', label=f'Overall Mean Accuracy ({v_mean_accuracy_all:.2f}%)')


    plt.legend(fontsize=16)
    plt.xticks(rotation=0, fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')


    plt.grid(axis='y', linestyle='--', linewidth=0.5)
    plt.show()


def f_accur_categ_by_experiment(dataframe, title):
    """
    Plot Accuracy per Category - Split by Experiment, with Value Count.
    Includes global `experiment_order` and `experiment_colors_wm` for ordering and aesthetics.
    """

    df_copy = dataframe.copy()


    df_copy['Experiment'] = pd.Categorical(df_copy['Experiment'], categories=experiment_order, ordered=True)


    df_copy['Category'] = df_copy['Category'].replace(category_rename_map)


    df_copy['Category'] = pd.Categorical(df_copy['Category'], categories=category_order_all_cat, ordered=True)


    df_copy.sort_values(by=['Experiment', 'Category'], inplace=True)


    experiments = df_copy['Experiment'].unique()
    fig, axes = plt.subplots(1, len(experiments), figsize=(15, 6), sharey=True)


    fig.text(0.5, 0.9, title, fontsize=20, fontweight='bold', ha='center')


    fig.text(0.5, 0.001, 'Category', ha='center', fontsize=16, fontweight='bold')


    count_annotations = ['n~3000', 'n~3000', 'n~1950', 'n~1600']


    for i, exp in enumerate(experiments):
        print(f"\nGenerating plot for Experiment: {exp}")


        df_exp = df_copy[df_copy['Experiment'] == exp]


        mean_accuracy_per_category = df_exp.groupby("Category", observed=False)["corr_num"].agg(['mean', sem, 'count'])
        mean_accuracy_per_category = mean_accuracy_per_category[mean_accuracy_per_category['count'] > 0]
        mean_accuracy_per_category['mean'] *= 100
        mean_accuracy_per_category['sem'] *= 100


        print(f"Number of values used per category for {exp}:\n", mean_accuracy_per_category['count'])

        categories = mean_accuracy_per_category.index
        accuracies = mean_accuracy_per_category['mean'].values
        errors = mean_accuracy_per_category['sem'].values


        ax = axes[i]
        bars = ax.bar(
            categories,
            accuracies,
            yerr=errors,
            color=[experiment_colors_wm.get(exp, '#333333') for _ in categories],
            capsize=5
        )


        ax.text(
            0.5, 0.92,
            f'{exp}',
            fontsize=18, fontweight='bold', color=experiment_colors_wm.get(exp, '#000000'),
            ha='center', va='bottom', transform=ax.transAxes
        )

        if i == 0:
            ax.set_ylabel('Mean Accuracy (%) & SEM', fontsize=14, fontweight='bold')
        ax.set_ylim(50, 100)


        v_mean_accuracy_all = df_exp['corr_num'].mean() * 100
        ax.axhline(y=v_mean_accuracy_all, color='red', linestyle='--', label=f'Mean ({v_mean_accuracy_all:.2f}%)')


        ax.text(
            len(categories) / 2 - 0.5,
            85,
            count_annotations[i],
            fontsize=14, fontweight='bold', color='black', ha='center'
        )


        ax.legend(fontsize=14,bbox_to_anchor= (1,0.87))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#DDDDDD')
        ax.tick_params(bottom=False, left=False, labelsize=14)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color='#EEEEEE')
        ax.xaxis.grid(False)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, fontsize=12, fontweight='bold')
        ax.set_yticks([50, 60, 70, 80, 90, 100])
        ax.set_yticklabels([f"{tick}%" for tick in [50, 60, 70, 80, 90, 100]], fontsize=12, fontweight='bold')


    plt.subplots_adjust(left=0.1, right=0.9, top=0.85, bottom=0.15)
    plt.show()


def f_accur_confi_per_sub(dataframe):

    results_list = []

    for subject in dataframe['participant'].unique():

        df_subject = dataframe[dataframe['participant'] == subject]


        if df_subject.empty:
            print(f"No data for Subject {subject}. Skipping...")
            continue


        v_mean_accuracy = df_subject['corr_num'].mean() * 100
        print(f"Subject {subject} - Mean Accuracy (All Trials): {v_mean_accuracy:.2f}%")


        s_mean_accuracy_per_category = df_subject.groupby("Category")["corr_num"].mean() * 100
        print(f"Subject {subject} - Mean Accuracy per Category (All Trials):\n{s_mean_accuracy_per_category}")


        for category, accuracy in s_mean_accuracy_per_category.items():
            results_list.append({
                'subject_id': subject,
                'Category': category,
                'Mean Accuracy (%)': accuracy,
                'Overall Mean Accuracy (%)': v_mean_accuracy
            })


        cat_all = s_mean_accuracy_per_category.index
        accur_all = s_mean_accuracy_per_category.values
        plt.figure(figsize=(10, 6))
        plt.bar(cat_all, accur_all, color=[category_color_map.get(cat, "#333333") for cat in cat_all])
        plt.title(f'Subject {subject} - Mean Accuracy per Category (All Trials)', fontsize=14)
        plt.xlabel('Category', fontsize=14)
        plt.ylabel('Mean Accuracy (%)', fontsize=14)
        plt.ylim(0, 100)
        plt.axhline(y=v_mean_accuracy, color='r', linestyle='--', label=f'Overall Mean Accuracy ({v_mean_accuracy:.2f}%)')
        plt.xticks(rotation=0, fontsize=14)
        plt.yticks(fontsize=14)
        plt.grid(axis='y')
        plt.legend(fontsize=10)
        plt.show()


    df_results = pd.DataFrame(results_list)

    return df_results


def f_accur_confi_propor(df):
    hatch_patterns = ['', '//']


    pivot_table = pd.pivot_table(df, index=['Experiment', 'corr_num'], columns='confidence', aggfunc='size', fill_value=0)


    pivot_table_normalized = pivot_table.div(pivot_table.sum(axis=1), axis=0).reset_index()


    bar_values_list = []


    fig, ax = plt.subplots(figsize=(12, 6))
    bar_width = 0.15
    experiments = pivot_table_normalized['Experiment'].unique()
    confidences = ['low confidence', 'high confidence']
    accuracies = [0, 1]


    group_width = bar_width * 4 + 0.3


    for i, exp in enumerate(experiments):
        exp_position = i * (2 * group_width)

        for j, acc in enumerate(accuracies):
            for k, conf in enumerate(confidences):

                data_row = pivot_table_normalized.loc[
                    (pivot_table_normalized['Experiment'] == exp) & (pivot_table_normalized['corr_num'] == acc), conf]

                if not data_row.empty:
                    proportion = data_row.values[0]
                    total_count = pivot_table.loc[(exp, acc)].sum()
                    count = int(proportion * total_count)
                    ci_low, ci_high = proportion_confint(count=count, nobs=total_count, alpha=0.05, method='binom_test')


                    yerr = [[proportion - ci_low], [ci_high - proportion]]


                    if acc == 0:
                        position = exp_position + k * bar_width
                    else:
                        position = exp_position + 5 * bar_width + k * bar_width

                    hatch = hatch_patterns[k]
                    ax.bar(position, proportion, width=bar_width, color=experiment_colors_wm.get(exp, '#CCCCCC'), hatch=hatch,
                           edgecolor='black', yerr=yerr, capsize=5, label=f'{"Correct" if acc == 1 else "Incorrect"} {conf}' if i == j == k == 0 else "")


                    bar_values_list.append({
                        'Experiment': exp,
                        'Accuracy': 'Correct' if acc == 1 else 'Incorrect',
                        'Confidence': conf,
                        'Proportion': proportion,
                        'CI_Low': ci_low,
                        'CI_High': ci_high
                    })


    for item in bar_values_list:
        print(item)


    ax.set_ylabel('', fontsize=24, fontweight='bold')
    ax.set_title('', fontsize=24, fontweight='bold')


    exp_positions = [i * (2 * group_width) + group_width / 2 for i in range(len(experiments))]
    ax.set_xticks(exp_positions)
    ax.set_xticklabels(experiments, fontsize=24, fontweight='bold')
    ax.tick_params(axis='y', which='major', labelsize=22)
    ax.set_ylim(0, 0.8)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])


    for i, exp in enumerate(experiments):
        ax.text(i * (2 * group_width), 0.85, 'Incorrect', ha='center', va='bottom', fontsize=20, color='black')
        ax.text(i * (2 * group_width) + group_width, 0.85, 'Correct', ha='center', va='bottom', fontsize=20, color='black')


    legend_elements = [
        Patch(facecolor=experiment_colors_wm.get('2-properties', '#CCCCCC'), label='Low Confidence'),
        Patch(facecolor=experiment_colors_wm.get('2-properties', '#CCCCCC'), hatch='//', label='High Confidence')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=20, bbox_to_anchor=(0.30, 1.05))


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='gainsboro')
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.show()

    return bar_values_list


def f_accur_confi_propor_all_experiments(df):

    experiment_order = ['1-property', '2-properties', '3-properties', '4-properties']
    categories_per_experiment = {
        '1-property': ['orientation-up', 'orientation-down'],
        '2-properties': ['orientation', 'speed'],
        '3-properties': ['orientation', 'speed', 'density'],
        '4-properties': ['orientation', 'speed', 'density', 'dot_size']
    }

    confidences = ['low confidence', 'high confidence']
    accuracies = [0, 1]
    bar_width = 0.15
    group_width = bar_width * 4 + 0.3


    category_rename_map = {
        'orientation-up': 'ori_up',
        'orientation-down': 'ori_down',
        'orientation': 'ori',
        'speed': 'speed',
        'density': 'density',
        'dot_size': 'dot_size'
    }


    fig, axs = plt.subplots(
        nrows=4,
        ncols=1,
        figsize=(10, 24),
        gridspec_kw={'hspace': 0.5}
    )


    for exp_idx, exp in enumerate(experiment_order):

        df_exp = df[df['Experiment'] == exp].copy()


        if df_exp.empty:
            continue


        pivot_table = pd.pivot_table(
            df_exp,
            index=['Category', 'corr_num'],
            columns='confidence',
            aggfunc='size',
            fill_value=0
        )


        pivot_table_normalized = pivot_table.div(pivot_table.sum(axis=1), axis=0).reset_index()


        ax = axs[exp_idx]


        ax.set_axisbelow(True)


        categories = categories_per_experiment[exp]


        for i, cat in enumerate(categories):
            cat_position = i * (2 * group_width)

            for j, acc in enumerate(accuracies):
                for k, conf in enumerate(confidences):

                    data_row = pivot_table_normalized[
                        (pivot_table_normalized['Category'] == cat) &
                        (pivot_table_normalized['corr_num'] == acc)
                    ][conf]


                    if not data_row.empty:
                        proportion = data_row.values[0]


                        total_count = pivot_table.loc[(cat, acc)].sum()
                        count = int(proportion * total_count)
                        ci_low, ci_high = proportion_confint(count=count, nobs=total_count, alpha=0.05, method='binom_test')

                        yerr = [[proportion - ci_low], [ci_high - proportion]]

                        if acc == 0:
                            position = cat_position + k * bar_width
                        else:
                            position = cat_position + 5 * bar_width + k * bar_width

                        mapped_cat = category_rename_map.get(cat, cat.lower().replace(" ", "_"))

                        ax.bar(
                            position, proportion, width=bar_width,
                            color=category_color_map_all_var[mapped_cat],
                            edgecolor='black', hatch='//' if conf == 'high confidence' else '',
                            yerr=yerr, capsize=5
                        )


                        if k == 0:
                            label = 'Correct' if acc == 1 else 'Incorrect'
                            ax.text(
                                position + (2 * bar_width if acc == 1 else 0),
                                0.9, label,
                                ha='center', va='bottom', fontsize=10, color='black', fontweight='bold'
                            )


        ax.set_title(f"{exp} Accuracy and Confidence by Category", fontsize=14, fontweight='bold')
        ax.set_ylabel("Proportion", fontsize=12)
        ax.set_ylim(0.1, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1])
        ax.yaxis.grid(True, color='#EEEEEE', linestyle='-')
        ax.set_xticks([i * (2 * group_width) + group_width / 2 for i in range(len(categories))])
        ax.set_xticklabels(categories, fontsize=10, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#DDDDDD')
        ax.tick_params(bottom=False, left=False)
        ax.set_xlabel("")


    legend_elements = [
        Patch(facecolor=category_color_map_all_var['ori_up'], label='Ori Up'),
        Patch(facecolor=category_color_map_all_var['ori_down'], label='Ori Down'),
        Patch(facecolor=category_color_map_all_var['ori'], label='Orientation'),
        Patch(facecolor=category_color_map_all_var['speed'], label='Speed'),
        Patch(facecolor=category_color_map_all_var['density'], label='Density'),
        Patch(facecolor=category_color_map_all_var['dot_size'], label='Dot Size'),
        Patch(facecolor='white', hatch='//', edgecolor='black', label='High Confidence')
    ]
    fig.legend(
        handles=legend_elements,
        loc='upper right', fontsize=12, bbox_to_anchor=(1, 0.98)
    )

    plt.subplots_adjust(hspace=0.5)
    plt.show()


def f_accur_categ_by_experiment_correct_patterns(dataframe, experiment_order, title, bar_spacing=0.3):

    df_copy = dataframe.copy()


    df_copy['Experiment'] = pd.Categorical(df_copy['Experiment'], categories=experiment_order, ordered=True)


    df_copy['Category'] = df_copy['Category'].replace(category_rename_map)


    df_copy['Category'] = pd.Categorical(df_copy['Category'], categories=category_order_all_cat, ordered=True)


    df_copy.sort_values(by=['Experiment', 'Category'], inplace=True)


    mean_accuracy_per_exp_cat = df_copy.groupby(['Experiment', 'Category'])['corr_num'].agg(['mean', sem, 'count'])
    mean_accuracy_per_exp_cat['mean'] *= 100
    mean_accuracy_per_exp_cat['sem'] *= 100

    experiments = df_copy['Experiment'].unique()
    categories_by_experiment = df_copy.groupby('Experiment')['Category'].nunique()
    bar_width = 0.7


    category_hatch_patterns = {
        'ori_up': '//', 'ori_down': '\\\\', 'ori': 'x', 'speed': '--', 'density': '', 'dot_size': 'o'
    }


    experiment_colors = ['#a6cee3', '#1f78b4', '#08519c', '#08306b']


    experiment_means = {exp: df_copy[df_copy['Experiment'] == exp]['corr_num'].mean() * 100 for exp in experiments}


    fig, ax = plt.subplots(figsize=(12, 7))


    current_position = 0


    xtick_positions = []


    for i, experiment in enumerate(experiments):
        n_categories = categories_by_experiment[experiment]
        group_position_start = current_position

        for j, category in enumerate(df_copy[df_copy['Experiment'] == experiment]['Category'].unique()):
            mean = mean_accuracy_per_exp_cat.xs((experiment, category))['mean']
            error = mean_accuracy_per_exp_cat.xs((experiment, category))['sem']
            hatch_pattern = category_hatch_patterns[category]


            ax.bar(current_position, mean, yerr=error, width=bar_width, align='center',
                   color=experiment_colors[i], hatch=hatch_pattern,
                   label=category if i == 0 else '', capsize=5)

            current_position += bar_width + bar_spacing


        group_center = group_position_start + (n_categories * (bar_width + bar_spacing)) / 2 - bar_spacing
        xtick_positions.append(group_center)


        ax.hlines(y=experiment_means[experiment], xmin=group_center - (n_categories * (bar_width + bar_spacing)) / 2 + bar_width / 2,
                  xmax=group_center + (n_categories * (bar_width + bar_spacing)) / 2 - bar_width / 2,
                  color='r', linestyle='--', linewidth=2, zorder=3)


        current_position += bar_spacing * 2


    ax.set_xticks(xtick_positions)
    ax.set_xticklabels(experiments, fontsize=16, fontweight='bold')
    ax.set_ylabel('Mean Accuracy (%)', fontsize=18, fontweight='bold')
    ax.set_title(title, fontsize=28, fontweight='bold', pad=16)
    ax.set_ylim(50, 100)
    ax.tick_params(axis='y', which='major', labelsize=24)


    blue_background = '#1f78b4'
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=blue_background, hatch='//', label='ori_up'),
        plt.Rectangle((0, 0), 1, 1, facecolor=blue_background, hatch='\\\\', label='ori_down'),
        plt.Rectangle((0, 0), 1, 1, facecolor=blue_background, hatch='x', label='ori'),
        plt.Rectangle((0, 0), 1, 1, facecolor=blue_background, hatch='--', label='speed'),
        plt.Rectangle((0, 0), 1, 1, facecolor=blue_background, hatch='', label='density'),
        plt.Rectangle((0, 0), 1, 1, facecolor=blue_background, hatch='o', label='dot_size')
    ]
    ax.legend(handles=legend_handles, fontsize=16, title='')


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='#EEEEEE')
    ax.xaxis.grid(False)
    plt.tight_layout()
    plt.show()


df_final_data1 = df_manuscript_wm_trials.copy()


f_accur_confi_freq(df_final_data1)

f_accur_confi_freq_side_by_side(df_final_data1, experiment_order)


f_accur_confi_propor(df_final_data1)

f_accur_confi_propor_by_experiment(df_final_data1, experiment_order)


f_accur_categ(df_final_data1, 'Mean Accuracy as a function of trial Category - all data')

f_accur_categ_by_experiment(df_final_data1, "Mean Accuracy per Category by Experiment")


bar_values_accur_confi_propor = f_accur_confi_propor(df_final_data1)


bar_values_accur_confi_propor_by_cat = f_accur_confi_propor_all_experiments(df_final_data1)


f_accur_categ_by_experiment_correct_patterns(df_final_data1, experiment_order, 'Accuracy per Category by Experiment', bar_spacing=0.3)


# In[ ]:


metrics = ['d_prime', 'meta_d', 'M_difference', 'M_ratio', 'criterion_type_1']


def f_combine_and_plot_with_individual_error_bars(df):
    """
    Plot mean SDT metrics across experiments with individual error bars,
    and return a dataframe with the mean and SEM values for each metric.
    """

    mean_metrics_df = df.groupby('experiment')[metrics].mean().reset_index()
    sem_metrics_df = df.groupby('experiment')[metrics].sem().reset_index()


    melted_mean_df = pd.melt(mean_metrics_df, id_vars=['experiment'], value_vars=metrics,
                             var_name='Metric', value_name='Mean Value')
    melted_sem_df = pd.melt(sem_metrics_df, id_vars=['experiment'], value_vars=metrics,
                            var_name='Metric', value_name='SEM')


    melted_df = pd.merge(melted_mean_df, melted_sem_df, on=['experiment', 'Metric'])

    sns.set_style("white")


    fig, ax = plt.subplots(figsize=(14, 7))


    bar_width = 0.2


    for i, row in melted_df.iterrows():

        x_position = metrics.index(row['Metric']) + bar_width * (list(experiment_colors_wm.keys()).index(row['experiment']) - 1)


        plt.bar(x_position, row['Mean Value'], yerr=row['SEM'], capsize=5,
                width=bar_width, color=experiment_colors_wm.get(row['experiment'], '#333333'))


    plt.title('Mean SDT metrics across Experiments', fontsize=28, fontweight='bold')
    plt.xlabel('')
    plt.ylabel('Mean score (a.u.)', fontsize=24, fontweight='bold')
    plt.xticks(np.arange(len(metrics)), metrics, fontsize=24, fontweight='bold')
    plt.yticks(fontsize=24)
    plt.legend(experiment_colors_wm.keys(), fontsize=20)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='gainsboro')
    ax.xaxis.grid(False)
    ax.axhline(y=0, color='black', linewidth=1.5, alpha=0.7)
    plt.tight_layout()
    plt.show()


    return melted_df


df_metrics_per_experiment = f_combine_and_plot_with_individual_error_bars(df_combined_metad_RDK_CL_filtered)


def f_sdt_rates_by_experiment(df, title):


    category_hatches = ['', '//', '\\\\', 'xx']
    category_labels = ['Hits', 'False Alarms', 'Misses', 'Correct Rejections']


    stats_per_exp = df.groupby("experiment").agg({
        'Hits': ['mean', sem],
        'False Alarms': ['mean', sem],
        'Misses': ['mean', sem],
        'Correct Rejections': ['mean', sem]
    }).sort_index()

    categories = ['Hits', 'False Alarms', 'Misses', 'Correct Rejections']
    experiments = stats_per_exp.index.unique()

    n_experiments = len(experiments)
    n_categories = len(categories)
    bar_width = 0.2

    fig, ax = plt.subplots(figsize=(12, 8))


    for i, exp in enumerate(experiments):
        for j, cat in enumerate(categories):
            mean = stats_per_exp.loc[exp, (cat, 'mean')]
            error = stats_per_exp.loc[exp, (cat, 'sem')]
            position = i * n_categories * bar_width + j * bar_width


            ax.bar(position, mean, yerr=error, color=experiment_colors_wm[exp],
                   width=bar_width, capsize=5, label=f'{cat} ({exp})' if i == 0 else "",
                   hatch=category_hatches[j], edgecolor='black')


    ax.set_ylabel('Mean values', fontsize=22, fontweight='bold')
    ax.set_title(title, fontsize=28, fontweight='bold')


    ax.set_xticks(np.arange(n_experiments) * n_categories * bar_width + bar_width * (n_categories / 2 - 0.5))
    ax.set_xticklabels(experiments, fontsize=24, fontweight='bold')
    ax.tick_params(axis='y', which='major', labelsize=24)


    legend_elements = [Patch(facecolor='#1f78b4', edgecolor='black', label=category_labels[i], hatch=category_hatches[i]) for i in range(len(category_labels))]
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.2, 1.2), title='', fontsize=22)


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='gainsboro')
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.show()


f_sdt_rates_by_experiment(df_combined_metad_RDK_CL_filtered, "")


def f_correlation_plots_combined(df, metrics, title):
    sns.set(style="whitegrid")


    experiment_order = ['1-property', '2-properties', '3-properties', '4-properties']
    df['Experiment'] = pd.Categorical(df['experiment'], categories=experiment_order, ordered=True)


    experiment_colors = {
        '1-property': '#1f77b4',
        '2-properties': '#ff7f0e',
        '3-properties': '#2ca02c',
        '4-properties': '#9467bd'
    }


    metric_pairs = [(metrics[i], metrics[j]) for i in range(len(metrics)) for j in range(i+1, len(metrics))]

    for column1, column2 in metric_pairs:
        plt.figure(figsize=(10, 6))

        for exp in experiment_order:

            exp_df = df[df['Experiment'] == exp]
            if not exp_df.empty:
                corr_coef, p_value = pearsonr(exp_df[column1].dropna(), exp_df[column2].dropna())


                sns.scatterplot(
                    x=column1, y=column2, data=exp_df,
                    label=f'{exp} (r={corr_coef:.2f})',
                    color=experiment_colors_wm[exp]
                )


                sns.regplot(
                    x=column1, y=column2, data=exp_df,
                    scatter=False, truncate=False,
                    color=experiment_colors_wm[exp]
                )

        plt.title(f'Correlation between {column1} and {column2} - {title}', fontsize=20)
        plt.xlabel(column1, fontsize=16)
        plt.ylabel(column2, fontsize=16)
        plt.legend()
        plt.show()


metrics_corr = ['d_prime', 'meta_d', 'criterion_type_1']
f_correlation_plots_combined(df_combined_metad_RDK_CL_filtered, metrics_corr, 'All experiments')


# In[]:


# In[]:


experiment_styles_MRE = {
    '1-property': {'color': 'mediumspringgreen', 'label': '1-Property'},
    '2-properties': {'color': 'limegreen', 'label': '2-Properties'},
    '3-properties': {'color': 'green', 'label': '3-Properties'},
    '4-properties': {'color': 'darkgreen', 'label': '4-Properties'},
}


category_color_map_1property = {
    'orientation-up': 'lawngreen',
    'orientation-down': 'mediumseagreen',
}


def f_meantot_graph_combined_only_means(df, title):
    """
    Plot subject-level means of Mean Error Distance (MED) across 4 experiments with SEM.
    """

    subject_means = df.groupby(['participant_new', 'Experiment', 'angle_diff_rdk1_rdk2']).apply(
        lambda sub: sub['corrected_error_distance'].mean()
    ).reset_index(name='mean_error_distance')


    grouped = subject_means.groupby(['Experiment', 'angle_diff_rdk1_rdk2'])
    means_sems = grouped['mean_error_distance'].agg(['mean', sem]).reset_index()


    fig, ax = plt.subplots(figsize=(12, 6))


    for experiment in experiment_order:
        group = means_sems[means_sems['Experiment'] == experiment]
        style = experiment_styles_MRE.get(experiment, {'color': 'grey', 'label': experiment})
        ax.errorbar(
            group['angle_diff_rdk1_rdk2'], group['mean'], yerr=group['sem'],
            fmt='-o', color=style['color'], label=style['label']
        )


    yticks = [-5, 0, 5]
    for y in yticks:
        ax.axhline(y, color='lightgrey', linestyle='-', linewidth=0.5, alpha=0.7)


    ax.axhline(0, color='black', linewidth=1.5, alpha=0.7)
    ax.axvline(0, color='black', linewidth=1.5)
    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_yticks(yticks)
    ax.set_ylim(-8, 8)
    ax.set_xlim(-100, 100)
    ax.tick_params(axis='x', labelsize=24)
    ax.tick_params(axis='y', labelsize=24)
    ax.set_xlabel('Angular Separation (°)', fontsize=20, fontweight='bold')
    ax.set_ylabel('Mean Error Distance (°) & SEM', fontsize=20, fontweight='bold')
    ax.set_title(title, fontsize=28, fontweight='bold', pad=16)


    handles, labels = ax.get_legend_handles_labels()

    ax.legend(
        handles,
        [''] * len(handles),
        prop={'size': 20, 'weight': 'bold'},
        loc='upper left'
        )


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='gainsboro')
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.show()


f_meantot_graph_combined_only_means(df_MRE_data3, 'Mean error distance as a function of Angular difference across experiments')


def f_plot_error_distance_bins_by_angle(df, title, bin_width=5):
    """
    Plot binned distributions of corrected error distance for each angular separation
    and experiment. Useful for checking whether mean error distance is driven by outliers.
    """

    df_plot = df.copy()
    df_plot = df_plot.dropna(subset=[
        'corrected_error_distance',
        'Experiment',
        'angle_diff_rdk1_rdk2'
    ])


    bin_edges = np.arange(-45, 45 + bin_width, bin_width)

    df_plot['error_bin'] = pd.cut(
        df_plot['corrected_error_distance'],
        bins=bin_edges,
        include_lowest=True
    )


    bin_counts = (
        df_plot
        .groupby(['Experiment', 'angle_diff_rdk1_rdk2', 'error_bin'])
        .size()
        .reset_index(name='n_trials')
    )


    bin_counts['proportion'] = (
        bin_counts
        .groupby(['Experiment', 'angle_diff_rdk1_rdk2'])['n_trials']
        .transform(lambda x: x / x.sum())
    )


    bin_counts['bin_center'] = bin_counts['error_bin'].apply(
        lambda x: x.mid
    ).astype(float)

    angle_order = [-90, -60, -30, 30, 60, 90]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(18, 9),
        sharex=True,
        sharey=True
    )

    axes = axes.flatten()

    for ax, angle in zip(axes, angle_order):

        data_angle = bin_counts[
            bin_counts['angle_diff_rdk1_rdk2'] == angle
        ]

        for experiment in experiment_order:

            group = data_angle[data_angle['Experiment'] == experiment]

            style = experiment_styles_MRE.get(
                experiment,
                {'color': 'grey', 'label': experiment}
            )

            ax.plot(
                group['bin_center'],
                group['proportion'],
                marker='o',
                linewidth=2,
                color=style['color'],
                label=style['label']
            )

        ax.axvline(0, color='black', linewidth=1.2, alpha=0.7)
        ax.set_title(f'{angle}°', fontsize=18, fontweight='bold')
        ax.set_xlim(-25, 25)
        ax.set_ylim(bottom=0)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)

        ax.tick_params(bottom=False, left=False, labelsize=14)
        ax.yaxis.grid(True, color='gainsboro')
        ax.xaxis.grid(False)

    axes[0].legend(fontsize=12, loc='upper left')

    fig.supxlabel(
        'Corrected Error Distance Bin Center (°)',
        fontsize=20,
        fontweight='bold'
    )

    fig.supylabel(
        'Proportion of Trials',
        fontsize=20,
        fontweight='bold'
    )

    fig.suptitle(
        title,
        fontsize=26,
        fontweight='bold',
        y=1.02
    )

    plt.tight_layout()
    plt.show()

    return bin_counts


bin_counts_error_distance = f_plot_error_distance_bins_by_angle(
    df_MRE_data3,
    'Distribution of Error Distance by Angular Separation and Experiment',
    bin_width=5
)


def f_plot_error_distance_bins_with_mean_MED(
    df,
    title,
    bin_width=5,
    xlim=(-25, 25)
):
    """
    Plot binned distributions of corrected error distance for each
    angular separation and experiment, including vertical dashed
    lines showing the mean MED.
    """

    df_plot = df.copy()

    df_plot = df_plot.dropna(subset=[
        'corrected_error_distance',
        'Experiment',
        'angle_diff_rdk1_rdk2'
    ])


    bin_edges = np.arange(-45, 45 + bin_width, bin_width)

    df_plot['error_bin'] = pd.cut(
        df_plot['corrected_error_distance'],
        bins=bin_edges,
        include_lowest=True
    )


    bin_counts = (
        df_plot
        .groupby(['Experiment', 'angle_diff_rdk1_rdk2', 'error_bin'])
        .size()
        .reset_index(name='n_trials')
    )


    bin_counts['proportion'] = (
        bin_counts
        .groupby(['Experiment', 'angle_diff_rdk1_rdk2'])['n_trials']
        .transform(lambda x: x / x.sum())
    )


    bin_counts['bin_center'] = (
        bin_counts['error_bin']
        .apply(lambda x: x.mid)
        .astype(float)
    )


    mean_MED = (
        df_plot
        .groupby(['Experiment', 'angle_diff_rdk1_rdk2'])
        ['corrected_error_distance']
        .mean()
        .reset_index(name='mean_MED')
    )


    angle_order = [-90, -60, -30, 30, 60, 90]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 9),
        sharex=True,
        sharey=True
    )

    axes = axes.flatten()


    for ax, angle in zip(axes, angle_order):

        data_angle = bin_counts[
            bin_counts['angle_diff_rdk1_rdk2'] == angle
        ]

        mean_angle = mean_MED[
            mean_MED['angle_diff_rdk1_rdk2'] == angle
        ]

        for experiment in experiment_order:

            group = data_angle[
                data_angle['Experiment'] == experiment
            ]

            mean_group = mean_angle[
                mean_angle['Experiment'] == experiment
            ]

            style = experiment_styles_MRE.get(
                experiment,
                {'color': 'grey', 'label': experiment}
            )


            ax.plot(
                group['bin_center'],
                group['proportion'],
                marker='o',
                linewidth=2,
                color=style['color'],
                label=style['label']
            )


            if len(mean_group) > 0:

                mean_val = mean_group['mean_MED'].values[0]

                ax.axvline(
                    mean_val,
                    color=style['color'],
                    linestyle='--',
                    linewidth=2,
                    alpha=0.9
                )


        ax.axvline(
            0,
            color='black',
            linewidth=1.2,
            alpha=0.7
        )

        ax.set_title(
            f'{angle}°',
            fontsize=18,
            fontweight='bold'
        )

        ax.set_xlim(xlim)
        ax.set_ylim(0, 0.22)


        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)

        ax.tick_params(
            bottom=False,
            left=False,
            labelsize=14
        )

        ax.yaxis.grid(True, color='gainsboro')
        ax.xaxis.grid(False)


    axes[0].legend(fontsize=12, loc='upper left')


    fig.supxlabel(
        'Corrected Error Distance Bin Center (°)',
        fontsize=20,
        fontweight='bold'
    )

    fig.supylabel(
        'Proportion of Trials',
        fontsize=20,
        fontweight='bold'
    )

    fig.suptitle(
        title,
        fontsize=26,
        fontweight='bold',
        y=1.02
    )

    plt.tight_layout()
    plt.show()

    return bin_counts, mean_MED

bin_counts_MED, mean_MED = f_plot_error_distance_bins_with_mean_MED(
    df_MRE_data3,
    'Distribution of Error Distance with Mean MED',
    bin_width=5,
    xlim=(-25, 25)
)


def f_plot_error_distance_CDF(
    df,
    title,
    xlim=(-25, 25)
):
    """
    Plot cumulative distributions (CDFs) of corrected error distance
    for each angular separation and experiment.
    """

    df_plot = df.copy()

    df_plot = df_plot.dropna(subset=[
        'corrected_error_distance',
        'Experiment',
        'angle_diff_rdk1_rdk2'
    ])

    angle_order = [-90, -60, -30, 30, 60, 90]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 9),
        sharex=True,
        sharey=True
    )

    axes = axes.flatten()

    for ax, angle in zip(axes, angle_order):

        data_angle = df_plot[
            df_plot['angle_diff_rdk1_rdk2'] == angle
        ]

        for experiment in experiment_order:

            group = data_angle[
                data_angle['Experiment'] == experiment
            ]

            style = experiment_styles_MRE.get(
                experiment,
                {'color': 'grey', 'label': experiment}
            )


            values = np.sort(group['corrected_error_distance'].values)


            cumulative = np.arange(1, len(values) + 1) / len(values)


            ax.plot(
                values,
                cumulative,
                linewidth=2.5,
                color=style['color'],
                label=style['label']
            )


            median_val = np.median(values)

            ax.axvline(
                median_val,
                color=style['color'],
                linestyle='--',
                alpha=0.8
            )


        ax.axvline(
            0,
            color='black',
            linewidth=1.2,
            alpha=0.7
        )

        ax.set_title(
            f'{angle}°',
            fontsize=18,
            fontweight='bold'
        )

        ax.set_xlim(xlim)
        ax.set_ylim(0, 1)


        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)

        ax.tick_params(
            bottom=False,
            left=False,
            labelsize=20
        )

        ax.yaxis.grid(True, color='gainsboro')
        ax.xaxis.grid(False)


    handles, _ = axes[0].get_legend_handles_labels()

    axes[0].legend(
        handles,
        ['','','',''],
        fontsize=12,
        loc='upper left',
        frameon=False,
        handlelength=3
    )
    fig.supxlabel(
        'Corrected Error Distance (°)',
        fontsize=20,
        fontweight='bold'
    )

    fig.supylabel(
        'Cumulative Proportion of Trials',
        fontsize=20,
        fontweight='bold',
        x=-0.005)

    fig.suptitle(
        title,
        fontsize=26,
        fontweight='bold',
        y=1.02
    )

    plt.tight_layout()
    plt.show()

f_plot_error_distance_CDF(
    df_MRE_data3,
    'Cumulative Distributions of Error Distance',
    xlim=(-25, 25)
)


def f_plot_error_distance_CDF_subjects(
    df,
    absolute_angle=30,
    title=None,
    xlim=(-25, 25),
    participant_col="participant_new",
    experiment_col="Experiment",
    angle_col="angle_diff_rdk1_rdk2",
    error_col="corrected_error_distance",
    mean_color="forestgreen"
):
    """
    Plot subject-level cumulative distributions of sign-corrected
    error distance for a selected absolute angular separation.

    Positive values always correspond to the Motion Repulsion direction.
    Negative values correspond to the Motion Attraction direction.

    Positive and negative angular separations are therefore collapsed:
        +/-30 -> 30
        +/-60 -> 60
        +/-90 -> 90

    Each cognitive-load condition is shown in a separate 2 x 2 panel.

    Light grey = individual participant CDFs
    Green      = mean participant-level CDF

    The mean CDF is calculated by evaluating every participant's CDF
    on the same x-grid and averaging the cumulative probabilities.
    Thus, each participant contributes equally to the group trace.

    Returns:
        trial_data
        mean_cdf
    """


    df_plot = df.copy()

    df_plot = df_plot.dropna(
        subset=[
            participant_col,
            experiment_col,
            angle_col,
            error_col
        ]
    ).copy()


    df_plot["signed_repulsion"] = (
        np.sign(
            df_plot[angle_col]
            .astype(float)
        )
        * df_plot[error_col]
    )


    df_plot["absolute_angle"] = (
        df_plot[angle_col]
        .astype(float)
        .abs()
    )


    df_plot = (
        df_plot[
            df_plot["absolute_angle"]
            == float(absolute_angle)
        ]
        .copy()
    )


    experiment_order_plot = [
        "1-property",
        "2-properties",
        "3-properties",
        "4-properties"
    ]


    x_grid = np.linspace(
        xlim[0],
        xlim[1],
        500
    )


    mean_cdf_rows = []


    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
        sharex=True,
        sharey=True
    )

    axes = axes.flatten()


    for ax, experiment in zip(
        axes,
        experiment_order_plot
    ):

        df_exp = (
            df_plot[
                df_plot[experiment_col]
                == experiment
            ]
            .copy()
        )


        participant_cdfs = []


        for participant, df_sub in df_exp.groupby(
            participant_col,
            observed=True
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


            values = np.sort(values)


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
                linewidth=1.3,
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


        if len(participant_cdfs) > 0:

            participant_cdfs = np.vstack(
                participant_cdfs
            )

            mean_cdf = (
                participant_cdfs
                .mean(axis=0)
            )


            ax.plot(
                x_grid,
                mean_cdf,
                color=mean_color,
                linewidth=3.5,
                label="Mean CDF",
                zorder=4
            )


            for x_value, cumulative_value in zip(
                x_grid,
                mean_cdf
            ):

                mean_cdf_rows.append(
                    {
                        "Experiment": experiment,
                        "absolute_angle": absolute_angle,
                        "signed_error": x_value,
                        "mean_cumulative": cumulative_value
                    }
                )


        ax.axvline(
            0,
            color="black",
            linewidth=1.3,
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


        ax.set_title(
            experiment,
            fontsize=20,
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
            axis="x",
            labelsize=16
        )

        ax.tick_params(
            axis="y",
            labelsize=16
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


        ax.set_axisbelow(True)

        ax.yaxis.grid(
            True,
            color="gainsboro",
            alpha=0.6
        )

        ax.xaxis.grid(
            False
        )


    fig.supxlabel(
        "Signed Error Distance (°)",
        fontsize=20,
        fontweight="bold"
    )


    fig.supylabel(
        "Cumulative Proportion of Trials",
        fontsize=20,
        fontweight="bold"
    )


    handles, labels = (
        axes[0]
        .get_legend_handles_labels()
    )


    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        frameon=False,
        prop={
            "size": 15,
            "weight": "bold"
        }
    )


    if title is None:

        title = (
            f"Cumulative Distributions of Signed Error Distance "
            f"at {absolute_angle}°"
        )


    fig.suptitle(
        title,
        fontsize=26,
        fontweight="bold",
        y=0.99
    )


    plt.tight_layout(
        rect=[
            0.03,
            0.03,
            1,
            0.91
        ]
    )

    plt.show()


    mean_cdf_df = pd.DataFrame(
        mean_cdf_rows
    )


    return {
        "trial_data": df_plot,
        "mean_cdf": mean_cdf_df
    }


cdf_30_results = (
    f_plot_error_distance_CDF_subjects(
        df_MRE_data3,
        absolute_angle=30,
        title=(
            "Cumulative Distributions of Signed Error Distance at 30°"
        ),
        xlim=(-25, 25)
    )
)

cdf_60_results = (
    f_plot_error_distance_CDF_subjects(
        df_MRE_data3,
        absolute_angle=60,
        title=(
            "Cumulative Distributions of Signed Error Distance at 60°"
        ),
        xlim=(-25, 25)
    )
)


cdf_90_results = (
    f_plot_error_distance_CDF_subjects(
        df_MRE_data3,
        absolute_angle=90,
        title=(
            "Cumulative Distributions of Signed Error Distance at 90°"
        ),
        xlim=(-25, 25)
    )
)


def f_sdtot_graph_combined_only_means(df, title):
    """
    Plot subject-level standard deviation of corrected error distance
    across experiments and angular separations, with SEM across subjects.
    """


    subject_sds = (
        df.groupby(['participant_new', 'Experiment', 'angle_diff_rdk1_rdk2'])
          ['corrected_error_distance']
          .std()
          .reset_index(name='sd_error_distance')
    )


    subject_sds = subject_sds.dropna(subset=['sd_error_distance'])


    grouped = subject_sds.groupby(['Experiment', 'angle_diff_rdk1_rdk2'])

    means_sems = (
        grouped['sd_error_distance']
        .agg(mean='mean', sem=sem)
        .reset_index()
    )


    fig, ax = plt.subplots(figsize=(12, 6))

    for experiment in experiment_order:
        group = means_sems[means_sems['Experiment'] == experiment]

        style = experiment_styles_MRE.get(
            experiment,
            {'color': 'grey', 'label': experiment}
        )

        ax.errorbar(
            group['angle_diff_rdk1_rdk2'],
            group['mean'],
            yerr=group['sem'],
            fmt='-o',
            color=style['color'],
            label=style['label']
        )


    yticks = [0, 5, 10, 15, 20]

    for y in yticks:
        ax.axhline(
            y,
            color='lightgrey',
            linestyle='-',
            linewidth=0.5,
            alpha=0.7
        )

    ax.axvline(0, color='black', linewidth=1.5)


    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_yticks(yticks)
    ax.set_ylim(0, 20)
    ax.set_xlim(-100, 100)

    ax.tick_params(axis='x', labelsize=24)
    ax.tick_params(axis='y', labelsize=24)

    ax.set_xlabel('Angular Separation (°)', fontsize=20, fontweight='bold')
    ax.set_ylabel('SD of Error Distance (°) ± SEM', fontsize=20, fontweight='bold')
    ax.set_title(title, fontsize=28, fontweight='bold', pad=16)


    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        labels,
        prop={'size': 15, 'weight': 'bold'},
        loc='lower left'
    )


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')

    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='gainsboro')
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.show()


f_sdtot_graph_combined_only_means(
    df_MRE_data3,
    'Variability in error distance as a function of angular difference across experiments'
)


def f_sdtot_graph_repulsion_attraction_panels(
    df,
    title="Response precision for repulsion and attraction trials",
    participant_col="participant_new",
    experiment_col="Experiment",
    angle_col="angle_diff_rdk1_rdk2",
    error_col="corrected_error_distance",
    ylim=(0, 20)
):
    """
    Plot response variability separately for Motion Repulsion and
    Motion Attraction trials across the four cognitive-load conditions,
    together with the overall response variability.

    Precision is quantified as within-participant SD.

    Sign correction:
        positive values = Repulsion direction
        negative values = Attraction direction

    Lower SD = greater response precision.
    Higher SD = lower response precision.

    One total trial count is displayed for each Repulsion and
    Attraction trace within each experiment.

    The overall SD is calculated directly from all trials.
    It is NOT the weighted mean of the Repulsion and Attraction SDs.

    Returns:
        trial_data
        subject_sds
        summary
        trial_counts
        subject_overall_sds
        overall_summary
    """


    df_plot = df.copy()

    df_plot = df_plot.dropna(
        subset=[
            participant_col,
            experiment_col,
            angle_col,
            error_col
        ]
    ).copy()


    df_plot["signed_repulsion"] = (
        np.sign(
            df_plot[angle_col]
            .astype(float)
        )
        * df_plot[error_col]
    )


    df_plot["effect"] = np.select(
        [
            df_plot["signed_repulsion"] > 0,
            df_plot["signed_repulsion"] < 0
        ],
        [
            "Motion repulsion",
            "Motion attraction"
        ],
        default=np.nan
    )


    df_effect = (
        df_plot
        .dropna(
            subset=["effect"]
        )
        .copy()
    )


    trial_counts = (
        df_effect
        .groupby(
            [
                experiment_col,
                "effect"
            ],
            observed=True
        )
        .size()
        .reset_index(
            name="n_trials_total"
        )
    )


    subject_sds = (
        df_effect
        .groupby(
            [
                participant_col,
                experiment_col,
                angle_col,
                "effect"
            ],
            observed=True
        )
        .agg(
            sd_error_distance=(
                "signed_repulsion",
                "std"
            ),
            n_trials=(
                "signed_repulsion",
                "size"
            )
        )
        .reset_index()
    )


    subject_sds = (
        subject_sds
        .dropna(
            subset=["sd_error_distance"]
        )
        .copy()
    )


    means_sems = (
        subject_sds
        .groupby(
            [
                experiment_col,
                angle_col,
                "effect"
            ],
            observed=True
        )["sd_error_distance"]
        .agg(
            mean="mean",
            sem=sem,
            subject_count="count"
        )
        .reset_index()
    )


    subject_overall_sds = (
        df_plot
        .groupby(
            [
                participant_col,
                experiment_col,
                angle_col
            ],
            observed=True
        )["signed_repulsion"]
        .std()
        .reset_index(
            name="sd_error_distance"
        )
    )


    subject_overall_sds = (
        subject_overall_sds
        .dropna(
            subset=["sd_error_distance"]
        )
        .copy()
    )


    overall_sds_summary = (
        subject_overall_sds
        .groupby(
            [
                experiment_col,
                angle_col
            ],
            observed=True
        )["sd_error_distance"]
        .agg(
            mean="mean",
            sem=sem,
            subject_count="count"
        )
        .reset_index()
    )


    experiment_order_plot = [
        "1-property",
        "2-properties",
        "3-properties",
        "4-properties"
    ]


    effect_styles = {

        "Motion repulsion": {
            "color": "royalblue",
            "label": "Repulsion"
        },

        "Motion attraction": {
            "color": "chocolate",
            "label": "Attraction"
        }
    }


    effect_order = [
        "Motion repulsion",
        "Motion attraction"
    ]


    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
        sharex=True,
        sharey=True
    )

    axes = axes.flatten()


    for ax, experiment in zip(
        axes,
        experiment_order_plot
    ):

        df_exp = means_sems[
            means_sems[
                experiment_col
            ] == experiment
        ]


        for effect in effect_order:

            group = (
                df_exp[
                    df_exp[
                        "effect"
                    ] == effect
                ]
                .sort_values(
                    angle_col
                )
            )


            if group.empty:
                continue


            style = effect_styles[
                effect
            ]


            ax.errorbar(
                group[angle_col],
                group["mean"],
                yerr=group["sem"],
                fmt="-o",
                color=style["color"],
                label=style["label"],
                linewidth=2.5,
                markersize=7,
                capsize=5,
                zorder=3
            )


            n_row = trial_counts[
                (trial_counts[experiment_col] == experiment)
                &
                (trial_counts["effect"] == effect)
            ]

            if not n_row.empty:

                n_total = int(
                    n_row[
                        "n_trials_total"
                    ].iloc[0]
                )


                anchor = group[
                    group[angle_col] == 60
                ]

                if not anchor.empty:

                    y_anchor = (
                        anchor["mean"]
                        .iloc[0]
                    )


                    if effect == "Motion repulsion":
                        y_text = y_anchor + 0.7
                        va = "bottom"

                    else:
                        y_text = y_anchor - 0.7
                        va = "top"


                    ax.text(
                        63,
                        y_text,
                        f"n={n_total}",
                        color=style["color"],
                        fontsize=11,
                        fontweight="bold",
                        ha="left",
                        va=va,
                        zorder=5
                    )


        overall_group = (
            overall_sds_summary[
                overall_sds_summary[
                    experiment_col
                ] == experiment
            ]
            .sort_values(
                angle_col
            )
        )


        ax.errorbar(
            overall_group[angle_col],
            overall_group["mean"],
            yerr=overall_group["sem"],
            fmt="--o",
            color="forestgreen",
            label="Overall",
            linewidth=2.3,
            markersize=6,
            capsize=4,
            zorder=4
        )


        ax.axvline(
            0,
            color="black",
            linewidth=1.2,
            alpha=0.7
        )


        ax.set_xticks(
            [
                -90,
                -60,
                -30,
                0,
                30,
                60,
                90
            ]
        )


        ax.set_xlim(
            -100,
            100
        )


        ax.set_ylim(
            ylim
        )


        ax.set_yticks(
            [
                0,
                5,
                10,
                15,
                20
            ]
        )


        ax.set_title(
            experiment,
            fontsize=20,
            fontweight="bold"
        )


        ax.tick_params(
            axis="x",
            labelsize=16
        )


        ax.tick_params(
            axis="y",
            labelsize=16
        )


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

        ax.xaxis.grid(
            False
        )


    fig.supxlabel(
        "Angular Separation (°)",
        fontsize=20,
        fontweight="bold"
    )


    fig.supylabel(
        "SD of Signed Error Distance (°) ± SEM",
        fontsize=20,
        fontweight="bold"
    )


    handles, labels = (
        axes[0]
        .get_legend_handles_labels()
    )


    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
        frameon=False,
        prop={
            "size": 15,
            "weight": "bold"
        }
    )


    fig.suptitle(
        title,
        fontsize=26,
        fontweight="bold",
        y=0.99
    )


    plt.tight_layout(
        rect=[
            0.03,
            0.03,
            1,
            0.91
        ]
    )


    plt.show()


    return {
        "trial_data": df_plot,
        "subject_sds": subject_sds,
        "summary": means_sems,
        "trial_counts": trial_counts,
        "subject_overall_sds": subject_overall_sds,
        "overall_summary": overall_sds_summary
    }


precision_effect_results = (
    f_sdtot_graph_repulsion_attraction_panels(
        df_MRE_data3,
        title=(
            "Response precision for repulsion and attraction trials "
            "across cognitive load conditions"
        )
    )
)

print(
    precision_effect_results[
        "summary"
    ]
    .round(3)
)

print(
    precision_effect_results[
        "subject_sds"
    ][
        [
            "Experiment",
            "angle_diff_rdk1_rdk2",
            "effect",
            "n_trials"
        ]
    ]
    .groupby(
        [
            "Experiment",
            "angle_diff_rdk1_rdk2",
            "effect"
        ],
        observed=True
    )["n_trials"]
    .agg(
        mean="mean",
        min="min",
        max="max"
    )
    .round(2)
)


def f_meantot_graph_combined(df, title, experiment_styles):
    """
    Plot and dataframes of subject-level means of Mean Error Distance (MED) across 4
    experiments with SEM.
    """

    experiment_order = ['1-property', '2-properties', '3-properties', '4-properties']


    subject_means = df.groupby(['participant_new', 'Experiment', 'angle_diff_rdk1_rdk2']).apply(
        lambda sub: sub['corrected_error_distance'].mean()
    ).reset_index(name='mean_error_distance')


    grouped = subject_means.groupby(['Experiment', 'angle_diff_rdk1_rdk2'])
    means_sems = grouped['mean_error_distance'].agg(['mean', sem]).reset_index()


    fig, ax = plt.subplots(figsize=(12, 6))


    jitter_width = 3
    experiment_jitter_offsets = [-7, -3.5, 3.5, 7]
    for i, experiment in enumerate(experiment_order):
        exp_subject_means = subject_means[subject_means['Experiment'] == experiment]
        style = experiment_styles.get(experiment, {'color': 'grey', 'label': experiment})


        jitter = experiment_jitter_offsets[i] + (np.random.rand(len(exp_subject_means)) - 0.5) * jitter_width

        ax.scatter(
            exp_subject_means['angle_diff_rdk1_rdk2'] + jitter,
            exp_subject_means['mean_error_distance'],
            color=style['color'], alpha=0.25, s=25, label=None
        )


    for i, experiment in enumerate(experiment_order):
        group = means_sems[means_sems['Experiment'] == experiment]
        style = experiment_styles.get(experiment, {'color': 'grey', 'label': experiment})


        mean_positions = group['angle_diff_rdk1_rdk2'] + experiment_jitter_offsets[i]
        ax.errorbar(
            mean_positions, group['mean'], yerr=group['sem'],
            fmt='-o', color=style['color'], label=style['label'], capsize=7, linewidth=3, markersize=12
        )


    yticks = [-10, -5, 0, 5, 10]
    for y in yticks:
        ax.axhline(y, color='lightgrey', linestyle='-', linewidth=0.5, alpha=0.7)


    ax.axhline(0, color='black', linewidth=1.5, alpha=0.7)
    ax.set_xticks([-90, -60, -30, 30, 60, 90])
    ax.set_yticks(yticks)
    ax.set_ylim(-10, 10)
    ax.set_xlim(-110, 110)
    ax.tick_params(axis='x', labelsize=24)
    ax.tick_params(axis='y', labelsize=24)
    ax.set_xlabel('Angular Separation (°)', fontsize=20, fontweight='bold')
    ax.set_ylabel('Mean Error Distance (°) & SEM', fontsize=20, fontweight='bold')
    ax.set_title(title, fontsize=28, fontweight='bold', pad=16)


    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, prop={'size': 20, 'weight': 'bold'}, loc='upper right', bbox_to_anchor=(1.33, 1.05))


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='gainsboro')
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.show()


    return subject_means, means_sems


subject_means_MRE, experiment_means_MRE = f_meantot_graph_combined(
    df_MRE_data3, '', experiment_styles_MRE
)


def f_meantot_graph_repulsion_attraction_panels(
    df,
    title="Mean signed error for repulsion and attraction trials",
    participant_col="participant_new",
    experiment_col="Experiment",
    angle_col="angle_diff_rdk1_rdk2",
    error_col="corrected_error_distance",
    ylim=(-15, 15)
):
    """
    Plot mean signed error distance separately for Motion Repulsion
    and Motion Attraction trials across the four cognitive-load
    conditions, together with the overall signed MRE.

    Sign correction:
        positive values = displacement in the Repulsion direction
        negative values = displacement in the Attraction direction

    One total trial count is displayed for each Repulsion and
    Attraction trace within each experiment.

    The overall MRE is calculated directly from all trials and therefore
    preserves the observed Repulsion/Attraction trial proportions.

    Returns:
        trial_data
        subject_means
        summary
        trial_counts
        subject_overall_means
        overall_summary
    """


    df_plot = df.copy()

    df_plot = df_plot.dropna(
        subset=[
            participant_col,
            experiment_col,
            angle_col,
            error_col
        ]
    ).copy()


    df_plot["signed_repulsion"] = (
        np.sign(
            df_plot[angle_col]
            .astype(float)
        )
        * df_plot[error_col]
    )


    df_plot["effect"] = np.select(
        [
            df_plot["signed_repulsion"] > 0,
            df_plot["signed_repulsion"] < 0
        ],
        [
            "Motion repulsion",
            "Motion attraction"
        ],
        default=np.nan
    )


    df_effect = (
        df_plot
        .dropna(
            subset=["effect"]
        )
        .copy()
    )


    trial_counts = (
        df_effect
        .groupby(
            [
                experiment_col,
                "effect"
            ],
            observed=True
        )
        .size()
        .reset_index(
            name="n_trials_total"
        )
    )


    subject_means = (
        df_effect
        .groupby(
            [
                participant_col,
                experiment_col,
                angle_col,
                "effect"
            ],
            observed=True
        )
        .agg(
            mean_signed_error=(
                "signed_repulsion",
                "mean"
            ),
            n_trials=(
                "signed_repulsion",
                "size"
            )
        )
        .reset_index()
    )


    means_sems = (
        subject_means
        .groupby(
            [
                experiment_col,
                angle_col,
                "effect"
            ],
            observed=True
        )["mean_signed_error"]
        .agg(
            mean="mean",
            sem=sem,
            subject_count="count"
        )
        .reset_index()
    )


    subject_overall_means = (
        df_plot
        .groupby(
            [
                participant_col,
                experiment_col,
                angle_col
            ],
            observed=True
        )["signed_repulsion"]
        .mean()
        .reset_index(
            name="mean_signed_error"
        )
    )


    overall_means_sems = (
        subject_overall_means
        .groupby(
            [
                experiment_col,
                angle_col
            ],
            observed=True
        )["mean_signed_error"]
        .agg(
            mean="mean",
            sem=sem,
            subject_count="count"
        )
        .reset_index()
    )


    experiment_order_plot = [
        "1-property",
        "2-properties",
        "3-properties",
        "4-properties"
    ]


    effect_styles = {

        "Motion repulsion": {
            "color": "royalblue",
            "label": "Repulsion"
        },

        "Motion attraction": {
            "color": "chocolate",
            "label": "Attraction"
        }
    }


    effect_order = [
        "Motion repulsion",
        "Motion attraction"
    ]


    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
        sharex=True,
        sharey=True
    )

    axes = axes.flatten()


    for ax, experiment in zip(
        axes,
        experiment_order_plot
    ):

        df_exp = means_sems[
            means_sems[
                experiment_col
            ] == experiment
        ]


        for effect in effect_order:

            group = (
                df_exp[
                    df_exp[
                        "effect"
                    ] == effect
                ]
                .sort_values(
                    angle_col
                )
            )


            if group.empty:
                continue


            style = effect_styles[
                effect
            ]


            ax.errorbar(
                group[angle_col],
                group["mean"],
                yerr=group["sem"],
                fmt="-o",
                color=style["color"],
                label=style["label"],
                linewidth=2.5,
                markersize=7,
                capsize=5,
                zorder=3
            )


            n_row = trial_counts[
                (trial_counts[experiment_col] == experiment)
                &
                (trial_counts["effect"] == effect)
            ]


            if not n_row.empty:

                n_total = int(
                    n_row[
                        "n_trials_total"
                    ].iloc[0]
                )


                anchor = group[
                    group[angle_col] == 60
                ]


                if not anchor.empty:

                    y_anchor = (
                        anchor[
                            "mean"
                        ].iloc[0]
                    )


                    if effect == "Motion repulsion":

                        y_text = (
                            y_anchor
                            + 0.8
                        )

                        va = "bottom"

                    else:

                        y_text = (
                            y_anchor
                            - 0.8
                        )

                        va = "top"


                    ax.text(
                        63,
                        y_text,
                        f"n={n_total}",
                        color=style["color"],
                        fontsize=11,
                        fontweight="bold",
                        ha="left",
                        va=va,
                        zorder=5
                    )


        overall_group = (
            overall_means_sems[
                overall_means_sems[
                    experiment_col
                ] == experiment
            ]
            .sort_values(
                angle_col
            )
        )


        ax.errorbar(
            overall_group[angle_col],
            overall_group["mean"],
            yerr=overall_group["sem"],
            fmt="--o",
            color="forestgreen",
            label="Overall MRE",
            linewidth=2.3,
            markersize=6,
            capsize=4,
            zorder=4
        )


        ax.axhline(
            0,
            color="black",
            linewidth=1.5,
            alpha=0.7
        )


        ax.axvline(
            0,
            color="black",
            linewidth=1.2,
            alpha=0.7
        )


        ax.set_xticks(
            [
                -90,
                -60,
                -30,
                0,
                30,
                60,
                90
            ]
        )


        ax.set_xlim(
            -100,
            100
        )


        ax.set_ylim(
            ylim
        )


        ax.set_yticks(
            [
                -15,
                -10,
                -5,
                0,
                5,
                10,
                15
            ]
        )


        ax.set_title(
            experiment,
            fontsize=20,
            fontweight="bold"
        )


        ax.tick_params(
            axis="x",
            labelsize=16
        )


        ax.tick_params(
            axis="y",
            labelsize=16
        )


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

        ax.xaxis.grid(
            False
        )


    fig.supxlabel(
        "Angular Separation (°)",
        fontsize=20,
        fontweight="bold"
    )


    fig.supylabel(
        "Mean Signed Error Distance (°) ± SEM",
        fontsize=20,
        fontweight="bold"
    )


    handles, labels = (
        axes[0]
        .get_legend_handles_labels()
    )


    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
        frameon=False,
        prop={
            "size": 15,
            "weight": "bold"
        }
    )


    fig.suptitle(
        title,
        fontsize=26,
        fontweight="bold",
        y=0.99
    )


    plt.tight_layout(
        rect=[
            0.03,
            0.03,
            1,
            0.91
        ]
    )


    plt.show()


    return {
        "trial_data": df_plot,
        "subject_means": subject_means,
        "summary": means_sems,
        "trial_counts": trial_counts,
        "subject_overall_means": subject_overall_means,
        "overall_summary": overall_means_sems
    }

mre_effect_results = (
    f_meantot_graph_repulsion_attraction_panels(
        df_MRE_data3,
        title=(
            "Mean signed error for repulsion and attraction trials "
            "across cognitive load conditions"
        )
    )
)


def f_meantot_abs_graph_combined(df, title, experiment_styles):
    """
    Mean Absolute Error Distance (MAED)across 4 experiments with SEM and subjects mean distribution.
    """

    experiment_order = ['1-property', '2-properties', '3-properties', '4-properties']


    subject_means = df.groupby(['participant_new', 'Experiment', 'angle_diff_rdk1_rdk2']).apply(
        lambda sub: sub['corrected_error_distance'].mean()
    ).reset_index(name='mean_error_distance')
    subject_means['abs_mean_error_distance'] = subject_means['mean_error_distance'].abs()
    subject_means['abs_angle_diff'] = subject_means['angle_diff_rdk1_rdk2'].abs()


    grouped = subject_means.groupby(['Experiment', 'abs_angle_diff'])
    means_sems = grouped['abs_mean_error_distance'].agg(['mean', sem]).reset_index()


    fig, ax = plt.subplots(figsize=(12, 6))


    jitter_width = 3
    experiment_jitter_offsets = [-7, -3.5, 3.5, 7]
    for i, experiment in enumerate(experiment_order):
        exp_subject_means = subject_means[subject_means['Experiment'] == experiment]
        style = experiment_styles.get(experiment, {'color': 'grey', 'label': experiment})


        jitter = experiment_jitter_offsets[i] + (np.random.rand(len(exp_subject_means)) - 0.5) * jitter_width

        ax.scatter(
            exp_subject_means['abs_angle_diff'] + jitter,
            exp_subject_means['abs_mean_error_distance'],
            color=style['color'], alpha=0.25, s=25, label=None
        )


    for i, experiment in enumerate(experiment_order):
        group = means_sems[means_sems['Experiment'] == experiment]
        style = experiment_styles.get(experiment, {'color': 'grey', 'label': experiment})


        mean_positions = group['abs_angle_diff'] + experiment_jitter_offsets[i]
        ax.errorbar(
            mean_positions, group['mean'], yerr=group['sem'],
            fmt='-o', color=style['color'], label=style['label'], capsize=7, linewidth=3, markersize=12
        )


    yticks = [0, 2, 4, 6, 8, 10]
    for y in yticks:
        ax.axhline(y, color='lightgrey', linestyle='-', linewidth=0.5, alpha=0.7)


    ax.axhline(0, color='black', linewidth=1.5, alpha=0.7)
    ax.set_xticks([30, 60, 90])
    ax.set_yticks(yticks)
    ax.set_ylim(0, 11)
    ax.set_xlim(15, 115)
    ax.tick_params(axis='x', labelsize=24)
    ax.tick_params(axis='y', labelsize=24)
    ax.set_xlabel('Absolute Angular Separation (°)', fontsize=20, fontweight='bold')
    ax.set_ylabel('Absolute Mean Error Distance (°) & SEM', fontsize=20, fontweight='bold')
    ax.set_title(title, fontsize=28, fontweight='bold', pad=16)


    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, prop={'size': 20, 'weight': 'bold'}, loc='upper right', bbox_to_anchor=(1.1, 1))


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='gainsboro')
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.show()


    return subject_means, means_sems


subject_abs_means_MRE, experiment_abs_means_MRE = f_meantot_abs_graph_combined(df_MRE_data3, 'Absolute Angular Separation Across Experiments', experiment_styles_MRE)


def f_mre_split_1property(df, title):
    """
    Process data and plot subject-level means of MRE for 1-property experiment split by categories
    and other experiments.
    """

    experiment_styles = {
        '2-properties': {'color': 'limegreen', 'label': '2-Properties'},
        '3-properties': {'color': 'green', 'label': '3-Properties'},
        '4-properties': {'color': 'darkgreen', 'label': '4-Properties'},
    }


    experiment_order = ['1-property', '2-properties', '3-properties', '4-properties']


    df_1property = df[df['Experiment'] == '1-property']
    df_1property['error_distance'] = df_1property['selected_angle'] - df_1property['ori_rdk2_corr']
    df_1property['effect'] = df_1property.apply(
        lambda row: 'Motion repulsion' if np.sign(row['angle_diff_rdk1_rdk2']) == np.sign(row['error_distance']) else 'Motion attraction',
        axis=1
    )


    subject_means_1property = df_1property.groupby(['participant_new', 'Category', 'angle_diff_rdk1_rdk2']).apply(
        lambda sub: sub['corrected_error_distance'].mean()
    ).reset_index(name='mean_error_distance')

    angle_means_1property = subject_means_1property.groupby(['Category', 'angle_diff_rdk1_rdk2'])['mean_error_distance'].mean()
    angle_sems_1property = subject_means_1property.groupby(['Category', 'angle_diff_rdk1_rdk2'])['mean_error_distance'].apply(sem)


    df_others = df[df['Experiment'] != '1-property']
    df_others['error_distance'] = df_others['selected_angle'] - df_others['ori_rdk2_corr']
    df_others['effect'] = df_others.apply(
        lambda row: 'Motion repulsion' if np.sign(row['angle_diff_rdk1_rdk2']) == np.sign(row['error_distance']) else 'Motion attraction',
        axis=1
    )


    subject_means_others = df_others.groupby(['participant_new', 'Experiment', 'angle_diff_rdk1_rdk2']).apply(
        lambda sub: sub['corrected_error_distance'].mean()
    ).reset_index(name='mean_error_distance')

    angle_means_others = subject_means_others.groupby(['Experiment', 'angle_diff_rdk1_rdk2'])['mean_error_distance'].mean()
    angle_sems_others = subject_means_others.groupby(['Experiment', 'angle_diff_rdk1_rdk2'])['mean_error_distance'].apply(sem)


    fig, ax = plt.subplots(figsize=(12, 6))


    for category in angle_means_1property.index.get_level_values('Category').unique():
        category_data = angle_means_1property.loc[category]
        category_sems = angle_sems_1property.loc[category]
        ax.errorbar(
            category_data.index, category_data, yerr=category_sems,
            fmt='-o', color=category_color_map_1property[category], label=f'1P-{category}'
        )


    for experiment in experiment_order[1:]:
        group_means = angle_means_others.loc[experiment]
        group_sems = angle_sems_others.loc[experiment]
        style = experiment_styles.get(experiment, {'color': 'grey', 'label': experiment})
        ax.errorbar(
            group_means.index, group_means, yerr=group_sems,
            fmt='-o', color=style['color'], label=style['label']
        )


    yticks = [-5, 0, 5]
    for y in yticks:
        ax.axhline(y, color='lightgrey', linestyle='-', linewidth=0.5, alpha=0.7)


    ax.axhline(0, color='black', linewidth=1.5, alpha=0.7)
    ax.axvline(0, color='black', linewidth=1.5)
    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_yticks(yticks)
    ax.set_ylim(-8, 8)
    ax.set_xlim(-100, 100)
    ax.tick_params(axis='x', labelsize=24)
    ax.tick_params(axis='y', labelsize=24)
    ax.set_xlabel('Angular Separation (°)', fontsize=20, fontweight='bold')
    ax.set_ylabel('Mean Error Distance (°) & SEM', fontsize=20, fontweight='bold')
    ax.set_title(title, fontsize=28, fontweight='bold', pad=16)


    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, prop={'size': 20, 'weight': 'bold'}, loc='upper left', bbox_to_anchor=(0.95,1.05))


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='gainsboro')
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.show()


f_mre_split_1property(df_MRE_data3, 'Error Distance by Angular Separation across Experiments -1P staircases')


def f_process_and_plot_MRE_proportion_updated(
    df,
    title="Repulsion proportion across angles and experiments",
    participant_col="participant_new",
    experiment_col="Experiment",
    selected_angle_col="selected_angle",
    ori_col="ori_rdk2",
    angle_col="angle_diff_rdk1_rdk2",
    ylim=(0.3, 0.9)
):
    """
    Plot subject-level proportions of Motion Repulsion Effect across experiments,
    with individual subject dots, group mean traces, and total bars on the left.
    """

    def adjust_angle(angle):
        return angle - 360 if angle > 180 else angle

    results = {}

    experiment_order = list(experiment_styles_MRE.keys())

    jitter_offsets = {
        '1-property': -5,
        '2-properties': -2.5,
        '3-properties': 2.5,
        '4-properties': 5
    }


    overall_x_positions = {
        '1-property': -140,
        '2-properties': -132,
        '3-properties': -124,
        '4-properties': -116
    }

    fig, ax = plt.subplots(figsize=(13, 8))

    for experiment in experiment_order:

        style = experiment_styles_MRE[experiment]

        df_exp = df[df[experiment_col] == experiment].copy()
        df_exp = df_exp.dropna(subset=[selected_angle_col])

        if df_exp.empty:
            continue

        df_exp["ori_rdk2_corr"] = df_exp[ori_col].apply(adjust_angle)

        df_exp["error_distance"] = (
            df_exp[selected_angle_col] - df_exp["ori_rdk2_corr"]
        )

        df_exp["effect"] = np.where(
            np.sign(df_exp[angle_col]) == np.sign(df_exp["error_distance"]),
            "Motion repulsion",
            "Motion attraction"
        )

        df_exp["is_repulsion"] = (
            df_exp["effect"] == "Motion repulsion"
        ).astype(int)


        subject_angle = (
            df_exp
            .groupby([participant_col, angle_col], observed=True)["is_repulsion"]
            .mean()
            .reset_index(name="repulsion_proportion")
        )


        angle_summary = (
            subject_angle
            .groupby(angle_col, observed=True)["repulsion_proportion"]
            .agg(mean="mean", std="std", subject_count="count")
            .reset_index()
        )

        angle_summary["sem"] = (
            angle_summary["std"] / np.sqrt(angle_summary["subject_count"])
        )

        angle_summary = angle_summary.drop(columns="std")


        subject_overall = (
            df_exp
            .groupby(participant_col, observed=True)["is_repulsion"]
            .mean()
            .reset_index(name="repulsion_proportion")
        )

        overall_summary = {
            "mean": subject_overall["repulsion_proportion"].mean(),
            "sem": subject_overall["repulsion_proportion"].std() / np.sqrt(len(subject_overall)),
            "subject_count": len(subject_overall),
            "trial_count": len(df_exp)
        }

        results[experiment] = {
            "subject_angle": subject_angle,
            "angle_summary": angle_summary,
            "subject_overall": subject_overall,
            "overall_summary": overall_summary
        }

        color = style["color"]
        label = style["label"]
        jitter = jitter_offsets.get(experiment, 0)


        ax.bar(
            overall_x_positions[experiment],
            overall_summary["mean"],
            yerr=overall_summary["sem"],
            color=color,
            alpha=0.85,
            width=6,
            capsize=5,
            edgecolor="black",
            linewidth=0.8,
            zorder=2
        )


        subj = subject_angle.copy()

        ax.scatter(
            subj[angle_col] + jitter,
            subj["repulsion_proportion"],
            color=color,
            alpha=0.25,
            s=35,
            edgecolor="none",
            zorder=1
        )


        group = angle_summary.sort_values(angle_col)

        ax.errorbar(
            group[angle_col] + jitter,
            group["mean"],
            yerr=group["sem"],
            fmt="-o",
            color=color,
            linewidth=2.8,
            markersize=7,
            capsize=5,
            label=label,
            zorder=3
        )


    ax.axhline(
        0.5,
        color="firebrick",
        linestyle="--",
        linewidth=1.8,
        label="Chance level"
    )


    ax.axvline(
        -105,
        color="black",
        linewidth=1.5,
        alpha=0.6
    )


    xticks = [-140, -132, -124, -116, -90, -60, -30, 0, 30, 60, 90]
    xticklabels = [
        "Total", "Total", "Total", "Total",
        "-90", "-60", "-30", "0", "30", "60", "90"
    ]

    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, fontsize=14)

    ax.set_xlim(-150, 100)
    ax.set_ylim(ylim)

    ax.set_xlabel(
        "Total per experiment | Angular separation (°)",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_ylabel(
        "Proportion of motion repulsion",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_title(
        title,
        fontsize=22,
        fontweight="bold",
        pad=16
    )

    ax.tick_params(axis="y", labelsize=14)

    ax.yaxis.grid(True, color="gainsboro")
    ax.xaxis.grid(False)

    sns.despine(ax=ax)
    ax.set_axisbelow(True)

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))

    ax.legend(
        unique.values(),
        unique.keys(),
        fontsize=12,
        loc="lower right"
    )

    plt.tight_layout()
    plt.show()

    return results


mre_prop_exp_results = f_process_and_plot_MRE_proportion_updated(
    df_MRE_data3,
    title="Repulsion proportion across angles and experiments"
)


def f_process_and_plot_MRE_proportion(df):
    """
    Process data and plot subject-level means of Motion Repulsion Effect (MRE)
    for all experiments, including individual subject dots and side overall bars.
    """

    def adjust_angle(angle):
        return angle - 360 if angle > 180 else angle

    results = {}

    jitter_offsets = {
        '1-property': -5,
        '2-properties': -2.5,
        '3-properties': 2.5,
        '4-properties': 5
    }


    overall_x = 115

    for experiment, style in experiment_styles_MRE.items():

        print(f"\nProcessing experiment: {experiment}")

        df_exp = df[df['Experiment'] == experiment].copy()
        df_exp = df_exp.dropna(subset=['selected_angle'])

        print(f"Filtered data size for {experiment}: {df_exp.shape}")

        df_exp['ori_rdk2_corr'] = df_exp['ori_rdk2'].apply(adjust_angle)

        df_exp['error_distance'] = (
            df_exp['selected_angle'] - df_exp['ori_rdk2_corr']
        )

        df_exp['effect'] = df_exp.apply(
            lambda row: 'Motion repulsion'
            if np.sign(row['angle_diff_rdk1_rdk2']) == np.sign(row['error_distance'])
            else 'Motion attraction',
            axis=1
        )


        subject_means = (
            df_exp
            .groupby(['participant_new', 'angle_diff_rdk1_rdk2'])
            .apply(
                lambda sub: np.mean(sub['effect'] == 'Motion repulsion')
                if len(sub) > 0 else np.nan
            )
            .reset_index(name='repulsion_proportion')
        )

        print(f"Subject-level proportions for {experiment}:\n{subject_means.head()}")

        angle_means = (
            subject_means
            .groupby('angle_diff_rdk1_rdk2')['repulsion_proportion']
            .mean()
        )

        angle_sems = (
            subject_means
            .groupby('angle_diff_rdk1_rdk2')['repulsion_proportion']
            .apply(sem)
        )

        overall_means_by_subject = (
            subject_means
            .groupby('participant_new')['repulsion_proportion']
            .mean()
        )

        overall_mean = overall_means_by_subject.mean()
        overall_sem = sem(overall_means_by_subject)

        results[experiment] = {
            'subject_means': subject_means,
            'angle_means': angle_means,
            'angle_sems': angle_sems,
            'overall_mean': overall_mean,
            'overall_sem': overall_sem,
            'color': style['color'],
            'label': style['label'],
            'jitter': jitter_offsets[experiment]
        }

    fig, ax = plt.subplots(figsize=(13, 8))

    for experiment, data in results.items():

        angle_means = data['angle_means']
        angle_sems = data['angle_sems']
        subject_means = data['subject_means']
        jitter = data['jitter']


        subject_x = (
            subject_means['angle_diff_rdk1_rdk2'] + jitter
        )

        ax.scatter(
            subject_x,
            subject_means['repulsion_proportion'],
            color=data['color'],
            alpha=0.25,
            s=35,
            edgecolor='none',
            zorder=1
        )


        jittered_x = [x + jitter for x in angle_means.index]

        ax.errorbar(
            jittered_x,
            angle_means,
            yerr=angle_sems,
            fmt='o-',
            color=data['color'],
            label=data['label'],
            capsize=5,
            linewidth=2.5,
            markersize=8,
            zorder=3
        )


        ax.bar(
            [overall_x + jitter],
            [data['overall_mean']],
            color=data['color'],
            width=2,
            alpha=0.8,
            yerr=[[data['overall_sem']], [data['overall_sem']]],
            capsize=5,
            zorder=2
        )


    ax.axhline(
        y=0.5,
        color='red',
        linestyle='--',
        linewidth=1.5,
        label='Equally balanced'
    )


    ax.set_ylim(0.3, 0.8)
    ax.set_xlim(-100, 130)

    ax.set_ylabel('Proportion of Repulsion', fontsize=16, fontweight='bold')
    ax.set_xlabel('Angular Separation (°)', fontsize=16, fontweight='bold')

    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90, overall_x])
    ax.set_xticklabels(['-90', '-60', '-30', '0', '30', '60', '90', 'Total'])

    ax.set_title(
        'Repulsion Proportion Across Angles and Experiments',
        fontsize=20,
        fontweight='bold'
    )


    handles, labels = ax.get_legend_handles_labels()

    ax.legend(
        handles,
        [''] * len(handles),
        fontsize=12,
        loc='upper right'
        )


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)

    ax.tick_params(axis='x', labelsize=18)
    ax.tick_params(axis='y', labelsize=18)

    ax.tick_params(bottom=False, left=False)

    ax.yaxis.grid(True, color='gainsboro')
    ax.xaxis.grid(False)

    return results


f_process_and_plot_MRE_proportion(df_MRE_data3)


def f_plot_MRE_proportion_by_direction(df):
    """
    Plot proportion of motion repulsion separately for clockwise vs counterclockwise
    angular separations, across experiments.
    """

    def adjust_angle(angle):
        return angle - 360 if angle > 180 else angle

    df_plot = df.copy()
    df_plot = df_plot.dropna(subset=['selected_angle', 'ori_rdk2', 'angle_diff_rdk1_rdk2'])


    df_plot['ori_rdk2_corr'] = df_plot['ori_rdk2'].apply(adjust_angle)


    df_plot['error_distance'] = df_plot['selected_angle'] - df_plot['ori_rdk2_corr']


    df_plot['direction'] = np.where(
        df_plot['angle_diff_rdk1_rdk2'] > 0,
        'CW separation',
        'CCW separation'
    )


    df_plot['abs_angle_sep'] = df_plot['angle_diff_rdk1_rdk2'].abs()


    df_plot['effect'] = np.where(
        np.sign(df_plot['angle_diff_rdk1_rdk2']) == np.sign(df_plot['error_distance']),
        'Motion repulsion',
        'Motion attraction'
    )


    subject_props = (
        df_plot
        .groupby(['participant_new', 'Experiment', 'direction', 'abs_angle_sep'])
        .apply(lambda sub: np.mean(sub['effect'] == 'Motion repulsion'))
        .reset_index(name='repulsion_proportion')
    )


    summary = (
        subject_props
        .groupby(['Experiment', 'direction', 'abs_angle_sep'])
        ['repulsion_proportion']
        .agg(mean='mean', sem=sem)
        .reset_index()
    )


    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    direction_order = ['CW separation', 'CCW separation']

    for ax, direction in zip(axes, direction_order):

        data_dir = summary[summary['direction'] == direction]

        for experiment in experiment_order:

            group = data_dir[data_dir['Experiment'] == experiment]

            style = experiment_styles_MRE.get(
                experiment,
                {'color': 'grey', 'label': experiment}
            )

            ax.errorbar(
                group['abs_angle_sep'],
                group['mean'],
                yerr=group['sem'],
                fmt='-o',
                color=style['color'],
                label=style['label'],
                capsize=5
            )

        ax.axhline(0.5, color='red', linestyle='--', linewidth=1.5)
        ax.set_title(direction, fontsize=20, fontweight='bold')
        ax.set_xlabel('Absolute Angular Separation (°)', fontsize=16, fontweight='bold')
        ax.set_xticks([30, 60, 90])
        ax.set_ylim(0.4, 0.8)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.yaxis.grid(True, color='gainsboro')
        ax.xaxis.grid(False)

    axes[0].set_ylabel('Proportion of Repulsion', fontsize=16, fontweight='bold')
    axes[0].legend(fontsize=12, loc='upper left')

    fig.suptitle(
        'Repulsion Proportion by Direction and Angular Separation',
        fontsize=22,
        fontweight='bold'
    )

    plt.tight_layout()
    plt.show()

    return subject_props, summary

subject_props_direction, summary_direction = f_plot_MRE_proportion_by_direction(df_MRE_data3)


def f_process_and_plot_data_MRE(df):

    light_green = '#a1d99b'
    dark_green = '#31a354'


    def adjust_angle(angle):
        return angle - 360 if angle > 180 else angle


    results = {}


    for experiment, style in experiment_styles_MRE.items():
        df_exp = df[df['Experiment'] == experiment]


        df_exp = df_exp.dropna(subset=['selected_angle'])


        df_exp['ori_rdk2_corr'] = df_exp['ori_rdk2'].apply(adjust_angle)


        df_exp['error_distance'] = df_exp['selected_angle'] - df_exp['ori_rdk2_corr']
        df_exp['effect'] = df_exp.apply(lambda row: 'Motion repulsion' if np.sign(row['angle_diff_rdk1_rdk2']) == np.sign(row['error_distance']) else 'Motion attraction', axis=1)


        total_trials = len(df_exp)
        repulsion_trials = len(df_exp[df_exp['effect'] == 'Motion repulsion'])
        repulsion_proportion = repulsion_trials / total_trials
        ci_low, ci_high = proportion_confint(repulsion_trials, total_trials, alpha=0.05, method='binom_test')


        angle_diff_proportions = df_exp.groupby('angle_diff_rdk1_rdk2')['effect'].value_counts(normalize=True).unstack().fillna(0)['Motion repulsion']
        angle_diff_cis = df_exp.groupby('angle_diff_rdk1_rdk2')['effect'].apply(lambda x: proportion_confint(sum(x == 'Motion repulsion'), len(x), alpha=0.05, method='binom_test'))


        yerr = np.array([[angle_diff_proportions - angle_diff_cis.apply(lambda x: x[0]), angle_diff_cis.apply(lambda x: x[1]) - angle_diff_proportions]])


        results[experiment] = {
            'repulsion_proportion': repulsion_proportion,
            'repulsion_ci': (ci_low, ci_high),
            'angle_diff_proportions': angle_diff_proportions,
            'angle_diff_cis': angle_diff_cis
        }


    for experiment, data in results.items():
        repulsion_proportion = data['repulsion_proportion']
        repulsion_ci = data['repulsion_ci']
        angle_diff_proportions = data['angle_diff_proportions']
        angle_diff_cis = data['angle_diff_cis']

        fig, ax = plt.subplots(figsize=(10, 6))


        ax.bar('Overall', repulsion_proportion, color=dark_green, label=f'{experiment_styles_MRE[experiment]["label"]} - Total Repulsion Proportion', yerr=[[repulsion_proportion - repulsion_ci[0]], [repulsion_ci[1] - repulsion_proportion]], capsize=5)


        angle_diff_proportions.plot(kind='bar', ax=ax, color=light_green, label=f'{experiment_styles_MRE[experiment]["label"]} - Repulsion by Angle', yerr=yerr.T, capsize=5)

        ax.set_xticklabels([int(angle) for angle in angle_diff_proportions.index], rotation=0, fontsize=24)
        ax.set_ylabel('Proportion of Repulsion', fontsize=20, fontweight='bold')
        ax.set_xlabel('Angular Separation (°)', fontsize=20, fontweight='bold')
        ax.set_title(f'{experiment_styles_MRE[experiment]["label"]} - Motion Repulsion', fontsize=28, fontweight='bold')
        ax.set_yticks(np.arange(0.3, 1.0, 0.1))
        ax.set_ylim(0.3, 0.9)
        ax.tick_params(axis='y', labelsize=24)
        ax.axhline(y=0.5, color='red', linestyle='--')


        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#DDDDDD')
        ax.tick_params(bottom=False, left=False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color='gainsboro')
        ax.xaxis.grid(False)

        plt.tight_layout()
        plt.show()

def f_process_and_plot_data_MRE(df):
    """
    Plot bar plots of repulsion proportion per angular separation for each experiment,
    including individual subject means and a separated total bar.
    """

    light_green = '#a1d99b'
    dark_green = '#31a354'

    def adjust_angle(angle):
        return angle - 360 if angle > 180 else angle

    overall_x_label = 'Total'

    for experiment, style in experiment_styles_MRE.items():

        df_exp = df[df['Experiment'] == experiment].copy()
        df_exp = df_exp.dropna(subset=['selected_angle'])

        df_exp['ori_rdk2_corr'] = df_exp['ori_rdk2'].apply(adjust_angle)

        df_exp['error_distance'] = (
            df_exp['selected_angle'] - df_exp['ori_rdk2_corr']
        )

        df_exp['effect'] = np.where(
            np.sign(df_exp['angle_diff_rdk1_rdk2']) == np.sign(df_exp['error_distance']),
            'Motion repulsion',
            'Motion attraction'
        )


        subject_angle_props = (
            df_exp
            .groupby(['participant_new', 'angle_diff_rdk1_rdk2'])
            .apply(lambda sub: np.mean(sub['effect'] == 'Motion repulsion'))
            .reset_index(name='repulsion_proportion')
        )


        angle_summary = (
            subject_angle_props
            .groupby('angle_diff_rdk1_rdk2')['repulsion_proportion']
            .agg(mean='mean', sem=sem)
            .reset_index()
        )


        subject_total_props = (
            subject_angle_props
            .groupby('participant_new')['repulsion_proportion']
            .mean()
            .reset_index(name='repulsion_proportion')
        )

        total_mean = subject_total_props['repulsion_proportion'].mean()
        total_sem = sem(subject_total_props['repulsion_proportion'])


        fig, ax = plt.subplots(figsize=(10, 6))

        x_labels = [str(int(x)) for x in angle_summary['angle_diff_rdk1_rdk2']]
        x_labels = x_labels + [overall_x_label]

        x_pos = np.arange(len(x_labels))
        angle_x_pos = x_pos[:-1]
        total_x_pos = x_pos[-1]


        ax.bar(
            angle_x_pos,
            angle_summary['mean'],
            color=light_green,
            yerr=angle_summary['sem'],
            capsize=5,
            label='Repulsion by Angle',
            zorder=2
        )


        ax.bar(
            total_x_pos,
            total_mean,
            color=dark_green,
            yerr=total_sem,
            capsize=5,
            label='Total Repulsion Proportion',
            zorder=2
        )


        jitter_width = 0.08

        for i, angle in enumerate(angle_summary['angle_diff_rdk1_rdk2']):

            sub_vals = subject_angle_props[
                subject_angle_props['angle_diff_rdk1_rdk2'] == angle
            ]['repulsion_proportion']

            jitter = np.random.uniform(
                -jitter_width,
                jitter_width,
                size=len(sub_vals)
            )

            ax.scatter(
                np.repeat(angle_x_pos[i], len(sub_vals)) + jitter,
                sub_vals,
                color='black',
                alpha=0.25,
                s=35,
                edgecolor='none',
                zorder=3
            )


        jitter = np.random.uniform(
            -jitter_width,
            jitter_width,
            size=len(subject_total_props)
        )

        ax.scatter(
            np.repeat(total_x_pos, len(subject_total_props)) + jitter,
            subject_total_props['repulsion_proportion'],
            color='black',
            alpha=0.25,
            s=35,
            edgecolor='none',
            zorder=3
        )


        ax.axhline(y=0.5, color='red', linestyle='--', linewidth=1.5)


        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, rotation=0, fontsize=24)

        ax.set_ylabel('Proportion of Repulsion', fontsize=20, fontweight='bold')
        ax.set_xlabel('Angular Separation (°)', fontsize=20, fontweight='bold')

        ax.set_title(
            f'{style["label"]} - Motion Repulsion',
            fontsize=28,
            fontweight='bold'
        )

        ax.set_yticks(np.arange(0.3, 1.0, 0.1))
        ax.set_ylim(0.3, 0.9)
        ax.tick_params(axis='y', labelsize=24)

        ax.legend(fontsize=12, loc='upper left')

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)

        ax.tick_params(bottom=False, left=False)

        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color='gainsboro')
        ax.xaxis.grid(False)

        plt.tight_layout()
        plt.show()


f_process_and_plot_data_MRE(df_MRE_data3)


subject_ratios_MRE = df_MRE_data3.groupby(['participant_new', 'Experiment']).apply(
    lambda x: len(x[x['effect'] == 'Motion repulsion']) / len(x[x['effect'] == 'Motion attraction'])
    ).reset_index(name='repulsion_attraction_ratio')


def f_plot_repulsion_ratio_with_subject_means_and_sem(df, raw_data, title):

    experiment_means = df.groupby('Experiment')['repulsion_attraction_ratio'].mean()
    experiment_sems = df.groupby('Experiment')['repulsion_attraction_ratio'].apply(sem)


    df_1property = raw_data[raw_data['Experiment'] == '1-property']


    subjects_with_both_categories = df_1property.groupby('participant_new')['Category'].nunique()
    subjects_with_both_categories = subjects_with_both_categories[subjects_with_both_categories > 1].index


    df_1property_filtered = df_1property[df_1property['participant_new'].isin(subjects_with_both_categories)]


    subject_means = df_1property_filtered.groupby(['participant_new', 'Category']).apply(
        lambda x: len(x[x['effect'] == 'Motion repulsion']) / len(x[x['effect'] == 'Motion attraction'])
    ).reset_index(name='repulsion_attraction_ratio')


    subject_means_wide = subject_means.pivot(index='participant_new', columns='Category', values='repulsion_attraction_ratio')
    subject_means_wide['1-property'] = subject_means_wide[['orientation-up', 'orientation-down']].mean(axis=1)


    category_means = subject_means_wide[['orientation-up', 'orientation-down']].mean()
    category_sems = subject_means_wide[['orientation-up', 'orientation-down']].apply(sem)
    one_property_mean = subject_means_wide['1-property'].mean()
    one_property_sem = sem(subject_means_wide['1-property'])


    combined_means = pd.concat([
        category_means.reindex(['orientation-up', 'orientation-down']),
        pd.Series(one_property_mean, index=['1-property']),
        experiment_means.reindex(['2-properties', '3-properties', '4-properties'])
    ])
    combined_sems = pd.concat([
        category_sems.reindex(['orientation-up', 'orientation-down']),
        pd.Series(one_property_sem, index=['1-property']),
        experiment_sems.reindex(['2-properties', '3-properties', '4-properties'])
    ])


    df_results = pd.DataFrame({
        'Condition': ['ori-up', 'ori-down', '1-property', '2-properties', '3-properties', '4-properties'],
        'Mean': combined_means.values,
        'SEM': combined_sems.values
    })


    combined_order = ['ori-up(1p)', 'ori-down(1p)', '1-property', '2p', '3p', '4p']
    combined_colors = [
        category_color_map_1property['orientation-up'],
        category_color_map_1property['orientation-down'],
        'springgreen',
        'limegreen',
        'forestgreen',
        'darkgreen'
    ]


    fig, ax = plt.subplots(figsize=(12, 6))


    bars = ax.bar(combined_order, combined_means, yerr=combined_sems, capsize=5, color=combined_colors, zorder=2)


    ax.axhline(y=1, color='red', linestyle='--', linewidth=2, label='Equally balanced')


    ax.legend(loc='upper right', fontsize=16)


    ax.set_title(title, fontsize=28, fontweight='bold')
    ax.set_ylabel('Repulsion/Attraction Ratio', fontsize=20, fontweight='bold')


    ax.set_yticks(np.arange(0.6, 1.9, 0.2))
    ax.set_ylim(0.6, 1.8)
    ax.tick_params(axis='y', labelsize=24)


    ax.set_xlabel('')
    ax.tick_params(axis='x', labelsize=20, labelrotation=0, width=0, length=0)
    ax.set_xticklabels(combined_order, fontsize=20, fontweight='bold')


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='gainsboro')
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.show()


    return df_results


df_repulsion_results = f_plot_repulsion_ratio_with_subject_means_and_sem(subject_ratios_MRE, df_MRE_data3, 'Motion Repulsion Ratio across Experiments')


def f_preprocess_data_halves(df):

    data = df.copy()


    print("Unique participants:", data['participant_new'].unique())


    data['trial_index'] = data.groupby('participant_new').cumcount() + 1


    print(data[['participant_new', 'trial_index']].head(10))


    data['trial_half'] = data.groupby('participant_new')['trial_index'].transform(
        lambda x: ['first_half' if i < len(x) / 2 else 'second_half' for i in range(len(x))]
    )


    print(data[['participant_new', 'trial_index', 'trial_half']].head(20))

    return data


df_halves = f_preprocess_data_halves(df_MRE_data3)


def f_meantot_graph_split_halves(df, title_first, title_second):

    experiment_styles = {
        '1-property': {'color': 'mediumspringgreen', 'label': '1-Property'},
        '2-properties': {'color': 'limegreen', 'label': '2-Properties'},
        '3-properties': {'color': 'green', 'label': '3-Properties'},
        '4-properties': {'color': 'darkgreen', 'label': '4-Properties'},
    }


    experiment_order = ['1-property', '2-properties', '3-properties', '4-properties']


    print("Input DataFrame structure:")
    print(df.info())
    print(df.head())


    df['Experiment'] = pd.Categorical(df['Experiment'], categories=experiment_order, ordered=True)
    df.sort_values(by=['Experiment', 'angle_diff_rdk1_rdk2'], inplace=True)


    df_first_half = df[df['trial_half'] == 'first_half']
    df_second_half = df[df['trial_half'] == 'second_half']


    def plot_half(data, title, ax):
        grouped = data.groupby(['Experiment', 'angle_diff_rdk1_rdk2'])
        means_sems = grouped['corrected_error_distance'].agg(['mean', sem]).reset_index()


        for experiment in experiment_order:
            group = means_sems[means_sems['Experiment'] == experiment]


            print(f"\nPlotting {experiment}:")
            if group.empty:
                print(f"No data for {experiment}. Skipping.")
                continue

            print("Data to be plotted:")
            print(group)

            style = experiment_styles.get(experiment, {'color': 'grey', 'label': experiment})
            color = style['color']
            label = style['label']


            ax.errorbar(group['angle_diff_rdk1_rdk2'], group['mean'], yerr=group['sem'],
                        fmt='-o', color=color, label=label)


        yticks = range(-10, 10, 5)
        for y in yticks:
            ax.axhline(y, color='lightgrey', linestyle='-', linewidth=0.5, alpha=0.7)


        ax.axhline(0, color='black', linewidth=1.5, alpha=0.7)
        ax.axvline(0, color='black', linewidth=1.5)
        ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
        ax.set_yticks(yticks)
        ax.set_ylim(-10, 10)
        ax.set_xlim(-100, 100)
        ax.tick_params(axis='x', labelsize=24)
        ax.tick_params(axis='y', labelsize=24)
        ax.set_xlabel('Angular Separation (°)', fontsize=20, fontweight='bold')
        ax.set_ylabel('Mean Error Distance (°) & SEM', fontsize=20, fontweight='bold')
        ax.set_title(title, fontsize=28, fontweight='bold', pad=16)


        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, loc='upper right', prop={'size': 14, 'weight': 'bold'})


        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#DDDDDD')
        ax.tick_params(bottom=False, left=False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color='gainsboro')
        ax.xaxis.grid(False)


    fig, axs = plt.subplots(1, 2, figsize=(24, 8), gridspec_kw={'wspace': 0.4})


    plot_half(df_first_half, title_first, axs[0])


    plot_half(df_second_half, title_second, axs[1])

    plt.tight_layout()
    plt.show()


f_meantot_graph_split_halves(df_halves, 'MRE Across Experiments (First half)', 'MRE Across Experiments (Second half)')


file_path = os.environ["S1_PRIVATE_POOLED_CSV"]

comb_rdkdata_MRE_filt = pd.read_csv(file_path)


def f_meantot_graph_combined_with_group(df1, df2, title):
    """
    Plots the mean error distance for the 'group 0' (Same speed - exp 1) first,
    followed by '3-properties' (exp 2).
    """

    styles = {
        'group_0': {'color': 'darkblue', 'label': 'Same speed (exp 1)'},
        '3-properties': {'color': 'green', 'label': '3-Properties (exp 2)'}
    }


    df2 = df2[df2['group'] == 0]
    df2.sort_values(by=['angle_diff_rdk1_rdk2'], inplace=True)

    df1 = df1[df1['Experiment'] == '3-properties']
    df1.sort_values(by=['angle_diff_rdk1_rdk2'], inplace=True)


    print("\nFiltered DataFrame for group 0 (Same speed - exp 1):")
    print(df2[['angle_diff_rdk1_rdk2', 'corrected_error_distance']].head())

    print("\nFiltered DataFrame for 3-properties (exp 2):")
    print(df1[['angle_diff_rdk1_rdk2', 'corrected_error_distance']].head())

    fig, ax = plt.subplots(figsize=(12, 6))


    grouped2 = df2.groupby(['angle_diff_rdk1_rdk2'])
    means_sems2 = grouped2['corrected_error_distance'].agg(['mean', sem]).reset_index()
    ax.errorbar(means_sems2['angle_diff_rdk1_rdk2'], means_sems2['mean'], yerr=means_sems2['sem'],
                fmt='-o', color=styles['group_0']['color'], label=styles['group_0']['label'])


    grouped1 = df1.groupby(['angle_diff_rdk1_rdk2'])
    means_sems1 = grouped1['corrected_error_distance'].agg(['mean', sem]).reset_index()
    ax.errorbar(means_sems1['angle_diff_rdk1_rdk2'], means_sems1['mean'], yerr=means_sems1['sem'],
                fmt='-o', color=styles['3-properties']['color'], label=styles['3-properties']['label'])


    yticks = range(-10, 10, 5)
    for y in yticks:
        ax.axhline(y, color='lightgrey', linestyle='-', linewidth=0.5, alpha=0.7)


    ax.axhline(0, color='black', linewidth=1.5, alpha=0.7)
    ax.axvline(0, color='black', linewidth=1.5)
    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_yticks(yticks)
    ax.set_ylim(-10, 10)
    ax.set_xlim(-100, 100)
    ax.tick_params(axis='x', labelsize=24)
    ax.tick_params(axis='y', labelsize=24)
    ax.set_xlabel('Angular Separation (°)', fontsize=20, fontweight='bold')
    ax.set_ylabel('Mean Error Distance (°) & SEM', fontsize=20, fontweight='bold')
    ax.set_title(title, fontsize=28, fontweight='bold', pad=16)


    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='upper center',bbox_to_anchor=(0.9, 1.05), prop={'size': 20, 'weight': 'bold'})


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='gainsboro')
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.show()


f_meantot_graph_combined_with_group(
    df_MRE_data3,
    comb_rdkdata_MRE_filt,
    'MRE between experiment 1 and experiment 2'
)


def f_plot_repulsion_ratio_with_old_exp(df, raw_data, imported_data, title):
    """
    Plot the repulsion/attraction ratio for experiments, including "Same speed (exp 1)" from imported data.
    """

    experiment_means = df.groupby('Experiment')['repulsion_attraction_ratio'].mean()
    experiment_sems = df.groupby('Experiment')['repulsion_attraction_ratio'].apply(sem)


    df_1property = raw_data[raw_data['Experiment'] == '1-property']


    subjects_with_both_categories = df_1property.groupby('participant_new')['Category'].nunique()
    subjects_with_both_categories = subjects_with_both_categories[subjects_with_both_categories > 1].index


    df_1property_filtered = df_1property[df_1property['participant_new'].isin(subjects_with_both_categories)]


    subject_means = df_1property_filtered.groupby(['participant_new', 'Category']).apply(
        lambda x: len(x[x['effect'] == 'Motion repulsion']) / len(x[x['effect'] == 'Motion attraction'])
    ).reset_index(name='repulsion_attraction_ratio')


    subject_means_wide = subject_means.pivot(index='participant_new', columns='Category', values='repulsion_attraction_ratio')
    subject_means_wide['1-property'] = subject_means_wide[['orientation-up', 'orientation-down']].mean(axis=1)


    category_means = subject_means_wide[['orientation-up', 'orientation-down']].mean()
    category_sems = subject_means_wide[['orientation-up', 'orientation-down']].apply(sem)
    one_property_mean = subject_means_wide['1-property'].mean()
    one_property_sem = sem(subject_means_wide['1-property'])


    imported_data_ratio = imported_data[imported_data['group'] == 0]
    same_speed_mean = imported_data_ratio.groupby('mapped_subject').apply(
        lambda x: len(x[x['effect'] == 'Motion repulsion']) / len(x[x['effect'] == 'Motion attraction'])
    ).mean()
    same_speed_sem = imported_data_ratio.groupby('mapped_subject').apply(
        lambda x: len(x[x['effect'] == 'Motion repulsion']) / len(x[x['effect'] == 'Motion attraction'])
    ).sem()


    combined_means = pd.concat([
        pd.Series({'ori-up': category_means['orientation-up'], 'ori-down': category_means['orientation-down']}),
        pd.Series({'1p': one_property_mean}),
        experiment_means.reindex(['2-properties']).rename({'2-properties': '2p'}),
        pd.Series({'3RDKss': same_speed_mean}),
        experiment_means.reindex(['3-properties', '4-properties']).rename(
            {'3-properties': '3p', '4-properties': '4p'}
        )
    ])
    combined_sems = pd.concat([
        pd.Series({'ori-up': category_sems['orientation-up'], 'ori-down': category_sems['orientation-down']}),
        pd.Series({'1p': one_property_sem}),
        experiment_sems.reindex(['2-properties']).rename({'2-properties': '2p'}),
        pd.Series({'3RDKss': same_speed_sem}),
        experiment_sems.reindex(['3-properties', '4-properties']).rename(
            {'3-properties': '3p', '4-properties': '4p'}
        )
    ])


    combined_order = ['ori-up', 'ori-down', '1p', '2p', '3RDKss', '3p', '4p']
    combined_colors = [
        category_color_map_1property['orientation-up'],
        category_color_map_1property['orientation-down'],
        'springgreen',
        'limegreen',
        'darkblue',
        'forestgreen',
        'darkgreen'
    ]


    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(combined_order, combined_means, yerr=combined_sems, capsize=5, color=combined_colors, zorder=2)


    ax.axhline(y=1, color='red', linestyle='--', linewidth=2, label='Equally balanced')


    ax.legend(loc='upper right', fontsize=16)


    ax.set_title(title, fontsize=28, fontweight='bold')
    ax.set_ylabel('Repulsion/Attraction Ratio', fontsize=20, fontweight='bold')
    ax.set_yticks(np.arange(0.6, 1.9, 0.2))
    ax.set_ylim(0.6, 1.9)
    ax.tick_params(axis='y', labelsize=24)
    ax.set_xlabel('')
    ax.tick_params(axis='x', labelsize=20, labelrotation=0, width=0, length=0)
    ax.set_xticklabels(combined_order, fontsize=20, fontweight='bold')


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='gainsboro')
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.show()


    return combined_means, combined_sems


def f_plot_repulsion_ratio_with_old_exp(df, raw_data, imported_data, title):
    """
    Plot the repulsion/attraction ratio for experiments,
    including "Same speed (exp 1)" from imported data,
    with individual subject ratios overlaid.
    """


    subject_ratios_current = (
        df[['participant_new', 'Experiment', 'repulsion_attraction_ratio']]
        .copy()
    )

    subject_ratios_current['plot_label'] = subject_ratios_current['Experiment'].map({
        '1-property': '1p',
        '2-properties': '2p',
        '3-properties': '3p-2',
        '4-properties': '4p'
    })


    df_1property = raw_data[raw_data['Experiment'] == '1-property'].copy()

    subjects_with_both_categories = (
        df_1property
        .groupby('participant_new')['Category']
        .nunique()
    )

    subjects_with_both_categories = (
        subjects_with_both_categories[
            subjects_with_both_categories > 1
        ].index
    )

    df_1property_filtered = df_1property[
        df_1property['participant_new'].isin(subjects_with_both_categories)
    ]

    subject_means_1p = (
        df_1property_filtered
        .groupby(['participant_new', 'Category'])
        .apply(
            lambda x: len(x[x['effect'] == 'Motion repulsion']) /
            len(x[x['effect'] == 'Motion attraction'])
        )
        .reset_index(name='repulsion_attraction_ratio')
    )

    subject_means_1p_wide = subject_means_1p.pivot(
        index='participant_new',
        columns='Category',
        values='repulsion_attraction_ratio'
    )

    subject_means_1p_wide['repulsion_attraction_ratio'] = subject_means_1p_wide[
        ['orientation-up', 'orientation-down']
    ].mean(axis=1)

    subject_ratios_1p = (
        subject_means_1p_wide['repulsion_attraction_ratio']
        .reset_index()
    )

    subject_ratios_1p['plot_label'] = '1p'


    subject_ratios_current = subject_ratios_current[
        subject_ratios_current['plot_label'] != '1p'
    ]


    imported_data_ratio = imported_data[imported_data['group'] == 0].copy()

    subject_ratios_old = (
        imported_data_ratio
        .groupby('mapped_subject')
        .apply(
            lambda x: len(x[x['effect'] == 'Motion repulsion']) /
            len(x[x['effect'] == 'Motion attraction'])
        )
        .reset_index(name='repulsion_attraction_ratio')
    )

    subject_ratios_old = subject_ratios_old.rename(
        columns={'mapped_subject': 'participant_new'}
    )

    subject_ratios_old['plot_label'] = '3p-1'


    subject_ratios_plot = pd.concat([
        subject_ratios_1p[['participant_new', 'plot_label', 'repulsion_attraction_ratio']],
        subject_ratios_current[['participant_new', 'plot_label', 'repulsion_attraction_ratio']],
        subject_ratios_old[['participant_new', 'plot_label', 'repulsion_attraction_ratio']]
    ], ignore_index=True)

    combined_order = ['1p', '2p', '3p-1', '3p-2', '4p']

    subject_ratios_plot = subject_ratios_plot[
        subject_ratios_plot['plot_label'].isin(combined_order)
    ]


    combined_means = (
        subject_ratios_plot
        .groupby('plot_label')['repulsion_attraction_ratio']
        .mean()
        .reindex(combined_order)
    )

    combined_sems = (
        subject_ratios_plot
        .groupby('plot_label')['repulsion_attraction_ratio']
        .apply(sem)
        .reindex(combined_order)
    )

    combined_colors = [
        'springgreen',
        'limegreen',
        'darkblue',
        'forestgreen',
        'darkgreen'
    ]


    fig, ax = plt.subplots(figsize=(10, 6))

    x_pos = np.arange(len(combined_order))

    ax.bar(
        x_pos,
        combined_means,
        yerr=combined_sems,
        capsize=5,
        color=combined_colors,
        zorder=2
    )


    jitter_width = 0.08

    for i, label in enumerate(combined_order):

        sub_vals = subject_ratios_plot[
            subject_ratios_plot['plot_label'] == label
        ]['repulsion_attraction_ratio']

        jitter = np.random.uniform(
            -jitter_width,
            jitter_width,
            size=len(sub_vals)
        )

        ax.scatter(
            np.repeat(x_pos[i], len(sub_vals)) + jitter,
            sub_vals,
            color='black',
            alpha=0.30,
            s=35,
            edgecolor='none',
            zorder=3
        )

    ax.axhline(
        y=1,
        color='red',
        linestyle='--',
        linewidth=2,
        label='Equally balanced'
    )

    ax.legend(loc='upper left', fontsize=16)


    ax.set_title(title, fontsize=24, fontweight='bold', pad =20)
    ax.set_ylabel('Repulsion/Attraction Ratio', fontsize=20, fontweight='bold')

    ax.set_xticks(x_pos)
    ax.set_xticklabels(combined_order, fontsize=20, fontweight='bold')

    ax.set_yticks(np.arange(0.8, 2.6, 0.2))
    ax.set_ylim(0.6, 2.6)

    ax.tick_params(axis='y', labelsize=20)
    ax.set_xlabel('')


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)

    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)

    ax.yaxis.grid(True, color='gainsboro')
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.show()

    return combined_means, combined_sems, subject_ratios_plot


f_plot_repulsion_ratio_with_old_exp(
    subject_ratios_MRE, df_MRE_data3, comb_rdkdata_MRE_filt,
    'Motion Repulsion Ratio across Experiments and previous experiment'
)


df_combined_metad_RDK_CL_filtered_count = df_combined_metad_RDK_CL_filtered['subject_id'].nunique()
df_MRE_data3_count = df_MRE_data3['participant_new'].nunique()


df_combined_metad_RDK_CL_filtered_by_experiment = df_combined_metad_RDK_CL_filtered.groupby('experiment')['subject_id'].nunique()
df_MRE_data3_by_experiment = df_MRE_data3.groupby('Experiment')['participant_new'].nunique()


def f_plot_angular_separation_per_experiment(df):

    correct_color = '#a1d99b'
    incorrect_color = '#31a354'


    experiment_styles = {
        '1-property': {'label': '1-Property', 'color': 'springgreen'},
        '2-properties': {'label': '2-Properties', 'color': 'limegreen'},
        '3-properties': {'label': '3-Properties', 'color': 'green'},
        '4-properties': {'label': '4-Properties', 'color': 'darkgreen'},
    }


    def adjust_angle(angle):
        return angle - 360 if angle > 180 else angle


    for experiment, style in experiment_styles.items():
        df_exp = df[df['Experiment'] == experiment]


        df_correct = df_exp[df_exp['corr_num'] == 1]
        df_correct = df_correct.dropna(subset=['selected_angle'])
        df_correct['ori_rdk2_corr'] = df_correct['ori_rdk2'].apply(adjust_angle)
        correct_means = df_correct.groupby('angle_diff_rdk1_rdk2')['selected_angle'].mean()
        correct_sems = df_correct.groupby('angle_diff_rdk1_rdk2')['selected_angle'].sem()


        df_incorrect = df_exp[df_exp['corr_num'] == 0]
        df_incorrect = df_incorrect.dropna(subset=['selected_angle'])
        df_incorrect['ori_rdk2_corr'] = df_incorrect['ori_rdk2'].apply(adjust_angle)
        incorrect_means = df_incorrect.groupby('angle_diff_rdk1_rdk2')['selected_angle'].mean()
        incorrect_sems = df_incorrect.groupby('angle_diff_rdk1_rdk2')['selected_angle'].sem()


        fig, ax = plt.subplots(figsize=(10, 6))


        ax.errorbar(correct_means.index, correct_means, yerr=correct_sems, fmt='-o',
                    label='Correct Trials', color=correct_color, linestyle='--')


        ax.errorbar(incorrect_means.index, incorrect_means, yerr=incorrect_sems, fmt='-o',
                    label='Incorrect Trials', color=incorrect_color)


        ax.set_xticks(correct_means.index)
        ax.set_xticklabels([int(angle) for angle in correct_means.index], fontsize=12)
        ax.set_xlabel('Angular Separation (°)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Mean Angular Separation (°)', fontsize=14, fontweight='bold')
        ax.set_title(f'{style["label"]} - Angular Separation Means (Correct vs Incorrect)', fontsize=18, fontweight='bold')
        ax.legend(fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.6)


        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        plt.show()


f_plot_angular_separation_per_experiment(df_MRE_data3)


def f_plot_angular_separation_per_experiment_by_confidence(df):
    """
    Plot mean error distance differentiating between high and low confidence for each experiment.
    """


    high_confidence_color = '#3182bd'
    low_confidence_color = '#de2d26'


    experiment_styles = {
        '1-property': {'label': '1-Property', 'color': 'springgreen'},
        '2-properties': {'label': '2-Properties', 'color': 'limegreen'},
        '3-properties': {'label': '3-Properties', 'color': 'green'},
        '4-properties': {'label': '4-Properties', 'color': 'darkgreen'},
    }


    def adjust_angle(angle):
        return angle - 360 if angle > 180 else angle


    for experiment, style in experiment_styles.items():
        df_exp = df[df['Experiment'] == experiment]


        df_high_conf = df_exp[df_exp['confidence'] == 'high confidence']
        df_high_conf = df_high_conf.dropna(subset=['selected_angle'])
        df_high_conf['ori_rdk2_corr'] = df_high_conf['ori_rdk2'].apply(adjust_angle)
        high_conf_means = df_high_conf.groupby('angle_diff_rdk1_rdk2')['selected_angle'].mean()
        high_conf_sems = df_high_conf.groupby('angle_diff_rdk1_rdk2')['selected_angle'].sem()


        df_low_conf = df_exp[df_exp['confidence'] == 'low confidence']
        df_low_conf = df_low_conf.dropna(subset=['selected_angle'])
        df_low_conf['ori_rdk2_corr'] = df_low_conf['ori_rdk2'].apply(adjust_angle)
        low_conf_means = df_low_conf.groupby('angle_diff_rdk1_rdk2')['selected_angle'].mean()
        low_conf_sems = df_low_conf.groupby('angle_diff_rdk1_rdk2')['selected_angle'].sem()


        fig, ax = plt.subplots(figsize=(10, 6))


        ax.errorbar(high_conf_means.index, high_conf_means, yerr=high_conf_sems, fmt='-o',
                    label='High Confidence', color=high_confidence_color, linestyle='--')


        ax.errorbar(low_conf_means.index, low_conf_means, yerr=low_conf_sems, fmt='-o',
                    label='Low Confidence', color=low_confidence_color)


        ax.set_xticks(high_conf_means.index)
        ax.set_xticklabels([int(angle) for angle in high_conf_means.index], fontsize=12)
        ax.set_xlabel('Angular Separation (°)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Mean Angular Separation (°)', fontsize=14, fontweight='bold')
        ax.set_title(f'{style["label"]} - Angular Separation Means (High vs Low Confidence)', fontsize=18, fontweight='bold')
        ax.legend(fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.6)


        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        plt.show()


f_plot_angular_separation_per_experiment_by_confidence(df_MRE_data3)


# In[161]:


# In[ ]:


# In[]:


from scipy.stats import chi2_contingency


df_final_data4 = df_manuscript_wm_trials.copy()


df_final_data4['Experiment'] = pd.Categorical(df_final_data4['Experiment'])
df_final_data4['Confidence_Binary'] = pd.Categorical(
    df_final_data4['confidence'].map({'low confidence': 0, 'high confidence': 1}),
    categories=[0, 1],
    ordered=True
)
df_final_data4['Accuracy_num'] = pd.Categorical(
    df_final_data4['corr_num'],
    categories=[0, 1],
    ordered=True
)


contingency_table = pd.crosstab(
    [df_final_data4['Experiment'], df_final_data4['Accuracy_num']],
    df_final_data4['Confidence_Binary']
)

print("Contingency Table:\n", contingency_table)


chi2, p_value, dof, expected = chi2_contingency(contingency_table)


residuals = (contingency_table - expected) / np.sqrt(expected)


print("Chi-square statistic:", chi2)
print("P-value:", p_value)
print("Degrees of freedom:", dof)
print("Expected frequencies:\n", pd.DataFrame(expected, index=contingency_table.index, columns=contingency_table.columns))
print("Standardized Residuals:\n", residuals)


if p_value < 0.05:
    print("There is a statistically significant association between experiment type, accuracy, and confidence level.")
else:
    print("There is no statistically significant association between experiment type, accuracy, and confidence level.")


total_observations = df_final_data4.shape[0]
print("Total number of observations:", total_observations)


def perform_pairwise_chi_square(data, group_var, target_var):
    """
    Perform unique pairwise Chi-square tests for a given group and target variable.
    Apply Bonferroni correction for multiple comparisons.
    """
    categories = data[group_var].unique()
    results = []
    seen_comparisons = set()

    for cat1, cat2 in combinations(categories, 2):
        comparison = tuple(sorted([cat1, cat2]))
        if comparison not in seen_comparisons:
            contingency_table = pd.crosstab(
                data[data[group_var].isin([cat1, cat2])][group_var],
                data[data[group_var].isin([cat1, cat2])][target_var]
            )
            chi2, p, dof, _ = chi2_contingency(contingency_table)
            results.append({
                'Comparison': f'{cat1} vs {cat2}',
                'Chi2': chi2,
                'P-Value': p,
                'DOF': dof
            })
            seen_comparisons.add(comparison)


    results_df = pd.DataFrame(results)


    corrected = multipletests(results_df['P-Value'], method='bonferroni')
    results_df['Corrected P-Value'] = corrected[1]

    return results_df


print("\n### Correct Trials: Unique Pairwise Comparisons ###")
df_correct = df_final_data4[df_final_data4['Accuracy_num'] == 1]
results_correct = perform_pairwise_chi_square(df_correct, 'Experiment', 'Confidence_Binary')
print(results_correct)


print("\n### Incorrect Trials: Unique Pairwise Comparisons ###")
df_incorrect = df_final_data4[df_final_data4['Accuracy_num'] == 0]
results_incorrect = perform_pairwise_chi_square(df_incorrect, 'Experiment', 'Confidence_Binary')
print(results_incorrect)


def chi_square_analysis_by_accuracy(data, accuracy_label):
    print(f"\n### Chi-square Analysis for {accuracy_label} Trials ###")
    contingency_table = pd.crosstab(data['Experiment'], data['Confidence_Binary'])
    chi2, p, dof, expected = chi2_contingency(contingency_table)
    residuals = (contingency_table - expected) / np.sqrt(expected)
    print("Contingency Table:\n", contingency_table)
    print("Chi-square statistic:", chi2)
    print("P-value:", p)
    print("Degrees of freedom:", dof)
    print("Expected frequencies:\n", pd.DataFrame(expected, index=contingency_table.index, columns=contingency_table.columns))
    print("Standardized Residuals:\n", residuals)


chi_square_analysis_by_accuracy(df_correct, "Correct")
chi_square_analysis_by_accuracy(df_incorrect, "Incorrect")


def run_anova_on_metric(df, metric='d_prime'):
    """
    Perform one-factor ANOVA on a specified SDT metric.
    - df: DataFrame containing the data
    - metric: The column name of the metric to analyze
    """

    metric_data = df[['experiment', metric]].dropna()


    levene_test = levene(
        *[metric_data[metric_data['experiment'] == exp][metric] for exp in metric_data['experiment'].unique()]
    )
    print(f"Levene's Test on {metric}: Statistic={levene_test.statistic}, p-value={levene_test.pvalue}")


    model = ols(f'{metric} ~ C(experiment)', data=metric_data).fit()


    shapiro_test = shapiro(model.resid)
    print(f"Shapiro-Wilk Test on {metric}: Statistic={shapiro_test.statistic}, p-value={shapiro_test.pvalue}")


    anova_results = sm.stats.anova_lm(model, typ=2)
    print(f"ANOVA Results for {metric}:\n{anova_results}")


sdt_metrics = ['d_prime', 'meta_d', 'M_difference', 'M_ratio', 'criterion_type_1']


for metric in sdt_metrics:
    print(f"\n### ANOVA for {metric} ###")
    run_anova_on_metric(df_combined_metad_RDK_CL_filtered, metric)


from statsmodels.stats.multicomp import pairwise_tukeyhsd


tukey_results_d_prime = pairwise_tukeyhsd(
    endog=df_combined_metad_RDK_CL_filtered['d_prime'],
    groups=df_combined_metad_RDK_CL_filtered['experiment'],
    alpha=0.05
)
print(tukey_results_d_prime)

tukey_results_M_diff = pairwise_tukeyhsd(
    endog=df_combined_metad_RDK_CL_filtered['M_difference'],
    groups=df_combined_metad_RDK_CL_filtered['experiment'],
    alpha=0.05
)
print(tukey_results_M_diff)


from scipy.stats import kruskal
import scikit_posthocs as sp


def run_nonparametric_test(df, metric='M_ratio'):
    """
    Perform Kruskal-Wallis test and post-hoc Dunn test for a given metric.
    """

    metric_data = df[['experiment', metric]].dropna()


    groups = [metric_data[metric_data['experiment'] == exp][metric] for exp in metric_data['experiment'].unique()]
    kruskal_test = kruskal(*groups)
    print(f"Kruskal-Wallis Test on {metric}: Statistic={kruskal_test.statistic}, p-value={kruskal_test.pvalue}")

    if kruskal_test.pvalue < 0.05:
        print("Significant differences detected. Proceeding with post-hoc Dunn test.")


        dunn_test = sp.posthoc_dunn(
            metric_data,
            val_col=metric,
            group_col='experiment',
            p_adjust='bonferroni'
        )
        print(f"Dunn Test Results for {metric} (Bonferroni Corrected):\n{dunn_test}")
    else:
        print("No significant differences detected in Kruskal-Wallis test.")


run_nonparametric_test(df_combined_metad_RDK_CL_filtered, metric='M_ratio')


df_agg = df_final_data1.groupby(['participant_new', 'Experiment']).agg({'corr_num': 'mean'}).reset_index()


for experiment in df_agg['Experiment'].unique():
    data = df_agg[df_agg['Experiment'] == experiment]['corr_num']
    stat, p_value = stats.shapiro(data)
    print(f'Normality for Experiment {experiment}: Statistics={stat:.4f}, p={p_value:.4f}')


data_groups = [group['corr_num'].values for _, group in df_agg.groupby('Experiment')]
levene_test = stats.levene(*data_groups)
print(f"Levene's test for homogeneity of variance: Statistic={levene_test.statistic:.4f}, p={levene_test.pvalue:.4f}")


anova_model = ols('corr_num ~ C(Experiment)', data=df_agg).fit()
anova_results = sm.stats.anova_lm(anova_model, typ=2)
print("\n### One-Way ANOVA Results ###")
print(anova_results)

from scikit_posthocs import posthoc_dunn


groups = [
    group["corr_num"].values
    for _, group in df_agg.groupby("Experiment")
]

kruskal_stat, kruskal_p = kruskal(
    *groups
)

print(
    "\n### Kruskal-Wallis H-Test Results ###"
)

print(
    f"Statistic: {kruskal_stat:.4f}, "
    f"p-value: {kruskal_p:.4e}"
)


if kruskal_p < 0.05:


    posthoc_results_holm = posthoc_dunn(
        df_agg,
        val_col="corr_num",
        group_col="Experiment",
        p_adjust="holm"
    )

    print(
        "\n### Post-Hoc Dunn's Test with Holm Correction ###"
    )

    print(
        posthoc_results_holm
    )


    posthoc_results_bonferroni = posthoc_dunn(
        df_agg,
        val_col="corr_num",
        group_col="Experiment",
        p_adjust="bonferroni"
    )

    print(
        "\n### Post-Hoc Dunn's Test with Bonferroni Correction ###"
    )

    print(
        posthoc_results_bonferroni
    )


df_agg_category = df_final_data1.groupby(['participant_new', 'Experiment', 'Category']).agg({'corr_num': 'mean'}).reset_index()


summary = df_agg_category.groupby(['Experiment', 'Category'])['corr_num'].mean().unstack()
print("\n### Summary of Mean Accuracy ###")
print(summary)


sns.boxplot(x="Experiment", y="corr_num", hue="Category", data=df_agg_category)
plt.title("Accuracy Distributions by Experiment and Category")
plt.show()


df_agg_category["Experiment"] = df_agg_category["Experiment"].astype("category")
df_agg_category["Category"] = df_agg_category["Category"].astype("category")


print("\n### Categories in Experiment ###")
print(df_agg_category['Experiment'].cat.categories)


from patsy import dmatrices

y, X = dmatrices("corr_num ~ Experiment * Category", data=df_agg_category, return_type="dataframe")

from statsmodels.api import GLM, families

model_42 = GLM(y, X, family=families.Gaussian())

result_42 = model_42.fit()
print(result_42.summary())


df_agg_category["Experiment_Category"] = (
    df_agg_category["Experiment"].astype(str) + ":" + df_agg_category["Category"].astype(str)
)


posthoc_42 = pairwise_tukeyhsd(
    df_agg_category["corr_num"],
    df_agg_category["Experiment_Category"]
)
print(posthoc_42)


from scipy import stats
import numpy as np
import pandas as pd


df_A2_density = (
    df_final_data1[
        (
            df_final_data1["Category"]
            == "density"
        )
        &
        (
            df_final_data1["Experiment"]
            .isin(
                [
                    "3-properties",
                    "4-properties"
                ]
            )
        )
    ]
    [
        [
            "participant_new",
            "Experiment",
            "corr_num"
        ]
    ]
    .dropna()
    .copy()
)


density_participant_accuracy = (
    df_A2_density
    .groupby(
        [
            "participant_new",
            "Experiment"
        ],
        observed=True
    )["corr_num"]
    .agg(
        accuracy="mean",
        n_trials="size"
    )
    .reset_index()
)


print(
    "\n============================================================"
)

print(
    "A2 - DENSITY-SPECIFIC ACCURACY"
)

print(
    "============================================================"
)


print(
    "\n--- Participants and density trials ---"
)

print(
    density_participant_accuracy
    .groupby(
        "Experiment",
        observed=True
    )
    .agg(
        n_participants=(
            "participant_new",
            "nunique"
        ),
        min_trials=(
            "n_trials",
            "min"
        ),
        median_trials=(
            "n_trials",
            "median"
        ),
        max_trials=(
            "n_trials",
            "max"
        )
    )
)


density_descriptives = (
    density_participant_accuracy
    .groupby(
        "Experiment",
        observed=True
    )["accuracy"]
    .agg(
        n="count",
        mean="mean",
        std="std",
        sem="sem"
    )
    .reset_index()
)


density_descriptives[
    "mean_percent"
] = (
    density_descriptives["mean"]
    * 100
)


density_descriptives[
    "std_percent"
] = (
    density_descriptives["std"]
    * 100
)


density_descriptives[
    "sem_percent"
] = (
    density_descriptives["sem"]
    * 100
)


print(
    "\n--- Density accuracy descriptives ---"
)

print(
    density_descriptives[
        [
            "Experiment",
            "n",
            "mean_percent",
            "std_percent",
            "sem_percent"
        ]
    ]
    .round(3)
)


density_groups = {}


for experiment in [
    "3-properties",
    "4-properties"
]:

    values = (
        density_participant_accuracy.loc[
            density_participant_accuracy[
                "Experiment"
            ] == experiment,
            "accuracy"
        ]
        .astype(float)
        .values
    )

    density_groups[
        experiment
    ] = values


    shapiro_result = (
        stats.shapiro(
            values
        )
    )


    print(
        f"\n--- {experiment} ---"
    )

    print(
        f"Shapiro-Wilk: "
        f"W = {shapiro_result.statistic:.4f}, "
        f"p = {shapiro_result.pvalue:.4f}"
    )

    print(
        f"Skewness = "
        f"{stats.skew(values, bias=False):.4f}"
    )


levene_density = stats.levene(
    density_groups["3-properties"],
    density_groups["4-properties"],
    center="mean"
)


brown_forsythe_density = stats.levene(
    density_groups["3-properties"],
    density_groups["4-properties"],
    center="median"
)


print(
    "\n--- Homogeneity of variance ---"
)

print(
    f"Levene: W = "
    f"{levene_density.statistic:.4f}, "
    f"p = {levene_density.pvalue:.4f}"
)

print(
    f"Brown-Forsythe: W = "
    f"{brown_forsythe_density.statistic:.4f}, "
    f"p = {brown_forsythe_density.pvalue:.4f}"
)


import numpy as np
import pandas as pd
from scipy import stats


density_3 = (
    density_participant_accuracy.loc[
        density_participant_accuracy["Experiment"]
        == "3-properties",
        "accuracy"
    ]
    .astype(float)
    .values
)


density_4 = (
    density_participant_accuracy.loc[
        density_participant_accuracy["Experiment"]
        == "4-properties",
        "accuracy"
    ]
    .astype(float)
    .values
)


n3 = len(density_3)
n4 = len(density_4)

mean3 = np.mean(density_3)
mean4 = np.mean(density_4)

sd3 = np.std(
    density_3,
    ddof=1
)

sd4 = np.std(
    density_4,
    ddof=1
)


welch_result = stats.ttest_ind(
    density_3,
    density_4,
    equal_var=False
)


var3 = (
    sd3 ** 2
    / n3
)

var4 = (
    sd4 ** 2
    / n4
)


welch_df = (
    (var3 + var4) ** 2
    /
    (
        (var3 ** 2) / (n3 - 1)
        +
        (var4 ** 2) / (n4 - 1)
    )
)


mean_difference = (
    mean3 - mean4
)


se_difference = np.sqrt(
    var3 + var4
)


t_critical = stats.t.ppf(
    0.975,
    df=welch_df
)


ci_lower = (
    mean_difference
    -
    t_critical * se_difference
)


ci_upper = (
    mean_difference
    +
    t_critical * se_difference
)


pooled_sd = np.sqrt(
    (
        (n3 - 1) * sd3 ** 2
        +
        (n4 - 1) * sd4 ** 2
    )
    /
    (
        n3 + n4 - 2
    )
)


cohens_d = (
    mean_difference
    /
    pooled_sd
)


J = (
    1
    -
    3
    /
    (
        4 * (n3 + n4) - 9
    )
)


hedges_g = (
    J * cohens_d
)


A2_density_results = pd.DataFrame(
    [
        {
            "group_1": "3-properties",
            "group_2": "4-properties",

            "n_group_1": n3,
            "n_group_2": n4,

            "mean_group_1": mean3,
            "mean_group_2": mean4,

            "mean_group_1_percent":
                mean3 * 100,

            "mean_group_2_percent":
                mean4 * 100,

            "difference_percent_points":
                mean_difference * 100,

            "CI95_lower_percent_points":
                ci_lower * 100,

            "CI95_upper_percent_points":
                ci_upper * 100,

            "t": welch_result.statistic,
            "df": welch_df,
            "p_value": welch_result.pvalue,

            "hedges_g": hedges_g
        }
    ]
)


print(
    "\n============================================================"
)

print(
    "A2 - DENSITY ACCURACY: 3-PROPERTIES VS 4-PROPERTIES"
)

print(
    "============================================================"
)


print(
    A2_density_results[
        [
            "group_1",
            "group_2",
            "n_group_1",
            "n_group_2",
            "mean_group_1_percent",
            "mean_group_2_percent",
            "difference_percent_points",
            "CI95_lower_percent_points",
            "CI95_upper_percent_points",
            "t",
            "df",
            "p_value",
            "hedges_g"
        ]
    ]
    .round(4)
)


import numpy as np
import pandas as pd

import rpy2.robjects as ro

from rpy2.robjects import pandas2ri

from rpy2.robjects.conversion import (
    localconverter
)

from rpy2.robjects.packages import (
    importr
)


with localconverter(
    ro.default_converter
):

    lme4 = importr(
        "lme4"
    )

    emmeans = importr(
        "emmeans"
    )


def r_run(
    code
):
    """
    Run R code inside the active default rpy2 conversion context.
    """

    with localconverter(
        ro.default_converter
    ):

        return ro.r(
            code
        )


def r_print(
    code
):
    """
    Run and print R output inside the active conversion context.
    """

    with localconverter(
        ro.default_converter
    ):

        result = ro.r(
            code
        )

    print(
        result
    )

    return result


def r_dataframe_to_pandas(
    r_object
):
    """
    Convert an R data.frame to a pandas DataFrame safely.
    """

    with localconverter(
        ro.default_converter
        + pandas2ri.converter
    ):

        result = (
            ro.conversion.rpy2py(
                r_object
            )
        )

    return pd.DataFrame(
        result
    )


def f_A3_property_accuracy_glmm(
    df,
    experiment,
    property_order,
    planned_comparisons,
    participant_col="participant_new",
    experiment_col="Experiment",
    category_col="Category",
    accuracy_col="corr_num"
):
    """
    Trial-level binomial mixed-effects analysis of working-memory
    accuracy across stimulus properties within one load condition.

    Model:
        corr_num ~ Category + (1 | participant)

    Analyses:
    1. Participant-level descriptive accuracy by property
    2. Trial-level binomial GLMM
    3. Model convergence / singularity checks
    4. Omnibus likelihood-ratio test of Category
    5. Estimated marginal probabilities for each property
    6. Planned pairwise contrasts with Holm correction

    Parameters
    ----------
    df : pandas.DataFrame
        Trial-level behavioral dataframe.

    experiment : str
        Working-memory load condition to analyze.

    property_order : list
        Property labels in the exact order to use in the model.

    planned_comparisons : dict
        Named contrast coefficient vectors corresponding to
        property_order.

    Returns
    -------
    dict
        Structured pandas outputs and the analysis dataframe.
    """


    df_model = (
        df.loc[
            df[experiment_col]
            == experiment,
            [
                participant_col,
                category_col,
                accuracy_col
            ]
        ]
        .dropna()
        .copy()
    )


    df_model = (
        df_model[
            df_model[
                category_col
            ].isin(
                property_order
            )
        ]
        .copy()
    )


    df_model[
        accuracy_col
    ] = pd.to_numeric(
        df_model[
            accuracy_col
        ],
        errors="coerce"
    )


    df_model = (
        df_model
        .dropna(
            subset=[
                accuracy_col
            ]
        )
        .copy()
    )


    df_model[
        accuracy_col
    ] = (
        df_model[
            accuracy_col
        ]
        .astype(int)
    )


    df_model[
        participant_col
    ] = (
        df_model[
            participant_col
        ]
        .astype(str)
    )


    df_model[
        category_col
    ] = (
        df_model[
            category_col
        ]
        .astype(str)
    )


    df_model_Rready = (
        df_model
        .rename(
            columns={
                participant_col:
                    "participant_id",

                category_col:
                    "Category",

                accuracy_col:
                    "corr_num"
            }
        )
        .copy()
    )


    print(
        "\n"
        + "=" * 70
    )

    print(
        f"A3 - WITHIN-CONDITION PROPERTY ACCURACY: {experiment}"
    )

    print(
        "=" * 70
    )


    print(
        "\n--- Analysis sample ---"
    )

    print(
        "Participants:",
        df_model_Rready[
            "participant_id"
        ].nunique()
    )

    print(
        "Trials:",
        len(
            df_model_Rready
        )
    )


    print(
        "\n--- Trial counts by property ---"
    )

    print(
        df_model_Rready
        .groupby(
            "Category",
            observed=True
        )
        .agg(
            n_participants=(
                "participant_id",
                "nunique"
            ),
            n_trials=(
                "corr_num",
                "size"
            )
        )
        .reindex(
            property_order
        )
    )


    subject_accuracy = (
        df_model_Rready
        .groupby(
            [
                "participant_id",
                "Category"
            ],
            observed=True
        )["corr_num"]
        .mean()
        .reset_index(
            name="accuracy"
        )
    )


    descriptive_results = (
        subject_accuracy
        .groupby(
            "Category",
            observed=True
        )["accuracy"]
        .agg(
            n="count",
            mean="mean",
            std="std",
            sem="sem"
        )
        .reset_index()
    )


    descriptive_results[
        "Category"
    ] = pd.Categorical(
        descriptive_results[
            "Category"
        ],
        categories=property_order,
        ordered=True
    )


    descriptive_results = (
        descriptive_results
        .sort_values(
            "Category"
        )
        .reset_index(
            drop=True
        )
    )


    descriptive_results[
        "mean_percent"
    ] = (
        descriptive_results[
            "mean"
        ]
        * 100
    )


    descriptive_results[
        "std_percent"
    ] = (
        descriptive_results[
            "std"
        ]
        * 100
    )


    descriptive_results[
        "sem_percent"
    ] = (
        descriptive_results[
            "sem"
        ]
        * 100
    )


    print(
        "\n--- Participant-level descriptive accuracy ---"
    )

    print(
        descriptive_results[
            [
                "Category",
                "n",
                "mean_percent",
                "std_percent",
                "sem_percent"
            ]
        ]
        .round(3)
    )


    with localconverter(
        ro.default_converter
        + pandas2ri.converter
    ):

        df_model_R = (
            ro.conversion.py2rpy(
                df_model_Rready
            )
        )


    with localconverter(
        ro.default_converter
    ):

        ro.globalenv[
            "df_A3_R"
        ] = df_model_R


    property_levels_R = (
        "c("
        +
        ", ".join(
            [
                f'"{prop}"'
                for prop
                in property_order
            ]
        )
        +
        ")"
    )


    r_run(
        f"""
        df_A3_R$Category <- factor(
            df_A3_R$Category,
            levels = {property_levels_R}
        )

        df_A3_R$participant_id <- factor(
            df_A3_R$participant_id
        )
        """
    )


    r_run(
        """
        model_A3 <- lme4::glmer(
            corr_num ~
            Category +
            (1 | participant_id),
            data = df_A3_R,
            family = binomial(
                link = "logit"
            ),
            control = lme4::glmerControl(
                optimizer = "bobyqa",
                optCtrl = list(
                    maxfun = 200000
                )
            )
        )
        """
    )


    print(
        "\n--- Full binomial GLMM ---"
    )


    r_print(
        """
        summary(
            model_A3
        )
        """
    )


    print(
        "\n--- Model diagnostics ---"
    )


    print(
        "\nSingular fit:"
    )


    r_print(
        """
        lme4::isSingular(
            model_A3,
            tol = 1e-4
        )
        """
    )


    print(
        "\nConvergence messages:"
    )


    r_print(
        """
        model_A3@optinfo$conv$lme4$messages
        """
    )


    r_run(
        """
        model_A3_null <- lme4::glmer(
            corr_num ~
            1 +
            (1 | participant_id),
            data = df_A3_R,
            family = binomial(
                link = "logit"
            ),
            control = lme4::glmerControl(
                optimizer = "bobyqa",
                optCtrl = list(
                    maxfun = 200000
                )
            )
        )
        """
    )


    print(
        "\n--- Omnibus likelihood-ratio test: Category ---"
    )


    omnibus_R = r_run(
        """
        anova(
            model_A3_null,
            model_A3,
            test = "Chisq"
        )
        """
    )


    print(
        omnibus_R
    )


    omnibus_df_R = r_run(
        """
        as.data.frame(
            anova(
                model_A3_null,
                model_A3,
                test = "Chisq"
            )
        )
        """
    )


    omnibus_df = (
        r_dataframe_to_pandas(
            omnibus_df_R
        )
    )


    r_run(
        """
        emm_A3 <- emmeans::emmeans(
            model_A3,
            ~ Category
        )
        """
    )


    emm_R = r_run(
        """
        as.data.frame(
            summary(
                emm_A3,
                type = "response",
                infer = c(
                    TRUE,
                    TRUE
                )
            )
        )
        """
    )


    emm_df = (
        r_dataframe_to_pandas(
            emm_R
        )
    )


    print(
        "\n--- Estimated marginal probabilities ---"
    )


    print(
        emm_df.round(
            4
        )
    )


    for (
        contrast_name,
        coefficients
    ) in planned_comparisons.items():

        if len(
            coefficients
        ) != len(
            property_order
        ):

            raise ValueError(
                f"Contrast '{contrast_name}' has "
                f"{len(coefficients)} coefficients, "
                f"but property_order contains "
                f"{len(property_order)} properties."
            )


    contrast_entries = []


    for (
        contrast_name,
        coefficients
    ) in planned_comparisons.items():

        coefficient_string = (
            "c("
            +
            ", ".join(
                [
                    str(
                        coefficient
                    )
                    for coefficient
                    in coefficients
                ]
            )
            +
            ")"
        )


        contrast_entries.append(
            f'"{contrast_name}" = '
            f'{coefficient_string}'
        )


    contrast_list_R = (
        "list("
        +
        ", ".join(
            contrast_entries
        )
        +
        ")"
    )


    r_run(
        f"""
        planned_A3 <- emmeans::contrast(
            emm_A3,
            method = {contrast_list_R},
            adjust = "holm"
        )
        """
    )


    contrast_R = r_run(
        """
        as.data.frame(
            summary(
                planned_A3,
                infer = c(
                    TRUE,
                    TRUE
                ),
                type = "response",
                adjust = "holm"
            )
        )
        """
    )


    contrast_df = (
        r_dataframe_to_pandas(
            contrast_R
        )
    )


    print(
        "\n--- Planned contrasts: Holm corrected ---"
    )


    print(
        contrast_df.round(
            4
        )
    )


    return {

        "analysis_data":
            df_model_Rready,

        "subject_accuracy":
            subject_accuracy,

        "descriptives":
            descriptive_results,

        "omnibus":
            omnibus_df,

        "emmeans":
            emm_df,

        "planned_contrasts":
            contrast_df
    }


A3_3properties_results = (
    f_A3_property_accuracy_glmm(
        df=df_final_data1,

        experiment=
            "3-properties",

        property_order=[
            "orientation",
            "speed",
            "density"
        ],

        planned_comparisons={

            "Density - Orientation": [
                -1,
                0,
                1
            ],

            "Density - Speed": [
                0,
                -1,
                1
            ]
        }
    )
)


A3_4properties_results = (
    f_A3_property_accuracy_glmm(
        df=df_final_data1,

        experiment=
            "4-properties",

        property_order=[
            "orientation",
            "speed",
            "density",
            "dot_size"
        ],

        planned_comparisons={

            "Density - Orientation": [
                -1,
                0,
                1,
                0
            ],

            "Density - Speed": [
                0,
                -1,
                1,
                0
            ]
        }
    )
)


import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations


participant_accuracy = (
    df_final_data1
    .groupby(
        ["participant_new", "Experiment"],
        observed=True
    )["corr_num"]
    .mean()
    .reset_index(name="accuracy")
)


def welch_tost(x, y, margin):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    n1, n2 = len(x), len(y)

    mean_diff = x.mean() - y.mean()

    v1 = x.var(ddof=1) / n1
    v2 = y.var(ddof=1) / n2

    se = np.sqrt(v1 + v2)

    df = (
        (v1 + v2) ** 2
        /
        (
            (v1 ** 2) / (n1 - 1)
            +
            (v2 ** 2) / (n2 - 1)
        )
    )


    t_lower = (
        mean_diff + margin
    ) / se

    p_lower = (
        1 - stats.t.cdf(
            t_lower,
            df
        )
    )

    t_upper = (
        mean_diff - margin
    ) / se

    p_upper = stats.t.cdf(
        t_upper,
        df
    )

    tost_p = max(
        p_lower,
        p_upper
    )


    tcrit = stats.t.ppf(
        0.95,
        df
    )

    ci_low = (
        mean_diff
        - tcrit * se
    )

    ci_high = (
        mean_diff
        + tcrit * se
    )

    return (
        mean_diff,
        ci_low,
        ci_high,
        tost_p,
        tost_p < 0.05
    )


experiment_order = [
    "1-property",
    "2-properties",
    "3-properties",
    "4-properties"
]

margins = [
    0.03,
    0.05,
    0.10
]


results = []


for g1, g2 in combinations(
    experiment_order,
    2
):

    x = (
        participant_accuracy.loc[
            participant_accuracy["Experiment"] == g1,
            "accuracy"
        ]
        .values
    )

    y = (
        participant_accuracy.loc[
            participant_accuracy["Experiment"] == g2,
            "accuracy"
        ]
        .values
    )


    for margin in margins:

        diff, ci_low, ci_high, p_tost, equivalent = (
            welch_tost(
                x,
                y,
                margin
            )
        )

        results.append(
            {
                "group_1": g1,
                "group_2": g2,
                "margin_pp": margin * 100,
                "difference_pp": diff * 100,
                "CI90_low_pp": ci_low * 100,
                "CI90_high_pp": ci_high * 100,
                "TOST_p": p_tost,
                "equivalent": equivalent
            }
        )


B1_results = pd.DataFrame(
    results
)


print(
    B1_results
    .round(3)
    .to_string(index=False)
)


density_accuracy = (
    df_final_data1[
        (df_final_data1["Category"] == "density")
        &
        (df_final_data1["Experiment"].isin([
            "3-properties",
            "4-properties"
        ]))
    ]
    .groupby(
        ["participant_new", "Experiment"],
        observed=True
    )["corr_num"]
    .mean()
    .reset_index(name="accuracy")
)


density_3 = density_accuracy.loc[
    density_accuracy["Experiment"] == "3-properties",
    "accuracy"
].values

density_4 = density_accuracy.loc[
    density_accuracy["Experiment"] == "4-properties",
    "accuracy"
].values


B2_results = []

for margin in [0.03, 0.05, 0.10]:

    diff, ci_low, ci_high, p_tost, equivalent = (
        welch_tost(
            density_3,
            density_4,
            margin
        )
    )

    B2_results.append({
        "margin_pp": margin * 100,
        "difference_pp": diff * 100,
        "CI90_low_pp": ci_low * 100,
        "CI90_high_pp": ci_high * 100,
        "TOST_p": p_tost,
        "equivalent": equivalent
    })


B2_results = pd.DataFrame(
    B2_results
)


print(
    B2_results
    .round(3)
    .to_string(index=False)
)


df_decomp = df_MRE_data3.copy()

df_decomp["signed_repulsion"] = (
    np.sign(df_decomp["angle_diff_rdk1_rdk2"])
    * df_decomp["corrected_error_distance"]
)


rows = []

for (subj, exp, angle), g in df_decomp.groupby(
    ["participant_new",
     "Experiment",
     "angle_diff_rdk1_rdk2"]
):

    freq_rep = np.mean(g["signed_repulsion"] > 0)

    rep_trials = g[g["signed_repulsion"] > 0]
    att_trials = g[g["signed_repulsion"] < 0]

    rep_mag = (
        rep_trials["signed_repulsion"].mean()
        if len(rep_trials) > 0
        else np.nan
    )

    att_mag = (
        np.abs(att_trials["signed_repulsion"]).mean()
        if len(att_trials) > 0
        else np.nan
    )

    expected_mre = (
        freq_rep * rep_mag
        - (1 - freq_rep) * att_mag
    )

    real_mre = g["signed_repulsion"].mean()

    rows.append([
        subj,
        exp,
        angle,
        freq_rep,
        rep_mag,
        att_mag,
        expected_mre,
        real_mre
    ])

df_decomp_summary = pd.DataFrame(
    rows,
    columns=[
        "participant_new",
        "Experiment",
        "angle",
        "repulsion_frequency",
        "repulsion_magnitude",
        "attraction_magnitude",
        "expected_mre",
        "real_mre"
    ]
)

corr_vars = [
    "repulsion_frequency",
    "repulsion_magnitude",
    "attraction_magnitude",
    "expected_mre",
    "real_mre"
]

df_corrs_sum = df_decomp_summary[corr_vars].corr()


import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm


df_decomp_summary["Experiment"] = df_decomp_summary["Experiment"].astype("category")
df_decomp_summary["angle"] = df_decomp_summary["angle"].astype("category")


model_frequency = smf.ols(
    "repulsion_frequency ~ "
    "C(Experiment, Treatment(reference='1-property')) * "
    "C(angle, Treatment(reference=-90.0))",
    data=df_decomp_summary
).fit()

print(model_frequency.summary())

anova_frequency = anova_lm(model_frequency, typ=3)
print(anova_frequency)

df_rep_mag = df_decomp_summary.dropna(
    subset=["repulsion_magnitude"]
)


model_rep_mag = smf.ols(
    "repulsion_magnitude ~ "
    "C(Experiment, Treatment(reference='1-property')) * "
    "C(angle, Treatment(reference=-90.0))",
    data=df_rep_mag
).fit()

print(model_rep_mag.summary())

anova_rep_mag = anova_lm(model_rep_mag, typ=3)
print(anova_rep_mag)


model_real_mre = smf.ols(
    "real_mre ~ "
    "C(Experiment, Treatment(reference='1-property')) * "
    "C(angle, Treatment(reference=-90.0))",
    data=df_decomp_summary
).fit()

print(model_real_mre.summary())

anova_real_mre = anova_lm(model_real_mre, typ=3)
print(anova_real_mre)


model_comparison = pd.DataFrame({
    "Model": [
        "Frequency",
        "Repulsion magnitude",
        "Net MRE"
    ],
    "Outcome": [
        "repulsion_frequency",
        "repulsion_magnitude",
        "real_mre"
    ],
    "N": [
        int(model_frequency.nobs),
        int(model_rep_mag.nobs),
        int(model_real_mre.nobs)
    ],
    "R2": [
        model_frequency.rsquared,
        model_rep_mag.rsquared,
        model_real_mre.rsquared
    ],
    "Adj_R2": [
        model_frequency.rsquared_adj,
        model_rep_mag.rsquared_adj,
        model_real_mre.rsquared_adj
    ],
    "AIC": [
        model_frequency.aic,
        model_rep_mag.aic,
        model_real_mre.aic
    ],
    "BIC": [
        model_frequency.bic,
        model_rep_mag.bic,
        model_real_mre.bic
    ]
})

print(model_comparison)


def f_plot_decomposition_metric(
    df,
    y_col,
    title,
    y_label,
    ylim=None,
    yticks=None,
    reference_y=None,
    legend_blank=True
):
    """
    Plot subject-level decomposition metric across angular separations
    and experiments with mean ± SEM.
    """

    df_plot = df.copy()


    grouped = df_plot.groupby(["Experiment", "angle"], observed=True)

    means_sems = (
        grouped[y_col]
        .agg(mean="mean", sem=sem)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    for experiment in experiment_order:

        group = means_sems[means_sems["Experiment"] == experiment]

        style = experiment_styles_MRE.get(
            experiment,
            {"color": "grey", "label": experiment}
        )

        ax.errorbar(
            group["angle"],
            group["mean"],
            yerr=group["sem"],
            fmt="-o",
            color=style["color"],
            label=style["label"],
            linewidth=2.5,
            markersize=8,
            capsize=5
        )


    if reference_y is not None:
        ax.axhline(
            reference_y,
            color="black",
            linestyle="--",
            linewidth=1.5,
            alpha=0.7
        )


    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_xlim(-100, 100)

    if ylim is not None:
        ax.set_ylim(ylim)

    if yticks is not None:
        ax.set_yticks(yticks)

    ax.tick_params(axis="x", labelsize=24)
    ax.tick_params(axis="y", labelsize=24)

    ax.set_xlabel("Angular Separation (°)", fontsize=20, fontweight="bold")
    ax.set_ylabel(y_label, fontsize=20, fontweight="bold")
    ax.set_title(title, fontsize=28, fontweight="bold", pad=16)


    handles, labels = ax.get_legend_handles_labels()

    if legend_blank:
        ax.legend(
            handles,
            [""] * len(handles),
            prop={"size": 20, "weight": "bold"},
            loc="upper left",
            frameon=False
        )
    else:
        ax.legend(
            handles,
            labels,
            prop={"size": 20, "weight": "bold"},
            loc="upper left",
            frameon=False
        )


    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")

    ax.tick_params(bottom=False, left=False)

    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="gainsboro")
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.show()


f_plot_decomposition_metric(
    df_decomp_summary,
    y_col="repulsion_frequency",
    title="Repulsion frequency as a function of angular separation",
    y_label="Repulsion Frequency ± SEM",
    ylim=(0.4, 0.8),
    yticks=[0.4, 0.5, 0.6, 0.7, 0.8],
    reference_y=0.5
)

f_plot_decomposition_metric(
    df_decomp_summary,
    y_col="repulsion_magnitude",
    title="Repulsion magnitude as a function of angular separation",
    y_label="Repulsion Magnitude (°) ± SEM",
    ylim=(6, 16),
    yticks=[6, 8, 10, 12, 14, 16],
    reference_y=None
)

f_plot_decomposition_metric(
    df_decomp_summary,
    y_col="attraction_magnitude",
    title="Attraction magnitude as a function of angular separation",
    y_label="Attraction Magnitude (°) ± SEM",
    ylim=(6, 16),
    yticks=[6, 8, 10, 12, 14, 16],
    reference_y=None
)

f_plot_decomposition_metric(
    df_decomp_summary,
    y_col="real_mre",
    title="Net MRE as a function of angular separation",
    y_label="Net MRE (°) ± SEM",
    ylim=(-2, 8),
    yticks=[-2, 0, 2, 4, 6, 8],
    reference_y=0
)


from statsmodels.formula.api import mixedlm

df_lme_signed = df_MRE_data3.copy()


df_lme_signed["signed_repulsion"] = (
    np.sign(df_lme_signed["angle_diff_rdk1_rdk2"].astype(float)) *
    df_lme_signed["corrected_error_distance"]
)


df_lme_signed["Experiment"] = df_lme_signed["Experiment"].astype("category")
df_lme_signed["angle_factor"] = (
    df_lme_signed["angle_diff_rdk1_rdk2"]
    .astype(float)
    .astype("category")
)
df_lme_signed["participant_new"] = df_lme_signed["participant_new"].astype("category")


print(
    df_lme_signed[
        ["angle_diff_rdk1_rdk2", "corrected_error_distance", "signed_repulsion"]
    ].sample(10, random_state=123)
)


hierarchical_lme_formula_signed = (
    "signed_repulsion ~ "
    "C(angle_factor, Treatment(reference=-90.0)) * "
    "C(Experiment, Treatment(reference='1-property'))"
)


hierarchical_model_signed = mixedlm(
    hierarchical_lme_formula_signed,
    df_lme_signed,
    groups=df_lme_signed["participant_new"],
    re_formula="1 + C(angle_factor, Treatment(reference=-90.0))"
)

hierarchical_result_signed = hierarchical_model_signed.fit(
    method="lbfgs",
    reml=True
)

print("\n### Hierarchical Mixed-Effects Model Results: Signed Repulsion ###")
print(hierarchical_result_signed.summary())


from statsmodels.formula.api import mixedlm

df_lme_signed_abs = df_MRE_data3.copy()


df_lme_signed_abs["signed_repulsion"] = (
    np.sign(
        df_lme_signed_abs["angle_diff_rdk1_rdk2"]
        .astype(float)
    )
    * df_lme_signed_abs["corrected_error_distance"]
)


df_lme_signed_abs["angle_abs"] = (
    df_lme_signed_abs["angle_diff_rdk1_rdk2"]
    .astype(float)
    .abs()
)


df_lme_signed_abs["Experiment"] = (
    df_lme_signed_abs["Experiment"]
    .astype("category")
)

df_lme_signed_abs["angle_abs_factor"] = (
    df_lme_signed_abs["angle_abs"]
    .astype("category")
)

df_lme_signed_abs["participant_new"] = (
    df_lme_signed_abs["participant_new"]
    .astype("category")
)


print(
    df_lme_signed_abs[
        [
            "angle_diff_rdk1_rdk2",
            "angle_abs",
            "corrected_error_distance",
            "signed_repulsion"
        ]
    ]
    .sample(10, random_state=123)
)


hierarchical_lme_formula_signed_abs = (
    "signed_repulsion ~ "
    "C(angle_abs_factor, Treatment(reference=30.0)) * "
    "C(Experiment, Treatment(reference='3-properties'))"
)


hierarchical_model_signed_abs = mixedlm(
    hierarchical_lme_formula_signed_abs,
    df_lme_signed_abs,
    groups=df_lme_signed_abs["participant_new"],
    re_formula=(
        "1 + "
        "C(angle_abs_factor, Treatment(reference=30.0))"
    )
)

hierarchical_result_signed_abs = (
    hierarchical_model_signed_abs.fit(
        method="lbfgs",
        reml=True
    )
)

print(
    "\n### Hierarchical Mixed-Effects Model Results: "
    "Signed Repulsion — Collapsed Angular Separation ###"
)

print(hierarchical_result_signed_abs.summary())

from scipy.stats import chi2

model_abs_full = mixedlm(
    "signed_repulsion ~ "
    "C(angle_abs_factor, Treatment(reference=30.0)) * "
    "C(Experiment, Treatment(reference='3-properties'))",
    df_lme_signed_abs,
    groups=df_lme_signed_abs["participant_new"],
    re_formula=(
        "1 + "
        "C(angle_abs_factor, Treatment(reference=30.0))"
    )
)

result_abs_full = model_abs_full.fit(
    method="lbfgs",
    reml=False
)


model_abs_no_interaction = mixedlm(
    "signed_repulsion ~ "
    "C(angle_abs_factor, Treatment(reference=30.0)) + "
    "C(Experiment, Treatment(reference='3-properties'))",
    df_lme_signed_abs,
    groups=df_lme_signed_abs["participant_new"],
    re_formula=(
        "1 + "
        "C(angle_abs_factor, Treatment(reference=30.0))"
    )
)

result_abs_no_interaction = model_abs_no_interaction.fit(
    method="lbfgs",
    reml=False
)


lr_stat = 2 * (
    result_abs_full.llf
    - result_abs_no_interaction.llf
)

df_diff = (
    result_abs_full.df_modelwc
    - result_abs_no_interaction.df_modelwc
)

p_value = chi2.sf(
    lr_stat,
    df_diff
)

print("\n### Omnibus Experiment × Angular Separation Interaction ###")
print(f"Likelihood-ratio χ² = {lr_stat:.3f}")
print(f"df = {df_diff}")
print(f"p = {p_value:.4f}")


df_MED_descriptives = (
    df_MRE_data3
    .groupby([
        "participant_new",
        "Experiment",
        "angle_diff_rdk1_rdk2"
    ])["corrected_error_distance"]
    .mean()
    .reset_index(name="mean_error_distance")
)

df_MED_summary = (
    df_MED_descriptives
    .groupby([
        "Experiment",
        "angle_diff_rdk1_rdk2"
    ])["mean_error_distance"]
    .agg(
        mean="mean",
        sem=sem,
        sd="std",
        n="count"
    )
    .reset_index()
)

print(
    df_MED_summary
    .round(3)
)


df_MED_collapsed = df_MRE_data3.copy()


df_MED_collapsed["signed_repulsion"] = (
    np.sign(
        df_MED_collapsed["angle_diff_rdk1_rdk2"]
        .astype(float)
    )
    * df_MED_collapsed["corrected_error_distance"]
)


df_MED_collapsed["angle_abs"] = (
    df_MED_collapsed["angle_diff_rdk1_rdk2"]
    .astype(float)
    .abs()
)


df_MED_collapsed_subject = (
    df_MED_collapsed
    .groupby([
        "participant_new",
        "Experiment",
        "angle_abs"
    ])["signed_repulsion"]
    .mean()
    .reset_index(name="mean_error_distance")
)


df_MED_collapsed_summary = (
    df_MED_collapsed_subject
    .groupby([
        "Experiment",
        "angle_abs"
    ])["mean_error_distance"]
    .agg(
        mean="mean",
        sem=sem,
        sd="std",
        n="count"
    )
    .reset_index()
)

print(
    df_MED_collapsed_summary
    .round(3)
)


df_prop_desc = df_MRE_data3.copy()

def adjust_angle(angle):
    return angle - 360 if angle > 180 else angle


df_prop_desc = df_prop_desc.dropna(subset=["selected_angle"])

df_prop_desc["ori_rdk2_corr"] = (
    df_prop_desc["ori_rdk2"]
    .apply(adjust_angle)
)

df_prop_desc["error_distance"] = (
    df_prop_desc["selected_angle"]
    - df_prop_desc["ori_rdk2_corr"]
)

df_prop_desc["is_repulsion"] = (
    np.sign(df_prop_desc["angle_diff_rdk1_rdk2"])
    == np.sign(df_prop_desc["error_distance"])
).astype(int)


df_prop_subject = (
    df_prop_desc
    .groupby([
        "participant_new",
        "Experiment",
        "angle_diff_rdk1_rdk2"
    ])["is_repulsion"]
    .mean()
    .reset_index(name="repulsion_proportion")
)


df_prop_summary = (
    df_prop_subject
    .groupby([
        "Experiment",
        "angle_diff_rdk1_rdk2"
    ])["repulsion_proportion"]
    .agg(
        mean="mean",
        sem=sem,
        sd="std",
        n="count"
    )
    .reset_index()
)

print(
    df_prop_summary
    .round(3)
)


import rpy2.robjects as ro

from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr


base = importr("base")
stats = importr("stats")

lme4 = importr("lme4")
lmerTest = importr("lmerTest")
emmeans = importr("emmeans")
car = importr("car")


ro.r(
    """
    options(
        contrasts = c(
            "contr.sum",
            "contr.poly"
        )
    )
    """
)


print(
    "\n--- R version ---"
)

print(
    ro.r(
        "R.version.string"
    )
)


print(
    "\n--- R packages loaded successfully ---"
)

print(
    "lme4, lmerTest, emmeans, car"
)


df_MRE_abs_subject = (
    df_lme_signed_abs
    .groupby(
        [
            "participant_new",
            "Experiment",
            "angle_abs"
        ],
        observed=True
    )
    .agg(
        mean_signed_mre=(
            "signed_repulsion",
            "mean"
        ),
        n_trials=(
            "signed_repulsion",
            "size"
        )
    )
    .reset_index()
)


df_MRE_abs_subject["participant_new"] = (
    df_MRE_abs_subject["participant_new"].astype(str)
)

df_MRE_abs_subject["Experiment"] = pd.Categorical(
    df_MRE_abs_subject["Experiment"].astype(str),
    categories=[
        "1-property",
        "2-properties",
        "3-properties",
        "4-properties"
    ]
)

df_MRE_abs_subject["AbsoluteAngle"] = pd.Categorical(
    df_MRE_abs_subject["angle_abs"].astype(int).astype(str),
    categories=["30", "60", "90"]
)


print(
    "\n--- Subject-level observations ---"
)

print(
    df_MRE_abs_subject
    .groupby(
        ["Experiment", "AbsoluteAngle"],
        observed=True
    )
    .agg(
        mean_mre=("mean_signed_mre", "mean"),
        sem_mre=("mean_signed_mre", "sem"),
        n_subjects=("participant_new", "nunique")
    )
    .round(3)
)


with localconverter(
    ro.default_converter + pandas2ri.converter
):
    df_MRE_abs_subject_R = ro.conversion.py2rpy(
        df_MRE_abs_subject
    )

ro.globalenv["df_MRE_abs_subject_R"] = df_MRE_abs_subject_R


ro.r(
    """
    df_MRE_abs_subject_R$Experiment <- factor(
        df_MRE_abs_subject_R$Experiment,
        levels=c(
            "1-property",
            "2-properties",
            "3-properties",
            "4-properties"
        )
    )

    df_MRE_abs_subject_R$AbsoluteAngle <- factor(
        df_MRE_abs_subject_R$AbsoluteAngle,
        levels=c("30", "60", "90")
    )

    df_MRE_abs_subject_R$participant_new <- factor(
        df_MRE_abs_subject_R$participant_new
    )

    model_MRE_abs_subject <- lmerTest::lmer(
        mean_signed_mre ~
            Experiment * AbsoluteAngle +
            (1 | participant_new),
        data=df_MRE_abs_subject_R,
        REML=TRUE
    )
    """
)


print(
    "\n--- Subject-level LMM summary ---"
)

print(
    ro.r("summary(model_MRE_abs_subject)")
)


print(
    "\n--- Type III omnibus tests (Kenward-Roger) ---"
)

print(
    ro.r(
        """
        car::Anova(
            model_MRE_abs_subject,
            type=3,
            test.statistic="F"
        )
        """
    )
)


print("\n--- Singular fit ---")

print(
    ro.r(
        "lme4::isSingular(model_MRE_abs_subject)"
    )
)

print("\n--- Convergence messages ---")

print(
    ro.r(
        "model_MRE_abs_subject@optinfo$conv$lme4$messages"
    )
)


from statsmodels.formula.api import mixedlm
from statsmodels.tools.sm_exceptions import ConvergenceWarning
import warnings
warnings.simplefilter("ignore", ConvergenceWarning)


df_MRE_proportion = (
    df_MRE_data3
    .groupby(['participant_new', 'Experiment', 'angle_diff_rdk1_rdk2'])
    .apply(lambda sub: pd.Series({
        'repulsion_proportion': (sub['effect'] == 'Motion repulsion').mean()
    }))
    .reset_index()
)


df_MRE_proportion = df_MRE_proportion.dropna(subset=['repulsion_proportion'])


df_MRE_proportion['Experiment'] = df_MRE_proportion['Experiment'].astype('category')
df_MRE_proportion['angle_diff_rdk1_rdk2'] = df_MRE_proportion['angle_diff_rdk1_rdk2'].astype('category')
df_MRE_proportion['participant_new'] = df_MRE_proportion['participant_new'].astype('category')


hiearchical_lme_formula = (
    "repulsion_proportion ~ angle_diff_rdk1_rdk2 * C(Experiment, Treatment(reference='1-property'))"
)


hierarchical_model = mixedlm(
    hiearchical_lme_formula,
    df_MRE_proportion,
    groups=df_MRE_proportion["participant_new"],
    re_formula="1 + angle_diff_rdk1_rdk2"
)
hierarchical_result = hierarchical_model.fit()


print("\n### Hierarchical Mixed-Effects Model Results ###")
print(hierarchical_result.summary())


for angle in df_MRE_proportion["angle_diff_rdk1_rdk2"].unique():
    print(f"\n### Post-Hoc Comparisons for Angle: {angle} ###")
    df_angle_specific = df_MRE_proportion[df_MRE_proportion["angle_diff_rdk1_rdk2"] == angle]

    if df_angle_specific["Experiment"].nunique() > 1:
        posthoc_angle = pairwise_tukeyhsd(
            endog=df_angle_specific["repulsion_proportion"],
            groups=df_angle_specific["Experiment"]
        )
        print(posthoc_angle)
        posthoc_angle.plot_simultaneous(ylabel="Experiment", xlabel="Mean Difference")
        plt.title(f"Post-Hoc Comparisons for Angle: {angle}")
        plt.show()
    else:
        print(f"Not enough groups for post-hoc comparisons at {angle} degrees.")


df_MRE_proportion_abs = df_MRE_data3.copy()


df_MRE_proportion_abs["AbsoluteAngle"] = (
    df_MRE_proportion_abs[
        "angle_diff_rdk1_rdk2"
    ]
    .astype(float)
    .abs()
    .astype(int)
    .astype(str)
)


df_MRE_proportion_abs["is_repulsion"] = (
    df_MRE_proportion_abs["effect"]
    == "Motion repulsion"
).astype(int)


df_MRE_proportion_abs_subject = (
    df_MRE_proportion_abs
    .groupby(
        [
            "participant_new",
            "Experiment",
            "AbsoluteAngle"
        ],
        observed=True
    )
    .agg(
        repulsion_proportion=(
            "is_repulsion",
            "mean"
        ),
        n_trials=(
            "is_repulsion",
            "size"
        )
    )
    .reset_index()
)


df_MRE_proportion_abs_subject["participant_new"] = (
    df_MRE_proportion_abs_subject[
        "participant_new"
    ].astype(str)
)


df_MRE_proportion_abs_subject["Experiment"] = (
    pd.Categorical(
        df_MRE_proportion_abs_subject[
            "Experiment"
        ].astype(str),
        categories=[
            "1-property",
            "2-properties",
            "3-properties",
            "4-properties"
        ]
    )
)


df_MRE_proportion_abs_subject["AbsoluteAngle"] = (
    pd.Categorical(
        df_MRE_proportion_abs_subject[
            "AbsoluteAngle"
        ],
        categories=[
            "30",
            "60",
            "90"
        ]
    )
)


print(
    "\n--- Subject-level repulsion proportions ---"
)

print(
    df_MRE_proportion_abs_subject
    .groupby(
        [
            "Experiment",
            "AbsoluteAngle"
        ],
        observed=True
    )
    .agg(
        mean_proportion=(
            "repulsion_proportion",
            "mean"
        ),
        sem_proportion=(
            "repulsion_proportion",
            "sem"
        ),
        n_subjects=(
            "participant_new",
            "nunique"
        )
    )
    .round(4)
)


print(
    "\n--- Number of participants ---"
)

print(
    df_MRE_proportion_abs_subject[
        "participant_new"
    ].nunique()
)


print(
    "\n--- Number of subject-level observations ---"
)

print(
    len(df_MRE_proportion_abs_subject)
)


with localconverter(
    ro.default_converter
    + pandas2ri.converter
):

    df_MRE_proportion_abs_R = (
        ro.conversion.py2rpy(
            df_MRE_proportion_abs_subject
        )
    )


ro.globalenv[
    "df_MRE_proportion_abs_R"
] = df_MRE_proportion_abs_R


ro.r(
    """
    df_MRE_proportion_abs_R$Experiment <- factor(
        df_MRE_proportion_abs_R$Experiment,
        levels = c(
            "1-property",
            "2-properties",
            "3-properties",
            "4-properties"
        )
    )

    df_MRE_proportion_abs_R$AbsoluteAngle <- factor(
        df_MRE_proportion_abs_R$AbsoluteAngle,
        levels = c(
            "30",
            "60",
            "90"
        )
    )

    df_MRE_proportion_abs_R$participant_new <- factor(
        df_MRE_proportion_abs_R$participant_new
    )


    # Sum-to-zero contrasts for Type III tests

    contrasts(
        df_MRE_proportion_abs_R$Experiment
    ) <- contr.sum(4)

    contrasts(
        df_MRE_proportion_abs_R$AbsoluteAngle
    ) <- contr.sum(3)


    # Fit LMM

    model_MRE_proportion_abs <- lmerTest::lmer(
        repulsion_proportion ~
            Experiment * AbsoluteAngle +
            (1 | participant_new),
        data = df_MRE_proportion_abs_R,
        REML = TRUE
    )
    """
)


print(
    "\n--- Subject-level LMM: Repulsion proportion ---"
)

print(
    ro.r(
        "summary(model_MRE_proportion_abs)"
    )
)


print(
    "\n--- Type III omnibus tests (Kenward-Roger) ---"
)

print(
    ro.r(
        """
        car::Anova(
            model_MRE_proportion_abs,
            type = 3,
            test.statistic = "F"
        )
        """
    )
)


print(
    "\n--- Singular fit ---"
)

print(
    ro.r(
        """
        lme4::isSingular(
            model_MRE_proportion_abs,
            tol = 1e-4
        )
        """
    )
)


print(
    "\n--- Convergence messages ---"
)

print(
    ro.r(
        """
        model_MRE_proportion_abs@
        optinfo$conv$lme4$messages
        """
    )
)


ro.r(
    """
    emm_MRE_proportion_abs <- emmeans::emmeans(
        model_MRE_proportion_abs,
        ~ Experiment
    )
    """
)


print(
    "\n--- Estimated repulsion proportions by cognitive load ---"
)

print(
    ro.r(
        "emm_MRE_proportion_abs"
    )
)


import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

df_logit = df_MRE_data3.copy()


df_logit["repulsion_binary"] = (
    df_logit["effect"] == "Motion repulsion"
).astype(int)


df_logit["angle_factor"] = (
    df_logit["angle_diff_rdk1_rdk2"]
    .astype(str)
    .astype("category")
)

df_logit["Experiment"] = df_logit["Experiment"].astype("category")
df_logit["participant_new"] = df_logit["participant_new"].astype("category")


print(df_logit["repulsion_binary"].value_counts())
print(df_logit["repulsion_binary"].mean())


logit_model = smf.glm(
    formula=(
        "repulsion_binary ~ "
        "C(Experiment, Treatment(reference='1-property')) * "
        "C(angle_factor, Treatment(reference='-90.0'))"
    ),
    data=df_logit,
    family=sm.families.Binomial()
)


logit_result_clustered = logit_model.fit(
    cov_type="cluster",
    cov_kwds={"groups": df_logit["participant_new"]}
)

print(logit_result_clustered.summary())

print(logit_result_clustered.summary())


odds_ratios = pd.DataFrame({
    "coef_log_odds": logit_result_clustered.params,
    "odds_ratio": np.exp(logit_result_clustered.params),
    "ci_low": np.exp(logit_result_clustered.conf_int()[0]),
    "ci_high": np.exp(logit_result_clustered.conf_int()[1]),
    "p_value": logit_result_clustered.pvalues
})

print(odds_ratios)


def f_plot_logistic_predicted_probabilities(
    logit_result,
    title="Predicted probability of repulsion",
    legend_blank=True
):
    """
    Plot predicted probabilities from logistic regression across angular separation
    and experiment, using the same style as previous MRE plots.
    """


    pred_grid = pd.DataFrame([
        {"Experiment": exp, "angle_factor": str(angle)}
        for exp in experiment_order
        for angle in [-90.0, -60.0, -30.0, 30.0, 60.0, 90.0]
    ])

    pred_grid["Experiment"] = pd.Categorical(
        pred_grid["Experiment"],
        categories=experiment_order
    )

    pred_grid["angle_factor"] = pd.Categorical(
        pred_grid["angle_factor"],
        categories=["-90.0", "-60.0", "-30.0", "30.0", "60.0", "90.0"]
    )


    pred = logit_result.get_prediction(pred_grid).summary_frame()

    pred_grid["pred_prob"] = pred["mean"]
    pred_grid["ci_low"] = pred["mean_ci_lower"]
    pred_grid["ci_high"] = pred["mean_ci_upper"]

    pred_grid["angle_numeric"] = pred_grid["angle_factor"].astype(float)


    fig, ax = plt.subplots(figsize=(12, 6))

    for experiment in experiment_order:

        group = pred_grid[pred_grid["Experiment"] == experiment]

        style = experiment_styles_MRE.get(
            experiment,
            {"color": "grey", "label": experiment}
        )

        yerr = np.vstack([
            group["pred_prob"] - group["ci_low"],
            group["ci_high"] - group["pred_prob"]
        ])

        ax.errorbar(
            group["angle_numeric"],
            group["pred_prob"],
            yerr=yerr,
            fmt="-o",
            color=style["color"],
            label=style["label"],
            linewidth=2.5,
            markersize=8,
            capsize=5
        )


    ax.axhline(
        0.5,
        color="red",
        linestyle="--",
        linewidth=1.5,
        alpha=0.8
    )


    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_xlim(-100, 100)

    ax.set_ylim(0.4, 0.8)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8])

    ax.tick_params(axis="x", labelsize=24)
    ax.tick_params(axis="y", labelsize=24)

    ax.set_xlabel("Angular Separation (°)", fontsize=20, fontweight="bold")
    ax.set_ylabel("Predicted Probability of Repulsion", fontsize=20, fontweight="bold")
    ax.set_title(title, fontsize=28, fontweight="bold", pad=16)


    handles, labels = ax.get_legend_handles_labels()

    if legend_blank:
        ax.legend(
            handles,
            [""] * len(handles),
            prop={"size": 20, "weight": "bold"},
            loc="upper left",
            frameon=False
        )
    else:
        ax.legend(
            handles,
            labels,
            prop={"size": 20, "weight": "bold"},
            loc="upper left",
            frameon=False
        )


    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")

    ax.tick_params(bottom=False, left=False)

    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="gainsboro")
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.show()

    return pred_grid


predicted_probs_logit = f_plot_logistic_predicted_probabilities(
    logit_result_clustered,
    title="Predicted probability of repulsion across experiments",
    legend_blank=True
)


import pandas as pd
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr

lme4 = importr("lme4")
lmerTest = importr("lmerTest")
emmeans = importr(
    "emmeans"
)


df_MRE_precision_experiment = (
    df_MRE_data3
    .groupby(
        [
            "participant_new",
            "Experiment",
            "angle_diff_rdk1_rdk2"
        ],
        observed=True
    )
    .agg(
        error_sd=(
            "corrected_error_distance",
            "std"
        ),
        n_trials=(
            "corrected_error_distance",
            "size"
        )
    )
    .reset_index()
)


df_MRE_precision_experiment = (
    df_MRE_precision_experiment
    .dropna(
        subset=[
            "error_sd"
        ]
    )
    .copy()
)


df_MRE_precision_experiment["signed_angle"] = (
    df_MRE_precision_experiment[
        "angle_diff_rdk1_rdk2"
    ]
    .astype(int)
    .astype(str)
)


df_MRE_precision_experiment["signed_angle"] = pd.Categorical(
    df_MRE_precision_experiment["signed_angle"],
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


df_MRE_precision_experiment["Experiment"] = pd.Categorical(
    df_MRE_precision_experiment["Experiment"],
    categories=[
        "1-property",
        "2-properties",
        "3-properties",
        "4-properties"
    ],
    ordered=False
)


df_MRE_precision_experiment["participant_new"] = (
    df_MRE_precision_experiment[
        "participant_new"
    ]
    .astype(str)
)


print(
    "\n--- Subject-level precision dataset: Experiment analysis ---"
)

print(
    df_MRE_precision_experiment
    .head()
)

print(
    "\nNumber of participants:",
    df_MRE_precision_experiment[
        "participant_new"
    ].nunique()
)


with localconverter(
    ro.default_converter
    + pandas2ri.converter
):

    r_df_MRE_precision_experiment = (
        ro.conversion.py2rpy(
            df_MRE_precision_experiment
        )
    )


ro.globalenv[
    "df_MRE_precision_experiment"
] = r_df_MRE_precision_experiment


ro.r(
    """
    model_MRE_precision_experiment <- lmer(
        error_sd ~
        Experiment * signed_angle +
        (1 | participant_new),
        data = df_MRE_precision_experiment,
        REML = TRUE
    )
    """
)


print(
    "\n--- LMM: Precision ~ Experiment × Signed Angle ---"
)

print(
    ro.r(
        "summary(model_MRE_precision_experiment)"
    )
)


print(
    "\n--- Omnibus tests: Experiment × Signed Angle ---"
)

print(
    ro.r(
        "anova(model_MRE_precision_experiment, type = 3)"
    )
)


print(
    "\n--- Estimated marginal means: Signed Angle ---"
)

print(
    ro.r(
        """
        emmeans_MRE_precision_angle <- emmeans(
            model_MRE_precision_experiment,
            ~ signed_angle
        )

        emmeans_MRE_precision_angle
        """
    )
)


print(
    "\n--- Pairwise comparisons: Signed Angle ---"
)

print(
    ro.r(
        """
        pairs(
            emmeans_MRE_precision_angle,
            adjust = "tukey"
        )
        """
    )
)


print(
    "\n--- Estimated marginal means: Experiment ---"
)

print(
    ro.r(
        """
        emmeans_MRE_precision_experiment <- emmeans(
            model_MRE_precision_experiment,
            ~ Experiment
        )

        emmeans_MRE_precision_experiment
        """
    )
)


print(
    "\n--- Pairwise comparisons: Experiment ---"
)

print(
    ro.r(
        """
        pairs(
            emmeans_MRE_precision_experiment,
            adjust = "tukey"
        )
        """
    )
)

print(
    "\n--- 4-properties vs average of other conditions ---"
)

print(
    ro.r(
        """
        contrast(
            emmeans_MRE_precision_experiment,
            method = list(
                "4-properties vs others" =
                c(-1/3, -1/3, -1/3, 1)
            )
        )
        """
    )
)


df_MRE_precision_effect = (
    precision_effect_results[
        "subject_sds"
    ]
    .copy()
)


df_MRE_precision_effect["signed_angle"] = (
    df_MRE_precision_effect[
        "angle_diff_rdk1_rdk2"
    ]
    .astype(int)
    .astype(str)
)


df_MRE_precision_effect["signed_angle"] = pd.Categorical(
    df_MRE_precision_effect["signed_angle"],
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


df_MRE_precision_effect["effect"] = pd.Categorical(
    df_MRE_precision_effect["effect"],
    categories=[
        "Motion attraction",
        "Motion repulsion"
    ],
    ordered=False
)


df_MRE_precision_effect["Experiment"] = pd.Categorical(
    df_MRE_precision_effect["Experiment"],
    categories=[
        "1-property",
        "2-properties",
        "3-properties",
        "4-properties"
    ],
    ordered=False
)


df_MRE_precision_effect["participant_new"] = (
    df_MRE_precision_effect[
        "participant_new"
    ]
    .astype(str)
)


print(
    "\n--- Subject-level precision dataset: Repulsion vs Attraction ---"
)

print(
    df_MRE_precision_effect.head()
)

print(
    "\nNumber of participants:",
    df_MRE_precision_effect[
        "participant_new"
    ].nunique()
)


with localconverter(
    ro.default_converter
    + pandas2ri.converter
):

    r_df_MRE_precision_effect = (
        ro.conversion.py2rpy(
            df_MRE_precision_effect
        )
    )


ro.globalenv[
    "df_MRE_precision_effect"
] = r_df_MRE_precision_effect


ro.r(
    """
    model_MRE_precision_effect <- lmer(
        sd_error_distance ~
        effect * signed_angle * Experiment +
        (1 | participant_new),
        data = df_MRE_precision_effect,
        REML = TRUE
    )
    """
)


print(
    "\n--- LMM: Precision ~ Effect × Signed Angle × Experiment ---"
)

print(
    ro.r(
        "summary(model_MRE_precision_effect)"
    )
)


print(
    "\n--- Omnibus tests ---"
)

print(
    ro.r(
        "anova(model_MRE_precision_effect, type = 3)"
    )
)


print(
    "\n--- Repulsion vs Attraction within each signed angle ---"
)

print(
    ro.r(
        """
        emm_effect_by_angle <- emmeans(
            model_MRE_precision_effect,
            ~ effect * signed_angle
        )

        effect_contrasts_by_angle <- contrast(
            emm_effect_by_angle,
            method = "revpairwise",
            by = "signed_angle"
        )

        test(
            effect_contrasts_by_angle,
            by = NULL,
            adjust = "holm"
        )
        """
    )
)


print(
    "\n--- Signed Angle within each Trial Type ---"
)

print(
    ro.r(
        """
        emmeans_precision_angle_effect <- emmeans(
            model_MRE_precision_effect,
            ~ signed_angle | effect
        )

        pairs(
            emmeans_precision_angle_effect,
            adjust = "tukey"
        )
        """
    )
)


df_MRE_magnitude_effect = df_MRE_data3.copy()


df_MRE_magnitude_effect["signed_repulsion"] = (
    np.sign(
        df_MRE_magnitude_effect[
            "angle_diff_rdk1_rdk2"
        ].astype(float)
    )
    * df_MRE_magnitude_effect[
        "corrected_error_distance"
    ]
)


df_MRE_magnitude_effect["effect"] = np.select(
    [
        df_MRE_magnitude_effect["signed_repulsion"] > 0,
        df_MRE_magnitude_effect["signed_repulsion"] < 0
    ],
    [
        "Motion repulsion",
        "Motion attraction"
    ],
    default=np.nan
)


df_MRE_magnitude_effect = (
    df_MRE_magnitude_effect
    .dropna(
        subset=[
            "effect",
            "signed_repulsion"
        ]
    )
    .copy()
)


df_MRE_magnitude_effect["displacement_magnitude"] = (
    df_MRE_magnitude_effect[
        "signed_repulsion"
    ].abs()
)


df_MRE_magnitude_effect["signed_angle"] = (
    df_MRE_magnitude_effect[
        "angle_diff_rdk1_rdk2"
    ]
    .astype(int)
    .astype(str)
)


df_MRE_magnitude_effect["signed_angle"] = pd.Categorical(
    df_MRE_magnitude_effect["signed_angle"],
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


df_MRE_magnitude_effect["effect"] = pd.Categorical(
    df_MRE_magnitude_effect["effect"],
    categories=[
        "Motion attraction",
        "Motion repulsion"
    ],
    ordered=False
)


df_MRE_magnitude_effect["Experiment"] = pd.Categorical(
    df_MRE_magnitude_effect["Experiment"],
    categories=[
        "1-property",
        "2-properties",
        "3-properties",
        "4-properties"
    ],
    ordered=False
)


df_MRE_magnitude_effect["participant_new"] = (
    df_MRE_magnitude_effect[
        "participant_new"
    ]
    .astype(str)
)


print(
    "\n--- Trial-level displacement magnitude dataset ---"
)

print(
    df_MRE_magnitude_effect[
        [
            "participant_new",
            "Experiment",
            "signed_angle",
            "effect",
            "signed_repulsion",
            "displacement_magnitude"
        ]
    ]
    .head()
)


with localconverter(
    ro.default_converter
    + pandas2ri.converter
):

    r_df_MRE_magnitude_effect = (
        ro.conversion.py2rpy(
            df_MRE_magnitude_effect
        )
    )


ro.globalenv[
    "df_MRE_magnitude_effect"
] = r_df_MRE_magnitude_effect


ro.r(
    """
    model_MRE_magnitude_effect <- lmer(
        displacement_magnitude ~
        effect * signed_angle * Experiment +
        (1 | participant_new),
        data = df_MRE_magnitude_effect,
        REML = TRUE
    )
    """
)


print(
    "\n--- LMM: Magnitude ~ Effect × Signed Angle × Experiment ---"
)

print(
    ro.r(
        "summary(model_MRE_magnitude_effect)"
    )
)


print(
    "\n--- Omnibus tests ---"
)

print(
    ro.r(
        "anova(model_MRE_magnitude_effect, type = 3)"
    )
)

print(
    "\n--- Repulsion vs Attraction magnitude within each signed angle ---"
)

print(
    ro.r(
        """
        emm_MRE_magnitude <- emmeans(
            model_MRE_magnitude_effect,
            ~ effect * signed_angle
        )

        magnitude_effect_contrasts <- contrast(
            emm_MRE_magnitude,
            method = "revpairwise",
            by = "signed_angle"
        )

        test(
            magnitude_effect_contrasts,
            by = NULL,
            adjust = "holm"
        )
        """
    )
)

print(
    "\n--- Trial Type × Signed Angle within each Experiment ---"
)

print(
    ro.r(
        """
        joint_tests(
            model_MRE_magnitude_effect,
            by = "Experiment"
        )
        """
    )
)


print(
    "\n--- Repulsion vs Attraction magnitude within Angle × Experiment ---"
)

print(
    ro.r(
        """
        emm_MRE_magnitude_experiment <- emmeans(
            model_MRE_magnitude_effect,
            ~ effect | signed_angle * Experiment
        )

        magnitude_contrasts_experiment <- contrast(
            emm_MRE_magnitude_experiment,
            method = "revpairwise"
        )

        test(
            magnitude_contrasts_experiment,
            by = "Experiment",
            adjust = "holm"
        )
        """
    )
)


print(
    "\n--- Experiment differences in Repulsion - Attraction magnitude "
    "within each Signed Angle ---"
)

print(
    ro.r(
        """
        # Estimated means for Trial Type × Experiment within each angle
        emm_MRE_magnitude_interaction <- emmeans(
            model_MRE_magnitude_effect,
            ~ effect * Experiment | signed_angle
        )

        # Difference-in-differences:
        # (Repulsion - Attraction) difference compared across experiments
        MRE_magnitude_experiment_contrasts <- contrast(
            emm_MRE_magnitude_interaction,
            interaction = c(
                "revpairwise",
                "pairwise"
            ),
            by = "signed_angle"
        )

        # Six experiment comparisons are performed within each angle
        test(
            MRE_magnitude_experiment_contrasts,
            by = "signed_angle",
            adjust = "holm"
        )
        """
    )
)


df_ratios = (
    df_MRE_data3.groupby(['participant_new', 'Experiment', 'angle_diff_rdk1_rdk2'])
    .apply(lambda sub: pd.Series({
        'repulsion_count': (sub['effect'] == 'Motion repulsion').sum(),
        'attraction_count': (sub['effect'] == 'Motion attraction').sum()
    }))
    .reset_index()
)


df_ratios['repulsion_attraction_ratio'] = (
    df_ratios['repulsion_count'] / (df_ratios['attraction_count'] + 1e-6)
)


df_ratios = df_ratios[df_ratios['repulsion_attraction_ratio'].notna()]


df_ratios['Experiment'] = df_ratios['Experiment'].astype('category')
df_ratios['angle_diff_rdk1_rdk2'] = df_ratios['angle_diff_rdk1_rdk2'].astype('category')
df_ratios['participant_new'] = df_ratios['participant_new'].astype('category')


lme_formula_ratios = "repulsion_attraction_ratio ~ angle_diff_rdk1_rdk2 * C(Experiment, Treatment(reference='1-property'))"


model_ratios = mixedlm(
    lme_formula_ratios,
    df_ratios,
    groups=df_ratios["participant_new"]
)
result_ratios = model_ratios.fit()


print("\n### Mixed Linear Model Results for Repulsion/Attraction Ratio ###")
print(result_ratios.summary())


for angle in df_ratios['angle_diff_rdk1_rdk2'].unique():
    print(f"\n### Post-Hoc Comparisons for Angle: {angle} ###")
    df_angle_specific = df_ratios[df_ratios['angle_diff_rdk1_rdk2'] == angle]

    if df_angle_specific["Experiment"].nunique() > 1:
        posthoc_angle = pairwise_tukeyhsd(
            endog=df_angle_specific["repulsion_attraction_ratio"],
            groups=df_angle_specific["Experiment"]
        )
        print(posthoc_angle)
        posthoc_angle.plot_simultaneous(ylabel="Experiment", xlabel="Mean Difference")
        plt.title(f"Post-Hoc Comparisons for Angle: {angle}")
        plt.show()
    else:
        print(f"Not enough groups for post-hoc comparisons at {angle} degrees.")


df_MRE_data3['angle_diff_rdk1_rdk2'] = pd.to_numeric(df_MRE_data3['angle_diff_rdk1_rdk2'], errors='coerce')
df_MRE_data3['absolute_angle'] = df_MRE_data3['angle_diff_rdk1_rdk2'].abs()


df_MRE_data3['abs_corrected_error_distance'] = df_MRE_data3['corrected_error_distance'].abs()


df_MRE_data3['Experiment'] = df_MRE_data3['Experiment'].astype('category')
df_MRE_data3['participant_new'] = df_MRE_data3['participant_new'].astype('category')
df_MRE_data3['absolute_angle'] = df_MRE_data3['absolute_angle'].astype('category')


lme_formula_abs = "abs_corrected_error_distance ~ C(absolute_angle, Treatment(reference=90.0)) * C(Experiment, Treatment(reference='1-property'))"


model_lme_abs = mixedlm(
    lme_formula_abs,
    df_MRE_data3,
    groups=df_MRE_data3["participant_new"]
)
result_lme_abs = model_lme_abs.fit()


print("\n### Mixed Linear Model Results (Absolute Corrected Error Distance) ###")
print(result_lme_abs.summary())


unique_absolute_angles = df_MRE_data3["absolute_angle"].unique()
for angle in unique_absolute_angles:
    print(f"\n### Post-Hoc Comparisons for Absolute Angle: {angle} ###")
    df_angle_specific = df_MRE_data3[df_MRE_data3["absolute_angle"] == angle]

    if df_angle_specific["Experiment"].nunique() > 1:
        posthoc_angle = pairwise_tukeyhsd(
            endog=df_angle_specific["abs_corrected_error_distance"],
            groups=df_angle_specific["Experiment"]
        )
        print(posthoc_angle)
        posthoc_angle.plot_simultaneous(ylabel="Experiment", xlabel="Mean Difference")
        plt.title(f"Post-Hoc Comparisons for Absolute Angle: {angle}")
        plt.show()
    else:
        print(f"Not enough groups for post-hoc comparisons at angle {angle}.")


from scipy.stats import anderson_ksamp

cond1 = df_MRE_data3[
    (df_MRE_data3['Experiment']=='1-property') &
    (df_MRE_data3['angle_diff_rdk1_rdk2']==30)
]['corrected_error_distance']

cond2 = df_MRE_data3[
    (df_MRE_data3['Experiment']=='4-properties') &
    (df_MRE_data3['angle_diff_rdk1_rdk2']==30)
]['corrected_error_distance']

result = anderson_ksamp([cond1, cond2])

print(result)


df_lmm = df_MRE_data3.copy()

df_lmm = df_lmm.dropna(
    subset=[
        'corrected_error_distance',
        'participant_new',
        'Experiment',
        'angle_diff_rdk1_rdk2'
    ]
)

df_lmm['Experiment'] = df_lmm['Experiment'].astype('category')

df_lmm['angle_factor'] = (
    df_lmm['angle_diff_rdk1_rdk2']
    .astype(str)
    .astype('category')
)


import statsmodels.formula.api as smf

model = smf.mixedlm(
    "corrected_error_distance ~ Experiment * angle_factor",
    data=df_lmm,
    groups=df_lmm["participant_new"]
)

result = model.fit(method="lbfgs")

print(result.summary())


print(result.aic)
print(result.bic)


subject_means = (
    df_lmm
    .groupby('participant_new')
    ['corrected_error_distance']
    .mean()
)

print(subject_means.describe())

subject_means.hist(bins=20)
plt.show()


df_lmm["signed_repulsion"] = (
    np.sign(df_lmm["angle_diff_rdk1_rdk2"])
    * df_lmm["corrected_error_distance"]
)

mixed_model = smf.mixedlm(
    "signed_repulsion ~ Experiment * angle_factor",
    data=df_lmm,
    groups=df_lmm["participant_new"]
)


print(df_lmm["signed_repulsion"].describe())
print(df_lmm["corrected_error_distance"].describe())


cols_to_check = [
    "participant_new",
    "Experiment",
    "angle_diff_rdk1_rdk2",
    "corrected_error_distance",
    "signed_repulsion"
]

print(
    df_lmm[cols_to_check]
    .sample(20, random_state=123)
)

result = mixed_model.fit(method="lbfgs")
print(result.summary())


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


summary_stats = (
    df_MRE_data3.groupby(['absolute_angle', 'Experiment'])
    .agg(mean_abs_corrected_error=('abs_corrected_error_distance', 'mean'),
         sem_abs_corrected_error=('abs_corrected_error_distance', 'sem'))
    .reset_index()
)


summary_stats['absolute_angle'] = summary_stats['absolute_angle'].astype(float)


summary_stats = summary_stats.sort_values(by='absolute_angle')


plt.figure(figsize=(12, 8))
sns.lineplot(
    data=summary_stats,
    x='absolute_angle',
    y='mean_abs_corrected_error',
    hue='Experiment',
    marker='o',
    ci=None
)


for experiment in summary_stats['Experiment'].unique():
    subset = summary_stats[summary_stats['Experiment'] == experiment]
    plt.errorbar(
        x=subset['absolute_angle'],
        y=subset['mean_abs_corrected_error'],
        yerr=subset['sem_abs_corrected_error'],
        fmt='none',
        capsize=5,
        color=sns.color_palette()[list(summary_stats['Experiment'].unique()).index(experiment)]
    )


plt.title('Mean Absolute Corrected Error Distance Across Absolute Angles and Experiments', fontsize=16, fontweight='bold')
plt.xlabel('Absolute Angular Separation (°)', fontsize=14)
plt.ylabel('Mean Absolute Corrected Error Distance', fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.axhline(0, color='gray', linestyle='--', linewidth=1)
plt.legend(title='Experiment', fontsize=12)
plt.tight_layout()
plt.show()


df_participant_comparison = (
    df_final_data3[
        ["participant", "participant_new"]
    ]
    .drop_duplicates()
    .sort_values(
        "participant_new"
    )
    .reset_index(drop=True)
)


print("\n" + "=" * 60)
print("PARTICIPANT COMPARISON - df_final_data3")
print("=" * 60)

print(
    "Number of unique original participants:",
    df_final_data3["participant"].nunique()
)

print(
    "Number of unique new participants:",
    df_final_data3["participant_new"].nunique()
)

print(
    "\nOriginal vs New Participant IDs:"
)

print(
    df_participant_comparison.to_string(
        index=False
    )
)



