"""S1 restricted-input adapters from the original load analysis.

Provide the harmonized comparison cohort and approved implementations of
trials2counts and fit_meta_d_MLE. The public direction table is insufficient.
"""
import numpy as np
import pandas as pd

def f_pre_process_rdkdata(dataframe):

    # Step 1: Refined group assignment based on category, experiment, and options
    def f_refined_group_assignment(row):
        category = row['Category']
        experiment = row['Experiment']
        options_set = tuple([opt[:3].lower() for opt in row['options_shown'].split()])  # Use tuple to preserve order
        return category, experiment, options_set
    
    # Applying the function to create the needed columns (Category_Group, Experiment_Group, and Options_Set)
    dataframe[['Category_Group', 'Experiment_Group', 'Options_Set']] = dataframe.apply(f_refined_group_assignment, axis=1, result_type='expand')

    # Step 2: Generate stimuli based on the experiment and category
    def f_generate_stimuli(row):
        experiment = row['Experiment_Group']
        category = row['Category_Group']
        Exp_condition = row['Exp_condition']
        options_set = row['Options_Set']

        # Discriminating between experiments based on experiment_order
        if experiment == '1-property':
            if Exp_condition == 'c_orientation':
                if options_set == ('yes', 'no'):
                    return 0  # Yes-no
                elif options_set == ('no', 'yes'):
                    return 1  # No-Yes
            if Exp_condition == 'nc_orientation':
                if options_set == ('no', 'yes'):
                    return 0  # No-Yes
                elif options_set == ('yes', 'no'):
                    return 1  # Yes-no
        elif experiment == '2-properties':
            if category == 'orientation':
                if options_set == ('ori', 'spe'):
                    return 0  # Orientation-Speed
                elif options_set == ('spe', 'ori'):
                    return 1  # Speed-Orientation
            elif category == 'speed':
                if options_set == ('spe', 'ori'):
                    return 0  # Speed-Orientation
                elif options_set == ('ori', 'spe'):
                    return 1  # Orientation-Speed
        elif experiment == '3-properties':
            if category == 'orientation':
                if options_set in [('ori', 'spe'), ('ori', 'den')]:
                    return 0  # Orientation-Anything
                elif options_set in [('spe', 'ori'), ('den', 'ori')]:
                    return 1  # Anything-Orientation
            elif category == 'speed':
                if options_set in [('spe', 'den'), ('spe', 'ori')]:
                    return 0  # Speed-Anything
                elif options_set in [('ori', 'spe'), ('den', 'spe')]:
                    return 1  # Anything-Speed
            elif category == 'density':
                if options_set in [('den', 'spe'), ('den', 'ori')]:
                    return 0  # Density-Anything
                elif options_set in [('ori', 'den'), ('spe', 'den')]:
                    return 1  # Anything-Density
        elif experiment == '4-properties':
            if category == 'orientation':
                if options_set in [('ori', 'spe'), ('ori', 'den'), ('ori', 'dot')]:
                    return 0  # Orientation-Anything
                elif options_set in [('spe', 'ori'), ('den', 'ori'), ('dot', 'ori')]:
                    return 1  # Anything-Orientation
            elif category == 'speed':
                if options_set in [('spe', 'ori'), ('spe', 'den'), ('spe', 'dot')]:
                    return 0  # Speed-Anything
                elif options_set in [('ori', 'spe'), ('den', 'spe'), ('dot', 'spe')]:
                    return 1  # Anything-Speed
            elif category == 'density':
                if options_set in [('den', 'ori'), ('den', 'spe'), ('den', 'dot')]:
                    return 0  # Density-Anything
                elif options_set in [('ori', 'den'), ('spe', 'den'), ('dot', 'den')]:
                    return 1  # Anything-Density
            elif category == 'dot_size':
                if options_set in [('dot', 'ori'), ('dot', 'spe'), ('dot', 'den')]:
                    return 0  # Dot Size-Anything
                elif options_set in [('ori', 'dot'), ('spe', 'dot'), ('den', 'dot')]:
                    return 1  # Anything-Dot Size
        return 0  # Default if no match found

    # Applying the function to create the 'Stimuli' column
    dataframe['Stimuli'] = dataframe.apply(f_generate_stimuli, axis=1)

    # Step 3: Assign responses based on the experiment, category, and options set
    def f_assign_responses(row):
        experiment = row['Experiment_Group']
        category = row['Category_Group']
        options_set = tuple([opt[:3].lower() for opt in row['options_shown'].split()])  # Use tuple to preserve order
        corr_num = row['corr_num']
        Exp_condition = row['Exp_condition']

        if experiment == '1-property':
            if Exp_condition == 'c_orientation':
                if options_set == ('yes', 'no'):
                    return 0 if corr_num == 1 else 1  # Yes-no
                elif options_set == ('no', 'yes'):
                    return 1 if corr_num == 1 else 0  # No-Yes
            if Exp_condition == 'nc_orientation':
                if options_set == ('no', 'yes'):
                    return 0 if corr_num == 1 else 1  # No-Yes
                elif options_set == ('yes', 'no'):
                    return 1 if corr_num == 1 else 0  # Yes-no
        elif experiment == '2-properties':
            if category == 'orientation':
                if options_set == ('ori', 'spe'):
                    return 0 if corr_num == 1 else 1  # Orientation-Speed
                elif options_set == ('spe', 'ori'):
                    return 1 if corr_num == 1 else 0  # Speed-Orientation
            elif category == 'speed':
                if options_set == ('spe', 'ori'):
                    return 0 if corr_num == 1 else 1  # Speed-Orientation
                elif options_set == ('ori', 'spe'):
                    return 1 if corr_num == 1 else 0  # Orientation-Speed
        elif experiment == '3-properties':
            if category == 'orientation':
                if options_set in [('ori', 'spe'), ('ori', 'den')]:
                    return 0 if corr_num == 1 else 1  # Orientation-Anything
                elif options_set in [('spe', 'ori'), ('den', 'ori')]:
                    return 1 if corr_num == 1 else 0  # Anything-Orientation
            elif category == 'speed':
                if options_set in [('spe', 'den'), ('spe', 'ori')]:
                    return 0 if corr_num == 1 else 1  # Speed-Anything
                elif options_set in [('ori', 'spe'), ('den', 'spe')]:
                    return 1 if corr_num == 1 else 0  # Anything-Speed
            elif category == 'density':
                if options_set in [('den', 'spe'), ('den', 'ori')]:
                    return 0 if corr_num == 1 else 1  # Density-Anything
                elif options_set in [('ori', 'den'), ('spe', 'den')]:
                    return 1 if corr_num == 1 else 0  # Anything-Density
        elif experiment == '4-properties':
            if category == 'orientation':
                if options_set in [('ori', 'spe'), ('ori', 'den'), ('ori', 'dot')]:
                    return 0 if corr_num == 1 else 1  # Orientation-Anything
                elif options_set in [('spe', 'ori'), ('den', 'ori'), ('dot', 'ori')]:
                    return 1 if corr_num == 1 else 0  # Anything-Orientation
            elif category == 'speed':
                if options_set in [('spe', 'ori'), ('spe', 'den'), ('spe', 'dot')]:
                    return 0 if corr_num == 1 else 1  # Speed-Anything
                elif options_set in [('ori', 'spe'), ('den', 'spe'), ('dot', 'spe')]:
                    return 1 if corr_num == 1 else 0  # Anything-Speed
            elif category == 'density':
                if options_set in [('den', 'ori'), ('den', 'spe'), ('den', 'dot')]:
                    return 0 if corr_num == 1 else 1  # Density-Anything
                elif options_set in [('ori', 'den'), ('spe', 'den'), ('dot', 'den')]:
                    return 1 if corr_num == 1 else 0  # Anything-Density
            elif category == 'dot_size':
                if options_set in [('dot', 'ori'), ('dot', 'spe'), ('dot', 'den')]:
                    return 0 if corr_num == 1 else 1  # Dot Size-Anything
                elif options_set in [('ori', 'dot'), ('spe', 'dot'), ('den', 'dot')]:
                    return 1 if corr_num == 1 else 0  # Anything-Dot Size

        return 0 if corr_num == 1 else 1  # Default if no match found

    # Applying the function to create the 'Responses' column
    dataframe['Responses'] = dataframe.apply(f_assign_responses, axis=1)

    # Step 4: Additional transformations (Confidence, Subject, Accuracy)
    dataframe['Confidence'] = dataframe['confidence'].apply(lambda x: 2 if x == 'high confidence' else 1)
    dataframe['Subject'] = dataframe['participant_new']
    dataframe.rename(columns={'Accuracy': 'accuracy'}, inplace=True)
    dataframe['Accuracy'] = dataframe['accuracy'].apply(lambda x: 1 if x == 'correct' else 0)

    # Step 5: Filtering the dataframe to keep relevant columns
    columns_of_interest = ['Subject','Experiment','Category', 'Stimuli', 'Responses', 'Accuracy', 'Confidence', 'confidence', 'Options_Set', 'options_shown']
    return dataframe[columns_of_interest]

#### Step 16 Pre-processing of the dataset before applying metad function. ####

def f_pre_pro_meta_d_simple(dataframe, trials2counts, fit_meta_d_MLE):
    experiments = dataframe['Experiment'].unique()  # Get unique experiments
    all_experiment_data = []  # Store results for all experiments
    
    for experiment in experiments:
        print(f"Processing experiment: {experiment}")  # Log the current experiment
        exp_df = dataframe[dataframe['Experiment'] == experiment]  # Filter data by experiment
        subjects = exp_df['Subject'].unique()  # Get unique subjects for this experiment
        experiment_data = {'experiment': experiment, 'subjects': []}
        
        for subject_id in subjects:
            print(f"  Processing subject: {subject_id}")  # Log the current subject
            subject_df = exp_df[exp_df['Subject'] == subject_id]
            subject_data = {'subject_id': subject_id, 'results': {}}
            
            # Process the subject's data
            stimID_array = subject_df['Stimuli'].to_numpy()
            response_array = subject_df['Responses'].to_numpy()
            rating_array = subject_df['Confidence'].to_numpy()  # Assuming 'Confidence' column is already binary (1 or 2)
            
            # Update the trials2counts function call if necessary
            nR_S1, nR_S2 = trials2counts(stimID_array, response_array, rating_array, 2, 1)
            
            try:
                subject_fit_result = fit_meta_d_MLE(nR_S1, nR_S2)
            except ValueError:
                print(f"    Error in processing subject {subject_id}. Assigning NaN.")
                subject_fit_result = np.nan  # Assign NaN in case of an error
            
            # Store the result without associating it with a specific condition
            subject_data['results'] = {
                'nR_S1': nR_S1, 
                'nR_S2': nR_S2, 
                'fit_result': subject_fit_result
            }
            
            experiment_data['subjects'].append(subject_data)  # Add subject data to the experiment
        
        all_experiment_data.append(experiment_data)  # Add experiment data to the overall results
    
    return all_experiment_data

#### Step 17 Pre-processing and fit meta-d' Alan's function, now per experiment ####

def f_flatten_subject_data(all_experiment_data):
    flattened_data = []
    for experiment_data in all_experiment_data:
        experiment = experiment_data['experiment']  # Include the experiment level
        for subject_data in experiment_data['subjects']:
            subject_id = subject_data['subject_id']
            # Directly access the results
            results_data = subject_data['results']
            flattened_dict = {'subject_id': subject_id, 'experiment': experiment}  # Include experiment in the flattened data
            
            # Flattening the nested dictionaries
            for key, value in results_data.items():
                if isinstance(value, dict):
                    for inner_key, inner_value in value.items():
                        flattened_dict[f"{inner_key}"] = inner_value
                else:
                    flattened_dict[key] = value
            flattened_data.append(flattened_dict)
    
    # Convert the list of dictionaries to a DataFrame
    df_results = pd.DataFrame(flattened_data)
    return df_results

#### Step 18: Extracting the dataframe of the fit function ####

def f_relabel_df(dataframe): 
    dataframe.rename(columns={'da': "d_prime",
                              'meta_da':'meta_d',
                              'M_diff':'M_difference',
                              'meta_ca':'criterion_type_1',
                              't2ca_rS1':'criterion_S1',
                              't2ca_rS2':'criterion_S2'
                              }, inplace=True)
    return dataframe

#### Step 19: extracting the dataframe of the fit function ####

def f_sdt_measures_per_sub(dataframe):
    
    subjects = dataframe['Subject'].unique()  # Use 'Subject' as the column with subject IDs
    subject_sdt_measures = []

    for subject in subjects:
        subject_df = dataframe[dataframe['Subject'] == subject]

        # Define hits, misses, false alarms, and correct rejections
        hits = subject_df[(subject_df['Stimuli'] == 1) & (subject_df['Accuracy'] == 1)].shape[0]
        misses = subject_df[(subject_df['Stimuli'] == 1) & (subject_df['Accuracy'] == 0)].shape[0]
        false_alarms = subject_df[(subject_df['Stimuli'] == 0) & (subject_df['Accuracy'] == 0)].shape[0]
        correct_rejections = subject_df[(subject_df['Stimuli'] == 0) & (subject_df['Accuracy'] == 1)].shape[0]

        # Store in a list of dictionaries
        subject_sdt_measures.append({
            'subject_id': subject,  # Ensuring this key matches the column name in the original dataframe
            'Hits': hits, 
            'Misses': misses, 
            'False Alarms': false_alarms, 
            'Correct Rejections': correct_rejections
        })

    # Convert to DataFrame
    sdt_measures_df = pd.DataFrame(subject_sdt_measures)

    return sdt_measures_df

#### Step 20: SDT measures on processed data ####
def score(cohort, trials2counts, fit_meta_d_MLE):
    prepared = f_pre_process_rdkdata(cohort.copy())
    fits = f_pre_pro_meta_d_simple(prepared, trials2counts, fit_meta_d_MLE)
    return f_relabel_df(f_flatten_subject_data(fits)), f_sdt_measures_per_sub(prepared)
