BASE_NUM = ["age", "ps_mrs", "nihss_adm", "sbp_bl", "dbp_bl", "glucose_bl"]
BASE_CAT = ["sex", "antiplatelet_drugs", "anticoagulants", "onset_known",
            "mh_stroke", "mh_tia", "mh_ich", "mh_hypertension", "mh_diabetes",
            "mh_hyperlipidemia", "mh_smoking", "mh_afib", "mh_chd"]

# Decisions / events AFTER admission. Off by default: use them to DESCRIBE clusters.
TREAT_NUM = ["time_onset_to_treatment", "time_door_to_treatment",
             "time_onset_to_groin", "time_door_to_groin", "time_ivt_to_door"]
TREAT_CAT = ["ivt", "iat", "ivt_prehospital", "ivt_inhospital"]

# Never inputs: IDs, outcomes (leakage), source folder. 'hospital' is kept in the
# dataframe for post-hoc checks (are clusters just sites?) but not fed to the model
# unless include_hospital=True.
NEVER_INPUT = ["Unnamed: 0", "pat_id", "nihss_24h", "mrs_3m", "nihss_3m",
               "death_3m", "folder_site", "time_onset_to_door"]