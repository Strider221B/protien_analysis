# data-description

In this competition, you will be predicting multiple targets of the Mechanism of Action (MoA) response(s) of different samples (`sig_id`), given various inputs such as gene expression data and cell viability data.

Two notes:

 - the training data has an additional (optional) set of MoA labels that are _not_ included in the test data and not used for scoring.
 - the re-run dataset has approximately 4x the number of examples seen in the Public test.

## Files
 - `train_features.csv` - Features for the training set. Features `g-` signify gene expression data, and `c-` signify cell viability data. `cp_type` indicates samples treated with a compound (`cp_vehicle`) or with a control perturbation (`ctrl_vehicle`); control perturbations have no MoAs; `cp_time` and `cp_dose` indicate treatment duration (24, 48, 72 hours) and dose (high or low). 
 - `train_drug.csv` - This file contains an anonymous drug_id for the training set only.
 - `train_targets_scored.csv` - The binary MoA targets that are scored. 
 - `train_targets_nonscored.csv` - Additional (optional) binary MoA responses for the training data. These are not predicted nor scored.
 - `test_features.csv` - Features for the test data. You must predict the probability of each scored MoA for each row in the test data.
 - `sample_submission.csv` - A submission file in the correct format.
