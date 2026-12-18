# Evaluation

This metric for this competition is the average precision calculated for each (protein, split group) and then averaged for the final score. Please see this [forum post](https://www.kaggle.com/competitions/leash-BELKA/discussion/503232) for important details.

Here's the [code](https://www.kaggle.com/code/metric/leash-average-map) for the implementation.

## Submission File
For each `id` in the test set, you must predict a probability for the binary target `binds` target. The file should contain a header and have the following format:

    id,binds
    295246830,0.5
    295246831,0.5
    295246832,0.5
    etc.
