# Evaluation

For every `sig_id` you will be predicting the probability that the sample had a positive response for each `<MoA>` target. For \\(N\\) `sig_id` rows and \\(M\\) `<MoA>` targets, you will be making \\(N \times M\\) predictions. Submissions are scored by the log loss:

$$ \text{score} = - \frac{1}{M}\sum\_{m=1}^{M} \frac{1}{N} \sum\_{i=1}^{N} \left[ y\_{i,m} \log(\hat{y}\_{i,m}) + (1 - y\_{i,m}) \log(1 - \hat{y}\_{i,m})\right] $$

where:

 - \\(N\\) is the number of `sig_id` observations in the test data (\\(i=1,...,N\\))
 - \\(M\\) is the number of scored MoA targets (\\(m=1,...,M\\))
 - \\( \hat{y}_{i,m} \\) is the predicted probability of a positive `MoA` response for a `sig_id`
 - \\( y_{i,m} \\) is the ground truth, 1 for a positive response, 0 otherwise
 - \\( log() \\) is the natural (base e) logarithm

Note: the actual submitted predicted probabilities are replaced with \\(max(min(p,1-10^{-15}),10^{-15})\\). A smaller log loss is better.

## Submission File

You must predict a probability of a positive target for each `sig_id-<MoA>` pair. The `id` used for the submission is created by concatenating the `sig_id` with the `MoA` target for which you are predicting. The file should have a header and be in the following format:

    sig_id,11-beta-hsd1_inhibitor,ace_inhibitor,...,wnt_inhibitor
    id_000644bb2,0.32,0.01,...,0.57
    id_000a6266a,0.88,0.27,...,0.42
    etc...
