# Evaluation

The [evaluation metric](https://www.kaggle.com/code/metric/open-polymer-2025/edit/run/244111596) for this contest is a **weighted Mean Absolute Error (wMAE)** across five polymer properties, defined as:

$$\text{wMAE} = \frac{1}{|\mathcal{X}|} \sum_{X \in \mathcal{X}} \sum_{i \in \mathcal{I}(X)} w_i \cdot | \hat{y}_i(X) - y_i(X) |$$

where \\(\mathcal{X}\\) is the set of polymers being evaluated, and \\(\mathcal{I}(X)\\) is the set of property types for a polymer \\(X\\). The term \\(\hat{y}_i(X)\\) is the predicted value and \\(y_i(X)\\) is the true value of the \\(i\\)-th property.

To ensure that all property types contribute equally regardless of their scale or frequency, we apply a **reweighting factor \\(w_i\\)** to each property type:


$$
w_i = \left( \frac{1}{r_i} \right) \cdot \left( \frac{K \cdot \sqrt{1/n_i}}{\sum_{j=1}^{K} \sqrt{1/n_j}} \right)
$$
where \\(n_i\\) is the number of available values for the \\(i\\)-th property, and \\(r_i = \max(\mathcal{Y}_i) - \min(\mathcal{Y}_i)\\) is the estimated value range of that property type based on the test data. \\(K\\) is the total number of tasks. This design has three goals:

1.  **Scale normalization**: Division by the range \\(r_i\\) ensures that properties with larger numerical ranges do not dominate the error.
2.  **Inverse square-root scaling**: To prevent some properties from being overlooked, the term \\(\sqrt{1/n_i}\\) assigns a disproportionately high weight to rare properties with fewer samples.
3.  **Weight normalization**: The second term is normalized so that the sum of weights across all \\(K\\) properties is \\(K\\).

## Submission File
The submission file for this competition must be a csv file. For each `id` in the test set, you must predict a value for each of the five chemical properties. The file should contain a header and have the following format.
   ```
   id,Tg,FFV,Tc,Density,Rg
   2112371,0.0,0.0,0.0,0.0,0.0
   2021324,0.0,0.0,0.0,0.0,0.0
   343242,0.0,0.0,0.0,0.0,0.0
   ```
