
Fairness and Algorithmic Bias
=============================

When deploying machine learning models in sensitive domains (like lending, hiring, or criminal justice), it is crucial to ensure that the model's predictions are fair and unbiased with respect to protected attributes (e.g., race, gender, age).

FairClassifier
--------------

The :class:`fairness.FairClassifier` adds a fairness penalty to the log-loss gradient during the boosting process. It supports definitions of fairness such as Demographic Parity or Equalized Odds, by penalizing the dependence of the predictions on the protected attribute (and, for Equalized Odds, within each class of the true label). The penalty reduces the disparity but does not guarantee that a fairness metric is satisfied, so always measure the resulting fairness metrics.

Example:

.. code-block:: python

   from perpetual.fairness import FairClassifier
   import numpy as np

   # sensitive_feature is the column index of the protected attribute (0 or 1) in X
   # lam is the strength of the fairness penalty
   model = FairClassifier(
       sensitive_feature=3,
       fairness_type="demographic_parity",
       lam=2.0
   )

   model.fit(X, y)

   # Predictions are regularized towards the fairness metric (strength set by lam)
   y_pred = model.predict(X_test)

Tutorials
---------

For detailed walkthroughs, see:

* :doc:`../tutorials/causal/fair_classification`
* :doc:`../tutorials/causal/fairness_aware_modeling`
