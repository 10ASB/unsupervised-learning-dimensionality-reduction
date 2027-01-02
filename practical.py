"""Isolation Forest for unusual synthetic customer profiles. Install numpy scikit-learn."""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
def customers(n):
    return rng.normal([38,55,50],[8,12,14],(n,3))

train = customers(500)
calibration = customers(200)
test = np.vstack([customers(100), customers(10)+[0,70,60]])
model = make_pipeline(StandardScaler(),PCA(n_components=2),IsolationForest(random_state=42))
model.fit(train)
scores = -model.decision_function(test)
# Set a review threshold using separate normal profiles, before using test labels.
normal_scores = -model.decision_function(calibration)
cutoff = np.quantile(normal_scores, .95, method='higher')
flagged = scores > cutoff
ranked = np.argsort(-scores, kind='stable')
print('Top five review rows (highest anomaly score first)', ranked[:5])
print('Calibration threshold', cutoff, 'normal test profiles flagged', flagged[:100].sum(),
      'of 100, shifted profiles detected', flagged[100:].sum(), 'of 10')
assert (normal_scores > cutoff).mean() <= .05
assert np.all(np.diff(scores[ranked]) <= 0)
auc = roc_auc_score([0]*100+[1]*10,scores)
print('Synthetic ROC AUC',auc)
assert auc > .8
