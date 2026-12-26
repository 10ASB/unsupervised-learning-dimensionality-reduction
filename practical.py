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
test = np.vstack([customers(100), customers(10)+[0,70,60]])
model = make_pipeline(StandardScaler(),PCA(n_components=2),IsolationForest(random_state=42))
model.fit(train)
scores = -model.decision_function(test)
print('Top five review rows',scores.argsort()[-5:])
auc = roc_auc_score([0]*100+[1]*10,scores)
print('Synthetic ROC AUC',auc)
assert auc > .8
