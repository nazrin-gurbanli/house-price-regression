import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold,cross_val_score
from sklearn.metrics import root_mean_squared_error,mean_absolute_error,r2_score
from prepare import get_data

X_train,X_test,y_train,y_test=get_data()

lr=Pipeline([
    ("scaler",StandardScaler()),
    ("model",LinearRegression())
])

baseline=DummyRegressor(strategy="mean")

#training the model

lr.fit(X_train,y_train)
pred_train=lr.predict(X_train)

print("\n ==train set==")
print("rmse: ",round(root_mean_squared_error(y_train,pred_train),3))
print("mae:  ",round(mean_absolute_error(y_train,pred_train),3))
print("r2:   ",round(r2_score(y_train,pred_train),3))

#kfold
print("\n ==kfold==")
cv=KFold(n_splits=5,shuffle=True,random_state=42)

for name,model in [("baseline",baseline),("linear regression",lr)]:
    scores=-cross_val_score(model,X_train,y_train,scoring="neg_root_mean_squared_error")
    print("\n", f"{name:18s} mean: {scores.mean():.3f} (std: {scores.std(): .3f})")


#indexes
coefficients=pd.Series(lr.named_steps["model"].coef_,index=X_train.columns).sort_values()
print("\n --coefficients--",coefficients.round(3))
