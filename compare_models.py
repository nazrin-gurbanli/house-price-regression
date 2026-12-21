import pandas as pd
from sklearn.pipeline import Pipeline 
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold,cross_val_score
from sklearn.metrics import root_mean_squared_error
from prepare import get_data
from sklearn.ensemble import RandomForestRegressor

X_train,X_test,y_train,y_test=get_data()
models={
    "baseline ": DummyRegressor(strategy="mean"),
    "linear regression ": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,random_state=42,n_jobs=-1
    ),
}

cv=KFold(n_splits=5,shuffle=True,random_state=42)
for name, model in models.items():
    scores=-cross_val_score(
        model,X_train,y_train,cv=cv,scoring="neg_root_mean_squared_error"

    )
    print(f"{name:18s} orta: {scores.mean():.3f} (std: {scores.std(): .3f})")

rf=models["Random Forest"]
rf.fit(X_train,y_train)
rmse_train=root_mean_squared_error(y_train,rf.predict(X_train))
print("\n random forest train rmse: ",round(rmse_train,3))

importances = pd.Series(rf.feature_importances_, index=X_train.columns)
print("random forest's importances: ",importances.sort_values(ascending=False).round(3))
