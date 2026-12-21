import numpy as np 
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error,mean_absolute_error,r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from prepare import get_data
X_train,X_test,y_train,y_test=get_data()

models= {
    "Baseline": DummyRegressor(strategy="mean"),
    "Linear Regression" : Pipeline([
        ("scaler",StandardScaler()),
        ("model",LinearRegression())
    ]),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,random_state=42,n_jobs=-1
    ),
}

preds={}
print("==test set==")
print(f"{'Model':18s} {'RMSE':>7s},{'MAE':>7s} {'R2':>7s}")
for name, model in models.items():
    model.fit(X_train,y_train)
    pred=model.predict(X_test)
    preds[name]=pred
    rmse=root_mean_squared_error(y_test,pred)
    mae=mean_absolute_error(y_test,pred)
    r2=r2_score(y_test,pred)
    print(f"{name:18s} {rmse:7.3f} {mae:7.3f} {r2:7.3f}")


cap=y_test.max()
mask=(y_test==cap).to_numpy()
print(f"\n value : {cap:.2f} | the rows with the same value : {mask.sum()}")
for name in ["Linear Regression", "Random Forest"]:
    residual=y_test.to_numpy() - preds[name]
    print(f"{name:18s}  average residue: {residual[mask].mean():.3f}" f"||| the rest : {residual[~mask].mean():.3f}")


fig,axes=plt.subplots(2,2,figsize=(11,9))
for col, name in enumerate(["Linear Regression", "Random Forest"]):
    pred=preds[name]
    rmse=root_mean_squared_error(y_test,pred)
    ax=axes[0,col]
    ax.scatter(y_test,pred,s=6,alpha=0.3)
    ax.plot([0,5.2],[0,5.2],"r--",linewidth=1)
    ax.set_xlabel("real price(100 000)")
    ax.set_ylabel("prediction")
    ax.set_title(f"{name} (RMSE={rmse:.3f})")

    ax= axes[1,col]
    ax.hist(y_test.to_numpy()-pred,bins=50)
    ax.axvline(0,color="r",linestyle="--",linewidth=1)
    ax.set_xlabel("error")
    ax.set_ylabel("number")
    ax.set_title(f"{name}:error distribution ")

plt.tight_layout()
plt.savefig("regresion_result.png", dpi=150)
plt.show()
