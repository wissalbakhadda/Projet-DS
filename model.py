import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

model = smf.ols("target ~ price + volume", data=train).fit()
print(model.summary())

X = model.model.exog
names = model.model.exog_names
vif = pd.Series(
    [variance_inflation_factor(X, i) for i in range(1, X.shape[1])],
    index=names[1:],
)
print("\nVIF:")
print(vif)

#predicts based on test data
pred = model.predict(test)
obs = test["target"]

mae = np.mean(np.abs(obs - pred))
rmse = np.sqrt(np.mean((obs - pred) ** 2))
r2 = 1 - np.sum((obs - pred) ** 2) / np.sum((obs - obs.mean()) ** 2)
print("\nMAE:", mae)
print("RMSE:", rmse)
print("R2:", r2)

pd.DataFrame({"Date": test["Date"], "Observed": obs, "Predicted": pred}).to_csv(
    "Prediction_Python1.csv", index=False
)

resid = model.resid

sw_stat, sw_p = stats.shapiro(resid)
print(f"\nShapiro-Wilk: W = {sw_stat:.5f}, p-value = {sw_p:.4g}")

bp_stat, bp_p, _, _ = het_breuschpagan(resid, model.model.exog, robust=True)
print(f"Breusch-Pagan: BP = {bp_stat:.4f}, df = {X.shape[1] - 1}, p-value = {bp_p:.4g}")
dw = durbin_watson(resid)
rho = np.corrcoef(resid[:-1], resid[1:])[0, 1]
print(f"Durbin-Watson: D-W = {dw:.4f}, lag-1 autocorrelation = {rho:.4f}")

# Figures                        
os.makedirs("figures", exist_ok=True)

infl = model.get_influence()
fitted = model.fittedvalues
std_resid = infl.resid_studentized_internal
leverage = infl.hat_matrix_diag
p = len(model.params)

#Figure 1: the 4 diagnostic plot
fig, ax = plt.subplots(2, 2, figsize=(8, 8))

ax[0, 0].scatter(fitted, resid, s=10, facecolors="none", edgecolors="k")
ax[0, 0].axhline(0, ls=":", c="grey")
ax[0, 0].set(title="Residuals vs Fitted", xlabel="Fitted values", ylabel="Residuals")

stats.probplot(std_resid, dist="norm", plot=ax[0, 1])
ax[0, 1].get_lines()[0].set(marker="o", markerfacecolor="none", markeredgecolor="k", markersize=3)
ax[0, 1].get_lines()[1].set(ls=":", c="grey")
ax[0, 1].set(title="Q-Q Residuals", xlabel="Theoretical Quantiles", ylabel="Standardized residuals")

ax[1, 0].scatter(fitted, np.sqrt(np.abs(std_resid)), s=10, facecolors="none", edgecolors="k")
ax[1, 0].set(title="Scale-Location", xlabel="Fitted values", ylabel="√|Standardized residuals|")

ax[1, 1].scatter(leverage, std_resid, s=10, facecolors="none", edgecolors="k")
ax[1, 1].axhline(0, ls=":", c="grey")
h = np.linspace(0.001, leverage.max() * 1.05, 100)
for d in (0.5, 1): 
    c = np.sqrt(d * p * (1 - h) / h)
    ax[1, 1].plot(h, c, "r--", lw=0.8)
    ax[1, 1].plot(h, -c, "r--", lw=0.8)
ax[1, 1].set_ylim(std_resid.min() * 1.2, std_resid.max() * 1.2)
ax[1, 1].set(title="Residuals vs Leverage", xlabel="Leverage", ylabel="Standardized residuals")

fig.tight_layout()
fig.savefig("figures/residuals_Python2.png")
plt.close(fig)

#Figure 2: observed vs predicted
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(obs, pred, s=12, facecolors="none", edgecolors="k")
lims = [min(obs.min(), pred.min()), max(obs.max(), pred.max())]
ax.plot(lims, lims, c="red")
ax.set(xlabel="Observed", ylabel="Predicted", title="Observed vs Predicted")
fig.savefig("figures/observed_vs_predicited_Python1.png")
plt.close(fig)

#Figure 3: test series over time
dates = pd.to_datetime(test["Date"].str[:10])
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(dates, obs, c="black")
ax.plot(dates, pred, c="red")
ax.set(xlabel="Date", ylabel="Price", title="Observed vs Predicted Prices")
fig.autofmt_xdate()
fig.savefig("figures/test_series_Python1.png")
plt.close(fig)
