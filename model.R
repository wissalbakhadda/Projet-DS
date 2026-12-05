library(car)
library(lmtest)

train <- read.csv("train.csv")
test <- read.csv("test.csv")
model <- lm(target ~ price + ma20 + vol20 + volume, data = train)
summary(model)

vif(model)
pred <- predict(model, test)
obs <- test$target

mae <- mean(abs(obs - pred))
rmse <- sqrt(mean((obs - pred)^2))
r2 <- 1 - sum((obs - pred)^2) / sum((obs - mean(obs))^2)
cat("MAE:", mae, "\n")
cat("RMSE:", rmse, "\n")
cat("R2:", r2, "\n")

write.csv(
    data.frame(Date = test$Date, Observed = obs, Predicted = pred),
    "Prediction_R.csv",
    row.names = FALSE
)

# Test regression assumptions
shapiro.test(residuals(model))  # Normality
bptest(model)                   # Constant variance
durbinWatsonTest(model)         # Independence

dir.create("figures", showWarnings = FALSE)
png("figures/residuals_R.png")
par(mfrow = c(2,2))
plot(model)
dev.off()

png("figures/observed_vs_predicited_R.png")
plot(obs, pred, xlab = "Observed", ylab = "Predicted", main = "Observed vs Predicted")
abline(0, 1, col = "red")
dev.off()

dates <- as.Date(substr(test$Date, 1, 10))
png("figures/test_series_R.png")
plot((dates), obs, type = "l", xlab = "Date", ylab = "Price", main = "Observed vs Predicted Prices")
lines((dates), pred, col = "red")
dev.off()

