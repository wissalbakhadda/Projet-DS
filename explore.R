train <- read.csv("train.csv"); test <- read.csv("test.csv")
all <- rbind(train, test)
all$Date <- as.Date(substr(all$Date, 1, 10))

# numbers for the summary table
print(summary(all[, c("price", "volume", "target")]))
print(sapply(all[, c("price", "volume", "target")], sd))
cat("correlation price-volume:", cor(all$price, all$volume), "\n")

dir.create("figures", showWarnings = FALSE)

png("figures/price_over_time.png", width = 1400, height = 700, res = 150)
plot(all$Date, all$price, type = "l", xlab = "Date",
     ylab = "Closing price (MAD)", main = "BOA closing price")
abline(v = as.Date(substr(test$Date[1], 1, 10)), col = "red", lty = 2)
legend("topleft", legend = "train/test split", col = "red", lty = 2, bty = "n")
dev.off()

png("figures/price_vs_target.png", width = 1000, height = 800, res = 150)
plot(all$price, all$target, pch = 16, cex = 0.4,
     xlab = "Price today (MAD)", ylab = "Price tomorrow (MAD)")
abline(0, 1, col = "red")
dev.off()