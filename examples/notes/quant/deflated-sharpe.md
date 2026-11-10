# Backtest overfitting and the deflated Sharpe ratio

If you try enough strategies on the same data, the best one will look great by chance. The best Sharpe ratio you find mostly measures how many things you tried. The deflated Sharpe ratio corrects for this using the number of trials, the length of the track record, and the skew and kurtosis of returns, and gives the probability that the true Sharpe is above zero. Keeping an honest log of every variant you tested is the hard part.
