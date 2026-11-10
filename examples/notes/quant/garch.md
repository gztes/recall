# GARCH volatility

Volatility clusters: calm days follow calm days and wild days follow wild days. GARCH(1,1) models today's variance as a constant plus a weight on yesterday's squared return plus a weight on yesterday's variance. The sum of the two weights measures persistence; close to one means shocks fade slowly. It is the standard baseline for volatility forecasting before trying anything neural.
