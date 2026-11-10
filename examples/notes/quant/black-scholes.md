# Black-Scholes

Black-Scholes prices a European option assuming the stock follows geometric Brownian motion with constant volatility and that you can hedge continuously at no cost. The key insight is that a hedged portfolio of the option and the stock is riskless, so it must earn the risk-free rate, which removes the stock's expected return from the price entirely.

Implied volatility is the volatility that makes the formula match the market price. Plotting it across strikes gives a smile or skew, evidence that the constant volatility assumption is wrong: markets price fatter left tails than the lognormal model.
