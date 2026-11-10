# Bias-variance tradeoff

A model's expected error splits into bias (wrong assumptions, underfitting), variance (sensitivity to the particular training set, overfitting) and irreducible noise. Adding capacity lowers bias and raises variance. Regularisation such as L2 weight decay, dropout or early stopping trades a little bias for a big drop in variance. Cross-validation is how you see which side of the tradeoff you are on: low training error with high validation error means variance is the problem.
