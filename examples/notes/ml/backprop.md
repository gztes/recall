# Backpropagation

Backprop is the chain rule applied layer by layer, from the loss back to the first weights. The forward pass stores intermediate activations; the backward pass multiplies local derivatives to get the gradient of the loss with respect to every parameter. Deriving one forward and backward pass by hand for a two-layer network is worth doing once: every large model is the same loop with more parts.

Vanishing gradients happen when many small derivatives multiply together, which is why ReLU activations and residual connections helped deep networks train.
