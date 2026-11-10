# Attention

Attention lets every token in a sequence look at every other token and decide how much each one matters for its own representation. Each token produces a query, a key and a value vector. The score between two tokens is the dot product of one token's query with the other's key, divided by the square root of the key dimension so the softmax doesn't saturate. The softmax turns scores into weights, and the output is the weighted sum of value vectors.

Multi-head attention runs several of these in parallel with different learned projections, so one head can track syntax while another tracks coreference. Cost grows with the square of sequence length, which is why long context is expensive.
