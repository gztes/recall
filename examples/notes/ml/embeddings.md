# Embeddings and vector search

An embedding model maps text to a vector so that texts with similar meaning land close together. Cosine similarity, the angle between two vectors, is the usual closeness measure. A vector database stores millions of these and finds nearest neighbours fast with an approximate index such as HNSW, a layered graph you walk from coarse to fine.

This is the retrieval half of RAG: embed the question, pull the closest chunks of your documents, and hand them to the language model as context.
