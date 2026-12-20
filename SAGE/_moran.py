"""Cache identity for the inputs to gene-level Moran's I."""

from hashlib import blake2b

import numpy as np
import scipy.sparse as sp


def _update_array(digest, values):
    array = np.asarray(values)
    digest.update(f"{array.shape}:{array.dtype.str};".encode())
    if array.flags.c_contiguous:
        if array.size:
            digest.update(memoryview(array).cast("B"))
    else:
        for block in np.nditer(array, flags=["external_loop", "buffered", "zerosize_ok"],
                               op_flags=["readonly"], order="C", buffersize=65536):
            digest.update(memoryview(np.ascontiguousarray(block)).cast("B"))


def _update_matrix(digest, matrix):
    if sp.issparse(matrix):
        matrix = matrix.tocsr()
        digest.update(f"csr:{matrix.shape};".encode())
        for values in (matrix.indptr, matrix.indices, matrix.data):
            _update_array(digest, values)
    else:
        _update_array(digest, matrix)


def gene_moran_key(adata, connectivities):
    digest = blake2b(digest_size=20)
    for index in (adata.obs_names, adata.var_names):
        digest.update(f"{len(index)};".encode())
        for label in index:
            encoded = str(label).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
    _update_array(digest, adata.obsm["spatial"])
    _update_matrix(digest, adata.X)
    _update_matrix(digest, connectivities)
    return digest.hexdigest()
