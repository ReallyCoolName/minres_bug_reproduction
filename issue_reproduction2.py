import numpy as np
from scipy import sparse

Amat = np.load("Amat.npy")
bvec = np.load("bvec.npy")

Amat = sparse.csr_array(Amat)

res1 = sparse.linalg.minres(Amat,bvec,rtol=1e-14,check=True,maxiter=1000)

res2 = sparse.linalg.minres(Amat,bvec,rtol=1e-14,check=True,maxiter=4000)

print(f"Exit reason for 1000 iteration test: {res1[1]}\nExit reason for 4000 iteration test: {res2[1]}")
print(f"Residual for 1000 iteration test: {np.linalg.norm((Amat @ res1[0][:,np.newaxis])-bvec)}\nResidual for 4000 iteration test: {np.linalg.norm((Amat @ res2[0][:,np.newaxis])-bvec)}")
