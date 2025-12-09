
#  code for pca which does the dimension reduction like 3*3 matrix into 3*2 matrix

import numpy as np

def pca_algo(data , n_components=None):

    # step1 : convert raw data into array
    X = np.array(data)

    # step2 : finding the mean array
    X_mean = X - np.mean(X , axis=0)

    # step3 : finding the covariance of the matrix
    cov_mat = np.cov(X_mean , rowvar = False)

#    step4 : finding the eigenvalue adn eigenvector
    eigenvalues , eigenvectors = np.linalg.eig(cov_mat)

    sorted_idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[sorted_idx]

    eigenvectors = eigenvectors[sorted_idx]
    if n_components is not True :
        eigenvectors = eigenvectors[:, :n_components]

    X_pca = np.dot(X_mean, eigenvectors)

    return X_pca , eigenvectors , eigenvalues

data = [
    [2.5, 2.4, 1.2],
    [0.5, 0.7, 0.3],
    [2.2, 2.9, 1.1],
    [1.9, 2.2, 0.9]
]

# Reduce from 3D → 2D
X_reduced, eig_vals, eig_vecs = pca_algo(data, n_components=2)

print("Reduced Data:\n", X_reduced)








