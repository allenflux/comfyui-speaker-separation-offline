"""从原混音拟合分离轨的有符号增益，供人物归属和拼接使用。"""
import numpy as np


def fit_mixture_gain(tracks, mixture):
    basis = tracks.astype('float64')
    gram = basis @ basis.T
    ridge = max(float(np.trace(gram))*1e-8, 1e-12)
    gains = np.linalg.solve(gram+ridge*np.eye(len(tracks)), basis @ mixture.astype('float64'))
    return (basis*gains[:, None]).astype('float32'), gains.tolist()
