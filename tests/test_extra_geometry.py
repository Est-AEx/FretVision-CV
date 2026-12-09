import numpy as np
from fretvision.geometry.view_association import RigidTransform

def test_identity_transform():
    t = RigidTransform(np.eye(3), np.zeros(3))
    p = np.array([[1.,2.,3.]])
    assert np.allclose(t.transform(p), p)
