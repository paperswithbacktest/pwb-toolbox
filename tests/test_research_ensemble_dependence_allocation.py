import unittest

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from pwb.research_ensemble import fit_sequential_bagging, orthogonal_features
from pwb.research_dependence import mutual_information, variation_of_information, distance_correlation
from pwb.research_cluster_allocation import nested_minimum_variance, herc_volatility


class EnsembleTest(unittest.TestCase):
    def test_orthogonal_training_only(self):
        x=np.random.default_rng(42).normal(size=(80,3))
        x[:,1]+=2*x[:,0]
        transformer=orthogonal_features().fit(x[:60])
        z=transformer.transform(x[:60])
        cov=np.cov(z,rowvar=False)
        np.testing.assert_allclose(cov,np.diag(np.diag(cov)),atol=1e-12)
        before=transformer.transform(x[:10])
        x[60:]+=100
        np.testing.assert_array_equal(before,transformer.transform(x[:10]))

    def test_sequential_ensemble_and_reproducibility(self):
        x=np.arange(20.)[:,None]
        y=(x[:,0]>=10).astype(int)
        indicator=np.eye(20,dtype=int)
        args=dict(n_estimators=5,sample_length=30,seed=5)
        a=fit_sequential_bagging(DecisionTreeClassifier(),x,y,indicator,**args)
        b=fit_sequential_bagging(DecisionTreeClassifier(),x,y,indicator,**args)
        for i,j in zip(a.draws,b.draws):
            np.testing.assert_array_equal(i,j)
        p=a.predict_proba([[0.],[19.]])
        np.testing.assert_allclose(p.sum(axis=1),1)
        np.testing.assert_array_equal(p,b.predict_proba([[0.],[19.]]))
        np.testing.assert_array_equal(a.predict([[0.],[19.]]),[0,1])
        with self.assertRaises(ValueError):
            fit_sequential_bagging(DecisionTreeClassifier(),x,y,indicator[:,:-1])

    def test_single_class_base_draw(self):
        x=np.arange(4.)[:,None]; y=[0,0,1,1]
        a=fit_sequential_bagging(DecisionTreeClassifier(),x,y,np.eye(4),
                                 n_estimators=8,sample_length=1,seed=3)
        p=a.predict_proba([[0.],[3.]])
        np.testing.assert_allclose(p.sum(axis=1),1)
        self.assertEqual(p.shape,(2,2))


class DependenceTest(unittest.TestCase):
    def test_discrete(self):
        x=[0,0,1,1]
        self.assertAlmostEqual(mutual_information(x,x),1)
        self.assertAlmostEqual(mutual_information(x,[0,1,0,1]),0)
        self.assertAlmostEqual(variation_of_information(x,x),0)
        self.assertAlmostEqual(variation_of_information(x,[0,1,0,1]),2)
        self.assertAlmostEqual(variation_of_information(x,[0,1,0,1],normalized=True),1)
        with self.assertRaises(ValueError):
            mutual_information(x,[0])

    def test_distance_correlation(self):
        x=np.arange(10.)
        self.assertAlmostEqual(distance_correlation(x,2*x+3),1)
        self.assertEqual(distance_correlation(x,np.ones(10)),0)
        self.assertAlmostEqual(distance_correlation(x,x*x),distance_correlation(x*x,x))
        with self.assertRaises(ValueError):
            distance_correlation(x,x,max_observations=5)


class AllocationTest(unittest.TestCase):
    def test_nested_diagonal(self):
        c=np.diag([1.,4.,9.,16.])
        expected=1/np.diag(c); expected/=expected.sum()
        for k in (1,2,4):
            a=nested_minimum_variance(c,n_clusters=k)
            np.testing.assert_allclose(a.weights,expected,atol=2e-6)
            self.assertAlmostEqual(a.cluster_weights.sum(),1)

    def test_herc_clusters(self):
        c=np.array([[1,.9,0,0],[.9,1,0,0],[0,0,4,3.6],[0,0,3.6,4]])
        result=herc_volatility(c,n_clusters=2)
        np.testing.assert_allclose(result.weights,[1/3,1/3,1/6,1/6])
        np.testing.assert_allclose(herc_volatility(c*100,n_clusters=2).weights,result.weights)
        np.testing.assert_allclose(herc_volatility([[1]],n_clusters=1).weights,[1])
        with self.assertRaises(ValueError):
            herc_volatility([[1,2],[2,1]],n_clusters=2)
        with self.assertRaises(ValueError):
            nested_minimum_variance(c,n_clusters=5)


if __name__=="__main__":
    unittest.main()
