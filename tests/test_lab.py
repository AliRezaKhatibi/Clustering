import csv
import json
import unittest
from pathlib import Path
import numpy as np
from clusterlab.datasets import FAMILIES, make_dataset
from clusterlab.algorithms import METHODS, cluster, numpy_kmeans
from clusterlab.evaluation import evaluate, stability
from clusterlab.projects import CASES, scenario

ROOT = Path(__file__).resolve().parents[1]


class LabTests(unittest.TestCase):
    def test_seed_and_families(self):
        for family in FAMILIES:
            x,y = make_dataset(family)
            a,b = make_dataset(family)
            self.assertEqual(len(x),120)
            np.testing.assert_array_equal(x,a)
            np.testing.assert_array_equal(y,b)
            self.assertTrue(np.isfinite(x).all())

    def test_all_methods(self):
        x,y = make_dataset("blobs")
        for method in METHODS:
            with self.subTest(method=method):
                result = cluster(x,method)
                self.assertEqual(result.shape, y.shape)
                self.assertTrue(np.isfinite(result).all())

    def test_lloyd_objective(self):
        x,_ = make_dataset("blobs")
        _, history = numpy_kmeans(x,3,trace=True)
        obj = [((x[:,None]-c[None])**2).sum(2).min(1).sum() for c in history]
        self.assertTrue(np.all(np.diff(obj)<=1e-8))

    def test_noise_and_null(self):
        x,y = make_dataset("blobs")
        r = evaluate(x,np.full(len(x),-1),y)
        self.assertEqual(r["coverage"],0)
        self.assertIsNone(r["silhouette"])
        self.assertIsNotNone(r["ari"])
        x,y = make_dataset("uniform_null")
        self.assertIsNone(evaluate(x,cluster(x,"kmeans"),y)["ari"])

    def test_stability(self):
        x,_ = make_dataset("blobs")
        self.assertEqual(len(stability(x,"kmeans")),6)

    def test_cases(self):
        for name in CASES:
            x,y,features,question = scenario(name)
            self.assertEqual(x.shape,(180,2))
            self.assertEqual(len(y),180)
            self.assertEqual(len(features),2)
            self.assertTrue(question)

    def test_packaged_atlas(self):
        with (ROOT/"data/synthetic/manifest.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),120)
        self.assertEqual(len(set(r["file"] for r in rows)),120)
        for row in rows:
            data=np.loadtxt(ROOT/"data/synthetic"/row["file"],skiprows=1,delimiter=",")
            self.assertEqual(data.shape,(int(row["n"]),int(row["features"])+1))
            x,y=make_dataset(row["family"],int(row["seed"]))
            np.testing.assert_allclose(data[:,:-1],x,atol=5.1e-7,rtol=0)
            np.testing.assert_array_equal(data[:,-1],y)

    def test_benchmark(self):
        with (ROOT/"results/benchmark.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),600)
        self.assertEqual(len({(r["family"],r["seed"],r["method"]) for r in rows}),600)
        for row in rows:
            self.assertLessEqual(float(row["coverage"]),1)
            self.assertGreaterEqual(float(row["coverage"]),0)
            if row["family"]=="uniform_null":
                self.assertEqual(row["ari"],"")

    def test_notebook_outputs(self):
        for folder,n in (("notebooks",14),("projects",13)):
            paths=list((ROOT/folder).glob("*.ipynb"))
            self.assertEqual(len(paths),n)
            for path in paths:
                nb=json.loads(path.read_text())
                cells=[c for c in nb["cells"] if c["cell_type"]=="code"]
                self.assertTrue(all(c["execution_count"] is not None for c in cells))
                self.assertTrue(any(c["outputs"] for c in cells))
                for cell in cells:
                    compile("".join(cell["source"]),str(path),"exec")

if __name__=="__main__":
    unittest.main()
