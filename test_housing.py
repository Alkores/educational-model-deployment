from pathlib import Path
import json
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from streamlit.testing.v1 import AppTest
from housing_inference import predict,validate,metadata
ROOT=Path(__file__).resolve().parent

class HousingTests(unittest.TestCase):
    def setUp(self): self.x=pd.read_csv(ROOT/'housing_sample.csv')
    def test_saved_cascade(self):
        p=predict(self.x)
        self.assertEqual(len(p),len(self.x))
        self.assertTrue(np.isfinite(p.estimated_1990_usd).all())
        self.assertTrue((p.estimated_1990_usd>0).all())
        pd.testing.assert_frame_equal(p,predict(self.x[self.x.columns[::-1]]))
    def test_region_routing(self):
        for region,route in metadata()['routes'].items():
            p=predict(self.x.assign(ocean_proximity=region))
            self.assertTrue(p.selected_model.eq(route).all())
    def test_missing_bedrooms_imputed(self):
        self.assertTrue(np.isfinite(predict(self.x.assign(total_bedrooms=np.nan)).estimated_1990_usd).all())
    def test_contract_rejects(self):
        for x in [self.x.iloc[:0],self.x.assign(ocean_proximity='BAD'),self.x.assign(latitude=100),self.x.assign(longitude=-200),self.x.assign(population=-1),self.x.assign(median_income='bad'),self.x.assign(median_income=np.inf),self.x.assign(population=np.nan),self.x.assign(population=True),self.x.assign(median_house_value=123)]:
            with self.subTest(columns=list(x.columns)):
                with self.assertRaises(ValueError): validate(x)
    def test_metrics_recompute(self):
        p=pd.read_csv(ROOT/'artifacts/housing/test_predictions.csv')
        self.assertAlmostEqual(mean_absolute_error(p.actual,p.cascade),metadata()['test_cascade']['mae'])
        gate=pd.read_csv(ROOT/'artifacts/housing/validation_routes.csv')
        for _,row in gate.iterrows():
            if row.route!='global': self.assertLess(row.expert_validation_mae,.99*row.global_validation_mae)
    def test_ui(self):
        app=AppTest.from_file(str(ROOT/'housing_app.py'),default_timeout=40).run()
        self.assertEqual(len(app.exception),0)
        for region in metadata()['routes']:
            app.selectbox[0].set_value(region).run()
            app.button[0].click().run()
            self.assertEqual(len(app.exception),0)
            self.assertGreater(len(app.metric),0)

if __name__=='__main__': unittest.main()
