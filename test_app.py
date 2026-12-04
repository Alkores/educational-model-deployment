"""Focused educational acceptance checks; no network or training."""
import io
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from inference import metadata, predict, validate_frame
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parent

class ContractTests(unittest.TestCase):
    def setUp(self): self.x=pd.read_csv(ROOT/'sample.csv')
    def test_all_three_models(self):
        for name in metadata()['configurations']:
            r=predict(self.x,name)
            self.assertEqual(len(r),3)
            self.assertTrue(np.allclose(r.filter(like='p_').sum(axis=1),1))
    def test_reordered_columns(self):
        pd.testing.assert_frame_equal(predict(self.x,'shallow'),predict(self.x[self.x.columns[::-1]],'shallow'))
    def test_bad_frames(self):
        frames=[self.x.iloc[:0],self.x.drop(columns=self.x.columns[0]),self.x.assign(extra=1),self.x.assign(alcohol=np.nan),self.x.assign(alcohol=np.inf),self.x.assign(alcohol=-1),self.x.assign(alcohol='wrong'),self.x.assign(alcohol=True),self.x.assign(alcohol=1e9)]
        for x in frames:
            with self.subTest(columns=list(x.columns)):
                with self.assertRaises(ValueError): validate_frame(x)
    def test_unknown_model(self):
        with self.assertRaises(ValueError): predict(self.x,'../../secret')
    def test_ui_manual_all_models(self):
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
        self.assertEqual(len(app.exception),0)
        for config in metadata()['configurations']:
            app.selectbox[0].set_value(config).run()
            app.button[0].click().run()
            self.assertEqual(len(app.exception),0)
            self.assertGreaterEqual(len(app.dataframe),2)
        self.assertTrue(any('Учебный' in x.value for x in app.warning))
    def test_ui_input_out_of_training_range(self):
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
        app.number_input[0].set_value(999999.).run()
        app.button[0].click().run()
        self.assertEqual(len(app.exception),0)
        self.assertTrue(any('вне диапазона' in x.value for x in app.warning))

if __name__=='__main__': unittest.main()
